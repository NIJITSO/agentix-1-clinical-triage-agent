"""End-to-end LangGraph workflow & FastAPI integration tests (including P001 & HITL)."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.agents.triage_agent import EmergencyTriageAgent
from app.main import app
from app.models.patient import PatientIntakeRequest, VitalSignsInput
from app.models.triage import HumanValidationAction


@pytest.mark.asyncio
async def test_p001_end_to_end_workflow_with_hitl_approval():
    agent = EmergencyTriageAgent()
    intake = PatientIntakeRequest(
        patient_id="P001",
        age=58,
        sex="M",
        patient_description="Patient reports chest pain and difficulty breathing.",
        reported_symptoms=["Chest pain", "Difficulty breathing"],
        vital_signs=VitalSignsInput(
            age=58,
            heart_rate=115,
            oxygen_saturation=91,
            blood_pressure_systolic=None,
            blood_pressure_diastolic=None,
            body_temperature=None,
            respiratory_rate=None,
        ),
    )

    paused = await agent.start_triage(intake)

    assert paused["patient_id"] == "P001"
    assert paused["safety_status"] == "urgent_human_assessment_required"
    assert paused["escalation_triggered"] is True
    assert len(paused["escalation_records"]) >= 1
    assert paused["validation_status"] == "pending_human_review"

    report = paused["triage_report"]
    assert report is not None
    assert "Chest pain" in report["symptoms"]
    assert "Difficulty breathing" in report["symptoms"]
    assert "Blood pressure" in report["missing_information"]
    assert "Temperature" in report["missing_information"]
    assert "Respiratory rate" in report["missing_information"]
    assert any("PROTO_CARDIO_001" in ref for ref in report["supporting_protocols"])

    tool_ids = [rec["tool_id"] for rec in paused["tool_trace"]]
    assert "TOOL_01" in tool_ids
    assert "TOOL_02" in tool_ids
    assert "TOOL_04" in tool_ids
    assert "TOOL_05" in tool_ids
    assert "TOOL_07" in tool_ids
    assert "TOOL_08" in tool_ids

    # Clinician resumes workflow via HITL validation
    final = await agent.submit_human_validation(
        paused["encounter_id"],
        HumanValidationAction(
            action="Approve",
            reviewer_id="DR-MAR-01",
            reviewer_role="emergency_physician",
            additional_notes="Confirmed immediate cardiology bay placement.",
        ),
    )
    assert final["validation_status"] == "approved"
    assert final["triage_report"]["validation_status"] == "approved"
    assert final["human_decision"]["reviewer_id"] == "DR-MAR-01"


@pytest.mark.asyncio
async def test_hitl_request_additional_information_loops_back_and_re_evaluates():
    agent = EmergencyTriageAgent()
    intake = PatientIntakeRequest(
        patient_id="P002",
        age=35,
        patient_description="Mild cough since yesterday.",
        vital_signs=VitalSignsInput(age=35, heart_rate=84, oxygen_saturation=None),
    )

    paused = await agent.start_triage(intake)
    assert "Oxygen saturation" in paused["triage_report"]["missing_information"]

    # Clinician supplies missing SpO2 showing hypoxemia -> workflow re-runs and escalates!
    re_paused = await agent.submit_human_validation(
        paused["encounter_id"],
        HumanValidationAction(
            action="Request_additional_information",
            reviewer_id="NURSE-02",
            reviewer_role="triage_nurse",
            additional_vital_signs={"oxygen_saturation": 88},
            additional_notes="Measured SpO2 88% on room air.",
        ),
    )
    assert re_paused["safety_status"] == "urgent_human_assessment_required"
    assert re_paused["escalation_triggered"] is True
    assert re_paused["validation_status"] == "pending_human_review"


@pytest.mark.asyncio
async def test_tool_failure_is_gracefully_handled_and_reported(monkeypatch):
    agent = EmergencyTriageAgent()

    def broken_rag(*args, **kwargs):
        raise RuntimeError("Simulated RAG vector store offline")

    monkeypatch.setattr("app.agents.workflow.run_medical_knowledge_retrieval", broken_rag)

    intake = PatientIntakeRequest(
        patient_id="P003",
        age=64,
        patient_description="Severe chest pain.",
        vital_signs=VitalSignsInput(age=64, heart_rate=108, oxygen_saturation=96),
    )

    paused = await agent.start_triage(intake)
    assert paused["triage_report"] is not None
    assert any("TOOL_04" in err for err in paused["errors"])
    assert any("TOOL_04" in err for err in paused["triage_report"]["tool_failures"])


@pytest.mark.asyncio
async def test_fastapi_endpoints_end_to_end():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        health_res = await client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        sample_res = await client.get("/api/patients/sample/p001")
        assert sample_res.status_code == 200
        p001_payload = sample_res.json()

        run_res = await client.post("/api/triage/run", json=p001_payload)
        assert run_res.status_code == 200
        body = run_res.json()
        encounter_id = body["encounter_id"]
        assert body["safety_status"] == "urgent_human_assessment_required"

        # Unauthorized role rejected
        bad_val = await client.post(
            f"/api/triage/encounters/{encounter_id}/validate",
            json={"action": "Approve", "reviewer_id": "X", "reviewer_role": "unauthorized_user"},
        )
        assert bad_val.status_code == 403

        # Authorized physician approves
        good_val = await client.post(
            f"/api/triage/encounters/{encounter_id}/validate",
            json={"action": "Approve", "reviewer_id": "DR-NAFII", "reviewer_role": "emergency_physician"},
        )
        assert good_val.status_code == 200
        assert good_val.json()["validation_status"] == "approved"

        audit_res = await client.get(f"/api/reports/{encounter_id}/audit")
        assert audit_res.status_code == 200
        assert len(audit_res.json()["events"]) >= 2
