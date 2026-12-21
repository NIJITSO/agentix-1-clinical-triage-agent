"""End-to-end LangGraph workflow & FastAPI integration tests (P001, follow-up questions, HITL)."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.agents import workflow as workflow_module
from app.agents.triage_agent import EmergencyTriageAgent
from app.config import settings
from app.main import app
from app.models.patient import ImageReference, PatientIntakeRequest, VitalSignsInput
from app.models.triage import (
    FollowUpAnswer,
    HumanValidationAction,
    MedicalImageAnalysisOutput,
    ModelExecutionStatus,
)

# Scripted clinician answers, keyed by the agent's question id
SCRIPTED_ANSWERS = {
    "bp_missing_with_chest_pain": {"blood_pressure_systolic": 96, "blood_pressure_diastolic": 64},
    "spo2_missing_with_symptoms": {"oxygen_saturation": 93},
    "rr_missing_with_dyspnea": {"respiratory_rate": 22},
    "temp_missing_with_fever": {"body_temperature": 38.2},
}


async def _answer_all_questions(agent: EmergencyTriageAgent, result: dict, max_rounds: int = 4) -> dict:
    """Answer each follow-up question the agent asks, then return the paused result."""
    rounds = 0
    while result.get("pending_question") and rounds < max_rounds:
        question = result["pending_question"]
        result = await agent.answer_follow_up(
            result["encounter_id"],
            FollowUpAnswer(
                vital_signs=SCRIPTED_ANSWERS.get(question["id"], {}),
                answered_by="NURSE-01",
            ),
        )
        rounds += 1
    return result


@pytest.mark.asyncio
async def test_report_is_blocked_until_narrative_is_structured(monkeypatch):
    """A model that jumps to the report must not hide a red flag in the narrative."""

    async def always_report(**kwargs):
        return {
            "action": "generate_report",
            "tool": None,
            "query": None,
            "question": None,
            "rationale": "Scripted: skip straight to the report.",
            "mode": "test",
        }

    monkeypatch.setattr(workflow_module.llm_service, "decide_next_step", always_report)

    agent = EmergencyTriageAgent()
    intake = PatientIntakeRequest(
        patient_id="P-GUARD",
        age=57,
        sex="M",
        patient_description="Sudden chest tightness since 40 minutes, feels sweaty.",
    )

    result = await agent.start_triage(intake)

    assert "TOOL_01" in [t["tool_id"] for t in result["tool_trace"]]
    assert any(
        d["chose"] == "run_tool: medical_nlp_extractor" and d["mode"] == "guard"
        for d in result["decision_trace"]
    )
    assert result["escalation_triggered"] is True
    assert result["safety_status"] == "urgent_human_assessment_required"


@pytest.mark.asyncio
async def test_p001_agent_asks_for_missing_blood_pressure_then_reassesses():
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

    # Safety still runs and escalates before the agent asks anything
    assert paused["safety_status"] == "urgent_human_assessment_required"
    assert paused["escalation_triggered"] is True
    assert paused["status"] == "awaiting_follow_up"
    assert paused["triage_report"] is None

    question = paused["pending_question"]
    assert question["id"] == "bp_missing_with_chest_pain"
    assert "blood_pressure_systolic" in question["fields"]

    # The decision trace shows what the agent knew and why it asked
    assert "Blood pressure" in paused["decision_trace"][0]["observed"]["missing_measurements"]
    assert any(d["chose"].startswith("ask_question") for d in paused["decision_trace"])

    after_answer = await agent.answer_follow_up(
        paused["encounter_id"],
        FollowUpAnswer(answer="96/64", answered_by="NURSE-01"),
    )
    assert after_answer["answered_questions"][0]["parsed_vital_signs"] == {
        "blood_pressure_systolic": 96.0,
        "blood_pressure_diastolic": 64.0,
    }

    final = await _answer_all_questions(agent, after_answer)
    assert final["validation_status"] == "pending_human_review"
    assert final["verification"]["supported"] is True

    report = final["triage_report"]
    assert report is not None
    assert "Chest pain" in report["symptoms"]
    assert "Difficulty breathing" in report["symptoms"]
    assert any("PROTO_CARDIO_001" in ref for ref in report["supporting_protocols"])

    tool_ids = [rec["tool_id"] for rec in final["tool_trace"]]
    assert "TOOL_01" in tool_ids
    assert "TOOL_02" in tool_ids
    assert "TOOL_04" in tool_ids
    assert "TOOL_05" in tool_ids
    assert "TOOL_07" in tool_ids
    assert "TOOL_08" in tool_ids

    # Clinician resumes workflow via HITL validation
    approved = await agent.submit_human_validation(
        final["encounter_id"],
        HumanValidationAction(
            action="Approve",
            reviewer_id="DR-MAR-01",
            reviewer_role="emergency_physician",
            additional_notes="Confirmed immediate cardiology bay placement.",
        ),
    )
    assert approved["validation_status"] == "approved"
    assert approved["triage_report"]["validation_status"] == "approved"
    assert approved["human_decision"]["reviewer_id"] == "DR-MAR-01"


@pytest.mark.asyncio
async def test_baseline_mode_is_fixed_pipeline_and_asks_no_questions():
    agent = EmergencyTriageAgent(mode="baseline")
    intake = PatientIntakeRequest(
        patient_id="P001B",
        age=58,
        patient_description="Chest pain and difficulty breathing.",
        reported_symptoms=["Chest pain", "Difficulty breathing"],
        vital_signs=VitalSignsInput(age=58, heart_rate=115, oxygen_saturation=91),
    )
    paused = await agent.start_triage(intake)

    assert paused["agent_mode"] == "baseline"
    assert paused["pending_question"] is None
    assert paused["triage_report"] is not None
    assert [d["mode"] for d in paused["decision_trace"]] == ["baseline_pipeline"] * len(paused["decision_trace"])
    # Safety still escalated, even for the baseline pipeline
    assert paused["safety_status"] == "urgent_human_assessment_required"


@pytest.mark.asyncio
async def test_hitl_request_additional_information_loops_back_and_re_evaluates():
    agent = EmergencyTriageAgent()
    intake = PatientIntakeRequest(
        patient_id="P002",
        age=35,
        patient_description="Mild cough since yesterday.",
        vital_signs=VitalSignsInput(age=35, heart_rate=84, oxygen_saturation=None),
    )

    first_pause = await agent.start_triage(intake)
    assert first_pause["pending_question"]["id"] == "spo2_missing_with_symptoms"
    assert "Oxygen saturation" in first_pause["decision_trace"][0]["observed"]["missing_measurements"]

    # Clinician skips the question, so the report is generated with SpO2 still missing
    paused = await agent.answer_follow_up(
        first_pause["encounter_id"], FollowUpAnswer(skip=True, answered_by="NURSE-02")
    )
    paused = await _answer_all_questions(agent, paused)
    assert any("Oxygen saturation" in item for item in paused["triage_report"]["missing_information"])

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
    re_paused = await _answer_all_questions(agent, re_paused)
    assert re_paused["safety_status"] == "urgent_human_assessment_required"
    assert re_paused["escalation_triggered"] is True
    assert re_paused["validation_status"] == "pending_human_review"


@pytest.mark.asyncio
async def test_tool_failure_is_gracefully_handled_and_reported(monkeypatch):
    agent = EmergencyTriageAgent()

    real_call = workflow_module.tool_gateway.call

    async def broken_rag(tool, payload):
        if tool == "medical_knowledge_retrieval":
            raise RuntimeError("Simulated RAG vector store offline")
        return await real_call(tool, payload)

    monkeypatch.setattr(workflow_module.tool_gateway, "call", broken_rag)

    intake = PatientIntakeRequest(
        patient_id="P003",
        age=64,
        patient_description="Severe chest pain.",
        vital_signs=VitalSignsInput(age=64, heart_rate=108, oxygen_saturation=96),
    )

    paused = await _answer_all_questions(agent, await agent.start_triage(intake))
    assert paused["triage_report"] is not None
    assert any("TOOL_04" in err for err in paused["errors"])
    assert any("TOOL_04" in err for err in paused["triage_report"]["tool_failures"])


@pytest.mark.asyncio
async def test_fastapi_endpoints_end_to_end():
    transport = ASGITransport(app=app)
    auth = {"Authorization": "Bearer test-physician-token"}
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        health_res = await client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        sample_res = await client.get("/api/patients/sample/p001")
        assert sample_res.status_code == 200
        p001_payload = sample_res.json()

        # An unauthenticated caller cannot start, read or answer an encounter.
        assert (await client.post("/api/triage/run", json=p001_payload)).status_code == 401
        assert (await client.get("/api/triage/encounters")).status_code == 401
        assert (await client.get("/api/triage/alerts")).status_code == 401

        run_res = await client.post("/api/triage/run", json=p001_payload, headers=auth)
        assert run_res.status_code == 200
        body = run_res.json()
        encounter_id = body["encounter_id"]
        assert body["safety_status"] == "urgent_human_assessment_required"
        assert body["status"] == "awaiting_follow_up"

        # Answer every follow-up question the agent asks
        rounds = 0
        while body.get("pending_question") and rounds < 4:
            question = body["pending_question"]
            answer_no_auth = await client.post(
                f"/api/triage/encounters/{encounter_id}/answer",
                json={"vital_signs": SCRIPTED_ANSWERS.get(question["id"], {}), "answered_by": "NURSE-03"},
            )
            assert answer_no_auth.status_code == 401
            answer_res = await client.post(
                f"/api/triage/encounters/{encounter_id}/answer",
                json={"vital_signs": SCRIPTED_ANSWERS.get(question["id"], {}), "answered_by": "NURSE-03"},
                headers=auth,
            )
            assert answer_res.status_code == 200
            body = answer_res.json()
            rounds += 1

        assert body["triage_report"] is not None
        assert body["verification"]["supported"] is True

        # Reading the encounter and its report also needs a token.
        assert (await client.get(f"/api/triage/encounters/{encounter_id}")).status_code == 401
        assert (await client.get(f"/api/reports/{encounter_id}")).status_code == 401
        read_ok = await client.get(f"/api/triage/encounters/{encounter_id}", headers=auth)
        assert read_ok.status_code == 200

        # A request body that claims a physician role has no authority without a token.
        no_token = await client.post(
            f"/api/triage/encounters/{encounter_id}/validate",
            json={"action": "Approve", "reviewer_id": "DR-NAFII", "reviewer_role": "emergency_physician"},
        )
        assert no_token.status_code == 401

        # An unknown token is rejected.
        bad_token = await client.post(
            f"/api/triage/encounters/{encounter_id}/validate",
            json={"action": "Approve"},
            headers={"Authorization": "Bearer not-a-real-token"},
        )
        assert bad_token.status_code == 403

        # A valid token for an unauthorized role is rejected.
        bad_role = await client.post(
            f"/api/triage/encounters/{encounter_id}/validate",
            json={"action": "Approve"},
            headers={"Authorization": "Bearer test-guest-token"},
        )
        assert bad_role.status_code == 403

        # Authorized physician approves. The body claims another role; the token wins.
        good_val = await client.post(
            f"/api/triage/encounters/{encounter_id}/validate",
            json={"action": "Approve", "reviewer_id": "SPOOF", "reviewer_role": "unauthorized_user"},
            headers={"Authorization": "Bearer test-physician-token"},
        )
        assert good_val.status_code == 200
        approved_body = good_val.json()
        assert approved_body["validation_status"] == "approved"
        assert approved_body["human_decision"]["reviewer_id"] == "DR-NAFII"
        assert approved_body["human_decision"]["reviewer_role"] == "emergency_physician"

        audit_res = await client.get(f"/api/reports/{encounter_id}/audit", headers=auth)
        assert audit_res.status_code == 200
        assert len(audit_res.json()["events"]) >= 2


@pytest.mark.asyncio
async def test_verification_rejects_unsupported_statement(monkeypatch):
    """A report statement with no input, tool or protocol source must be caught."""
    from app.safety.report_verifier import verify_report

    state = {
        "reported_symptoms": ["Chest pain"],
        "extracted_nlp": {"symptoms": ["Chest pain"], "warning_signs": ["Chest pain"]},
        "vital_signs_analysis": {
            "validated_measurements": {"heart_rate": 115},
            "abnormal_findings": ["Elevated heart rate (115 bpm)"],
            "missing_measurements": ["Blood pressure"],
        },
        "retrieved_protocols": {"protocol_references": ["PROTO_CARDIO_001: Chest pain (v1)"]},
        "warning_signs": ["Elevated heart rate"],
        "escalation_records": [],
    }
    good_report = {
        "symptoms": ["Chest pain"],
        "clinical_observations": ["Elevated heart rate (115 bpm)"],
        "warning_signs": ["Chest pain"],
        "supporting_protocols": ["PROTO_CARDIO_001: Chest pain (v1)"],
        "missing_information": ["Blood pressure"],
        "explanation": "Chest pain with an elevated heart rate. Blood pressure is missing.",
    }
    verdict = verify_report(report=good_report, state=state)
    assert verdict["supported"] is True

    bad_report = dict(good_report)
    bad_report["symptoms"] = ["Chest pain", "Left leg swelling"]
    bad_report["explanation"] = "Chest pain with suspected pulmonary embolism."
    verdict_bad = verify_report(report=bad_report, state=state)
    assert verdict_bad["supported"] is False
    assert any("Left leg swelling" in item for item in verdict_bad["unsupported"])
    assert any("explanation" in item for item in verdict_bad["unsupported"])

    contradictory = {**good_report, "explanation": "No protocol references are available."}
    verdict_conflict = verify_report(report=contradictory, state=state, require_structured_explanation=True)
    assert not verdict_conflict["supported"]
    assert any("explanation" in item for item in verdict_conflict["unsupported"])


@pytest.mark.asyncio
async def test_agent_chooses_imaging_when_an_image_is_attached(monkeypatch, tmp_path):
    """The agent must run TOOL_03 on need and carry its findings into the report."""
    monkeypatch.setattr(settings, "upload_dir", tmp_path)
    (tmp_path / "cxr.png").write_bytes(b"fake-image")

    def fake_analyzer(input_data):
        return MedicalImageAnalysisOutput(
            image_type=input_data.image_type,
            selected_pipeline="densenet121_cxr",
            model_backend="torchxrayvision:densenet121-res224-all",
            model_status=ModelExecutionStatus(
                model_identifier="densenet121-res224-all",
                model_configured=True,
                dependencies_installed=True,
                weights_available=True,
                model_loaded=True,
                inference_status="completed",
                inference_duration_ms=120.0,
                load_duration_ms=150.0,
            ),
            candidate_findings=["Pneumonia (raw uncalibrated score: 0.71)"],
            limitations=["Raw model scores are not calibrated clinical probabilities."],
            analysis_status="completed",
        )

    real_call = workflow_module.tool_gateway.call

    async def guarded_call(tool, payload):
        if tool == "medical_image_analyzer":
            probe = type("Probe", (), {"image_type": payload.get("image_type", "X-ray")})()
            return fake_analyzer(probe).model_dump(mode="json"), "test"
        return await real_call(tool, payload)

    monkeypatch.setattr(workflow_module.tool_gateway, "call", guarded_call)

    agent = EmergencyTriageAgent()
    intake = PatientIntakeRequest(
        patient_id="P_IMG",
        age=24,
        sex="M",
        patient_description="Ankle sprain after football.",
        reported_symptoms=["Ankle sprain"],
        vital_signs=VitalSignsInput(
            age=24,
            heart_rate=76,
            oxygen_saturation=99,
            blood_pressure_systolic=122,
            blood_pressure_diastolic=78,
            body_temperature=36.7,
            respiratory_rate=15,
        ),
        image_references=[ImageReference(image_path="cxr.png", image_type="X-ray")],
    )

    result = await agent.start_triage(intake)

    trace_by_id = {t["tool_id"]: t for t in result["tool_trace"]}
    assert "TOOL_03" in trace_by_id
    assert trace_by_id["TOOL_03"]["status"] == "success"
    assert any(d["chose"] == "run_tool: medical_image_analyzer" for d in result["decision_trace"])
    assert "Pneumonia" in " ".join(result["observations"]["image_findings"])

    report = result["triage_report"]
    assert report is not None
    assert any("Pneumonia" in item for item in report["image_findings_summary"])
    assert result["verification"]["supported"] is True


@pytest.mark.asyncio
async def test_image_path_outside_upload_folder_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "upload_dir", tmp_path)
    agent = EmergencyTriageAgent()
    intake = PatientIntakeRequest(
        patient_id="P_IMG_BAD",
        age=30,
        patient_description="Mild cough.",
        reported_symptoms=["Cough"],
        vital_signs=VitalSignsInput(age=30, heart_rate=80, oxygen_saturation=98),
        image_references=[ImageReference(image_path="C:/Windows/win.ini", image_type="X-ray")],
    )

    result = await agent.start_triage(intake)
    assert any("upload folder" in error for error in result["errors"])
    image_traces = [t for t in result["tool_trace"] if t["tool_id"] == "TOOL_03"]
    assert all(t["status"] == "failed" for t in image_traces)
