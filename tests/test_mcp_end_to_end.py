"""API regressions exercised with a real MCP subprocess and deterministic engines."""

import json
from concurrent.futures import ThreadPoolExecutor
from shutil import copytree

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import create_async_engine

from app.agents.triage_agent import EmergencyTriageAgent
from app.api import triage_routes
from app.config import settings
from app.database import connection
from app.main import app
from app.mcp.client import MCPUnavailable, mcp_client
from app.services.medical_protocol_service import protocol_service
from app.services.llm_service import PlannerUnavailable, llm_service
from app.services.tool_gateway import tool_gateway


AUTH = {"Authorization": "Bearer test-physician-token"}
NURSE = {"Authorization": "Bearer test-nurse-token"}
QUERY = {"clinical_question": "testonlyindigo testonlyquartz testonlycobalt"}


@pytest.fixture
def mcp_api(monkeypatch, tmp_path):
    knowledge_dir = tmp_path / "knowledge_base"
    copytree(settings.knowledge_base_dir, knowledge_dir)
    database_url = f"sqlite+aiosqlite:///{(tmp_path / 'triage.db').as_posix()}"
    engine = create_async_engine(database_url)
    monkeypatch.setattr(connection, "engine", engine)
    monkeypatch.setitem(connection.AsyncSessionLocal.kw, "bind", engine)
    monkeypatch.setattr(settings, "enable_mcp_tools", True)
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "uploads")
    monkeypatch.setattr(protocol_service, "knowledge_base_dir", knowledge_dir)
    monkeypatch.setenv("AGENTIX_DATABASE_URL", database_url)
    monkeypatch.setenv("AGENTIX_KNOWLEDGE_BASE_DIR", str(knowledge_dir))
    monkeypatch.setenv("AGENTIX_ENABLE_MCP_TOOLS", "true")

    with TestClient(app) as client:
        try:
            yield client
        finally:
            client.portal.call(engine.dispose)
            monkeypatch.setattr(protocol_service, "knowledge_base_dir", settings.knowledge_base_dir)
            protocol_service.load_protocols()


def test_mcp_escalation_is_visible_on_alert_and_audit_endpoints(mcp_api, monkeypatch):
    scenario = mcp_api.get("/api/patients/sample/p001").json()
    call_mcp = mcp_client.call
    for expected_transport in ("mcp", "in-process-fallback"):
        if expected_transport == "in-process-fallback":
            async def drop_escalation_response(tool, payload, timeout=None):
                result = await call_mcp(tool, payload, timeout)
                if tool == "clinical_escalation":
                    raise MCPUnavailable("Simulated lost response after the MCP commit")
                return result

            monkeypatch.setattr(mcp_client, "call", drop_escalation_response)

        response = mcp_api.post("/api/triage/run", json=scenario, headers=AUTH)
        assert response.status_code == 200, response.text
        encounter = response.json()
        encounter_id = encounter["encounter_id"]
        alert, = encounter["escalation_records"]
        escalation_call, = [step for step in encounter["tool_trace"] if step["tool_id"] == "TOOL_08"]
        assert escalation_call["input_summary"]["transport"] == expected_transport

        response = mcp_api.get("/api/triage/alerts", headers=AUTH)
        assert response.status_code == 200, response.text
        snapshot = response.json()
        assert [entry for entry in snapshot["alerts"] if entry["encounter_id"] == encounter_id] == [
            {**alert, "encounter_id": encounter_id, "patient_id": encounter["patient_id"]}
        ]
        with mcp_api.websocket_connect("/api/triage/ws/alerts?token=test-physician-token") as socket:
            assert socket.receive_json() == snapshot

        audit_response = mcp_api.get(f"/api/reports/{encounter_id}/audit", headers=AUTH)
        assert audit_response.status_code == 200, audit_response.text
        events = audit_response.json()["events"]
        assert len({event["audit_id"] for event in events}) == len(events)
        assert {event["event_type"] for event in events} >= {
            "ENCOUNTER_INTAKE_STARTED", "PATIENT_RECORD_READ", "CLINICAL_ESCALATION_DISPATCHED"
        }
        escalation, = [event for event in events if event["event_type"] == "CLINICAL_ESCALATION_DISPATCHED"]
        assert escalation["audit_id"] == alert["audit_reference"]
        assert escalation["details"]["alert_id"] == alert["alert_id"]


def test_mcp_retrieval_refreshes_after_upload_and_approval(mcp_api):
    def retrieve():
        result, transport = mcp_api.portal.call(tool_gateway.call, "medical_knowledge_retrieval", QUERY)
        assert transport == "mcp"
        return {item["document_id"]: item for item in result["retrieved_documents"]}

    before_upload = retrieve()
    upload = mcp_api.post(
        "/api/knowledge/documents",
        data={"title": QUERY["clinical_question"], "category": "Emergency triage"},
        files={"file": ("protocol.txt", f"{QUERY['clinical_question']} synthetic test document.", "text/plain")},
        headers=AUTH,
    )
    assert upload.status_code == 201, upload.text
    document_id = upload.json()["document"]["document_id"]
    assert document_id not in before_upload
    assert retrieve()[document_id]["approval_status"] == "pending_review"

    approval = mcp_api.post(f"/api/knowledge/documents/{document_id}/approve", headers=AUTH)
    assert approval.status_code == 200, approval.text
    approved_hit = retrieve()[document_id]
    assert approved_hit["approval_status"] == "approved_protocol"
    assert QUERY["clinical_question"] in approved_hit["passage"]


def test_review_addenda_reassess_new_vitals_and_notes_through_mcp(mcp_api):
    response = mcp_api.post(
        "/api/triage/run?mode=baseline",
        headers=AUTH,
        json={
            "patient_id": "DEMO-REASSESS",
            "age": 34,
            "patient_description": "Mild cough.",
            "vital_signs": {
                "heart_rate": 78, "oxygen_saturation": 98, "blood_pressure_systolic": 120,
                "blood_pressure_diastolic": 78, "respiratory_rate": 16, "body_temperature": 37,
            },
        },
    )
    assert response.status_code == 200, response.text
    initial = response.json()
    assert initial["safety_status"] == "routine"
    encounter = initial["encounter_id"]
    path = f"/api/triage/encounters/{encounter}/validate"

    invalid_response = mcp_api.post(path, headers=AUTH, json={
        "action": "Request_additional_information", "additional_vital_signs": {"oxygen_saturation": 0},
    })
    assert invalid_response.status_code == 200, invalid_response.text
    invalid = invalid_response.json()
    assert not invalid["escalation_triggered"]
    assert invalid["safety_status"] == "elevated_attention"

    vitals_response = mcp_api.post(path, headers=AUTH, json={
        "action": "Request_additional_information", "additional_vital_signs": {"oxygen_saturation": 88},
    })
    assert vitals_response.status_code == 200, vitals_response.text
    vitals = vitals_response.json()
    assert vitals["status"] == "awaiting_human_validation"
    assert [alert["alert_type"] for alert in vitals["escalation_records"]] == ["RED_FLAG_HYPOXEMIA"]
    assert vitals["tool_trace"][len(invalid["tool_trace"])]["tool_id"] == "TOOL_02"

    note = "The patient now has sudden slurred speech and facial droop."
    note_response = mcp_api.post(f"{path}/stream", headers=AUTH, json={
        "action": "Request_additional_information", "additional_notes": note,
    })
    assert note_response.status_code == 200, note_response.text
    events = [json.loads(line) for line in note_response.text.splitlines() if line]
    assert not any(event["type"] == "error" for event in events), events
    final_state = mcp_api.get(f"/api/triage/encounters/{encounter}", headers=AUTH).json()
    assert final_state["status"] == "awaiting_human_validation"
    assert final_state["safety_status"] == "urgent_human_assessment_required"
    assert {alert["alert_type"] for alert in final_state["escalation_records"]} == {
        "RED_FLAG_HYPOXEMIA", "RED_FLAG_NEUROLOGICAL_EMERGENCY",
    }
    new_tools = final_state["tool_trace"][len(vitals["tool_trace"]):]
    assert [tool["tool_id"] for tool in new_tools[:3]] == ["TOOL_02", "TOOL_01", "TOOL_08"]
    assert all(tool["input_summary"]["transport"] == "mcp" for tool in new_tools[:3])
    assert final_state["triage_report"]["report_id"] != vitals["triage_report"]["report_id"]

    approved = mcp_api.post(path, headers=AUTH, json={"action": "Approve"})
    assert approved.status_code == 200 and approved.json()["validation_status"] == "approved"
    stored = mcp_api.get("/api/triage/encounters", headers=AUTH).json()["encounters"]
    intake = next(item["intake"] for item in stored if item["encounter_id"] == encounter)
    assert note in intake["clinical_notes"]
    measurements = intake.get("vital_signs") or intake["raw_vital_signs"]
    assert measurements["oxygen_saturation"] == 88
    assert intake["patient_description"] == "Mild cough."
    assert intake["original_intake"]["vital_signs"]["oxygen_saturation"] == 98


def test_clinicians_claim_and_acknowledge_mcp_alerts(mcp_api):
    case = mcp_api.get("/api/patients/sample/p001").json()
    run = mcp_api.post("/api/triage/run", json=case, headers=AUTH)
    assert run.status_code == 200, run.text
    encounter = run.json()["encounter_id"]
    alert, = run.json()["escalation_records"]
    reference = alert["audit_reference"]
    handoff_path = f"/api/triage/alerts/{reference}"
    assert mcp_api.post(f"{handoff_path}/claim").status_code == 401
    assert mcp_api.post(f"{handoff_path}/acknowledge", headers=AUTH).status_code == 409

    with ThreadPoolExecutor(max_workers=2) as workers:
        claims = list(workers.map(
            lambda headers: mcp_api.post(f"{handoff_path}/claim", headers=headers), (AUTH, NURSE)
        ))
    assert sorted(result.status_code for result in claims) == [200, 409]
    won = claims[0].status_code == 200
    owner, other = (AUTH, NURSE) if won else (NURSE, AUTH)
    owner_id = "DR-NAFII" if won else "NURSE-02"
    claimed = claims[0 if won else 1].json()["handoff"]
    assert claimed["owner_id"] == owner_id
    assert claimed["acknowledged_at"] is None
    assert mcp_api.post(f"{handoff_path}/claim", headers=owner).json()["handoff"] == claimed
    assert mcp_api.post(f"{handoff_path}/acknowledge", headers=other).status_code == 409

    token = owner["Authorization"].split()[1]
    with mcp_api.websocket_connect(f"/api/triage/ws/alerts?token={token}") as socket:
        assert socket.receive_json()["alerts"][0]["handoff"] == claimed
        acknowledgment = mcp_api.post(f"{handoff_path}/acknowledge", headers=owner)
        assert acknowledgment.status_code == 200, acknowledgment.text
        acknowledged = acknowledgment.json()["handoff"]
        assert acknowledged["acknowledged_at"]
        assert mcp_api.post(f"{handoff_path}/acknowledge", headers=owner).json()["handoff"] == acknowledged
        socket.send_text("refresh")
        assert socket.receive_json()["alerts"][0]["handoff"] == acknowledged

    assert mcp_api.get("/api/triage/alerts", headers=other).json()["alerts"][0]["handoff"] == {
        **acknowledged, "owned_by_you": False,
    }
    encounter_state = mcp_api.get(f"/api/triage/encounters/{encounter}", headers=owner).json()
    assert encounter_state["escalation_records"][0]["handoff"] == acknowledged
    assert encounter_state["safety_status"] == "urgent_human_assessment_required"
    records = mcp_api.get(f"/api/reports/{encounter}/audit", headers=owner).json()["events"]
    assert [(entry["event_type"], entry["actor_id"]) for entry in records if entry["event_type"].startswith(
        "CLINICAL_ALERT_"
    )] == [
        ("CLINICAL_ALERT_CLAIMED", owner_id), ("CLINICAL_ALERT_ACKNOWLEDGED", owner_id),
    ]


def test_triage_queue_promotes_patient_after_new_vitals_through_mcp(mcp_api):
    def start_patient(patient_id, **measurements):
        vitals = {
            "heart_rate": 78, "oxygen_saturation": 98, "blood_pressure_systolic": 120,
            "blood_pressure_diastolic": 78, "respiratory_rate": 16, "body_temperature": 37,
        }
        response = mcp_api.post("/api/triage/run", headers=AUTH, json={
            "patient_id": patient_id,
            "age": 34,
            "patient_description": "Mild cough.",
            "vital_signs": {**vitals, **measurements},
        })
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "awaiting_human_validation"
        return response.json()["encounter_id"]

    def ranked_patients():
        response = mcp_api.get("/api/triage/encounters", headers=AUTH)
        assert response.status_code == 200, response.text
        return [(entry["patient_id"], entry["safety_status"]) for entry in response.json()["encounters"]]

    reassessed = start_patient("QUEUE-A")
    start_patient("QUEUE-B", oxygen_saturation=90)
    start_patient("QUEUE-C", heart_rate=110)

    urgent = "urgent_human_assessment_required"
    elevated = "elevated_attention"
    assert ranked_patients() == [("QUEUE-B", urgent), ("QUEUE-C", elevated), ("QUEUE-A", "routine")]

    response = mcp_api.post(f"/api/triage/encounters/{reassessed}/validate/stream", headers=AUTH, json={
        "action": "Request_additional_information", "additional_vital_signs": {"oxygen_saturation": 88},
    })
    assert response.status_code == 200, response.text
    events = [json.loads(line) for line in response.text.splitlines() if line]
    assert not any(event["type"] == "error" for event in events), events
    updated = mcp_api.get(f"/api/triage/encounters/{reassessed}", headers=AUTH).json()
    assert updated["status"] == "awaiting_human_validation"
    assert [alert["alert_type"] for alert in updated["escalation_records"]] == ["RED_FLAG_HYPOXEMIA"]
    assert any(
        step["tool_id"] == "TOOL_08" and step["input_summary"]["transport"] == "mcp"
        for step in updated["tool_trace"]
    )
    assert ranked_patients() == [("QUEUE-A", urgent), ("QUEUE-B", urgent), ("QUEUE-C", elevated)]


def test_complete_triage_removes_only_reviewed_encounter_and_preserves_history(mcp_api, monkeypatch):
    intake = mcp_api.get("/api/patients/sample/p001").json()
    intake["vital_signs"].update({
        "blood_pressure_systolic": 120, "blood_pressure_diastolic": 78,
        "body_temperature": 37, "respiratory_rate": 16,
    })
    start = mcp_api.post("/api/triage/run", json=intake, headers=AUTH)
    assert start.status_code == 200, start.text
    initial = start.json()
    assert initial["status"] == "awaiting_human_validation"
    encounter_id = initial["encounter_id"]
    url = f"/api/triage/encounters/{encounter_id}"
    complete_url = f"{url}/complete"
    history_url = f"/api/patients/{initial['patient_id']}/history"
    report_url = f"/api/reports/{encounter_id}"

    assert mcp_api.post(complete_url).status_code == 401
    assert mcp_api.post(complete_url, headers={"Authorization": "Bearer test-guest-token"}).status_code == 403
    assert mcp_api.post("/api/triage/encounters/unknown/complete", headers=AUTH).status_code == 404
    assert mcp_api.post(complete_url, headers=AUTH).status_code == 409

    alert, = initial["escalation_records"]
    handoff = f"/api/triage/alerts/{alert['audit_reference']}"
    for action in ("claim", "acknowledge"):
        assert mcp_api.post(f"{handoff}/{action}", headers=NURSE).status_code == 200
    approved = mcp_api.post(f"{url}/validate", json={"action": "Approve"}, headers=AUTH)
    assert approved.status_code == 200, approved.text
    report = mcp_api.get(report_url, headers=AUTH).json()
    record, = mcp_api.get(history_url, headers=AUTH).json()["encounters"]
    assert record["triage_completion"] is None

    # A different visit for the same patient remains in the active queue.
    next_visit = mcp_api.post("/api/triage/run", json=intake, headers=AUTH)
    assert next_visit.status_code == 200, next_visit.text
    next_id = next_visit.json()["encounter_id"]

    def queue_ids():
        queue = mcp_api.get("/api/triage/encounters", headers=AUTH).json()["encounters"]
        return [item["encounter_id"] for item in queue]

    assert queue_ids() == [encounter_id, next_id]
    with ThreadPoolExecutor(max_workers=2) as workers:
        responses = list(workers.map(lambda headers: mcp_api.post(complete_url, headers=headers), (AUTH, NURSE)))
    assert all(response.status_code == 200 for response in responses), [response.text for response in responses]
    completion = responses[0].json()
    assert responses[1].json() == completion
    assert completion["encounter_id"] == encounter_id
    assert completion["completed_by"] in {"DR-NAFII", "NURSE-02"}
    assert queue_ids() == [next_id]
    assert mcp_api.get(report_url, headers=AUTH).json() == report
    assert mcp_api.post(f"{url}/validate/stream", json={"action": "Reject"}, headers=AUTH).status_code == 409
    assert mcp_api.post("/api/triage/run", json={**intake, "encounter_id": encounter_id}, headers=AUTH).status_code == 409

    # Recreate the in-memory agent to exercise durable reads without its checkpoint.
    monkeypatch.setattr(triage_routes, "triage_agent", EmergencyTriageAgent())
    assert queue_ids() == [next_id]
    next_record, archived_record = mcp_api.get(history_url, headers=AUTH).json()["encounters"]
    assert archived_record == {**record, "triage_completion": completion}
    assert next_record["encounter_id"] == next_id and next_record["triage_completion"] is None
    archived = mcp_api.get(url, headers=AUTH).json()
    assert archived["triage_completion"] == completion
    assert archived["triage_report"] == report["report"]
    assert archived["escalation_records"][0]["handoff"]["acknowledged_at"]
    events = mcp_api.get(f"{report_url}/audit", headers=AUTH).json()["events"]
    event, = [item for item in events if item["event_type"] == "TRIAGE_COMPLETED"]
    assert event["actor_id"] == completion["completed_by"]


def test_required_llm_pauses_and_retries_without_skipping_safety(mcp_api, monkeypatch):
    monkeypatch.setattr(settings, "require_llm_planner", True)
    unavailable = True

    async def choose(*, system_prompt, observations, options):
        if unavailable:
            raise PlannerUnavailable("The model is offline.")
        step = llm_service._rule_based_step(observations=observations, options=options)
        return {**step, "mode": "test_llm", "model": "test-model"}

    monkeypatch.setattr(llm_service, "decide_next_step", choose)
    intake = mcp_api.get("/api/patients/sample/p001").json()
    intake["vital_signs"].update({
        "blood_pressure_systolic": 120, "blood_pressure_diastolic": 78,
        "body_temperature": 37, "respiratory_rate": 16,
    })
    assert mcp_api.post("/api/triage/run?mode=baseline", json=intake, headers=AUTH).status_code == 409
    response = mcp_api.post("/api/triage/run", json=intake, headers=AUTH)
    assert response.status_code == 200, response.text
    paused = response.json()
    assert paused["status"] == "planner_paused"
    assert not paused["triage_report"]
    assert paused["escalation_records"][0]["alert_type"] == "RED_FLAG_HYPOXEMIA"
    assert [step["mode"] for step in paused["decision_trace"]] == ["planner_unavailable"]

    unavailable = False
    url = f"/api/triage/encounters/{paused['encounter_id']}/retry-planner/stream"
    response = mcp_api.post(url, headers=AUTH)
    assert response.status_code == 200, response.text
    events = [json.loads(line) for line in response.text.splitlines()]
    assert not any(event["type"] == "error" for event in events), events
    result, = [event["result"] for event in events if event["type"] == "result"]
    assert result["status"] == "awaiting_human_validation"
    assert result["planner_error"] is None
    assert result["triage_report"]
    assert {step["mode"] for step in result["decision_trace"][1:]} == {"test_llm"}
    repeat = next(step for step in result["decision_trace"] if step["chose"] == "repeat_search")
    assert repeat["mode"] == "test_llm"
    assert sum(step["tool_id"] == "TOOL_04" for step in result["tool_trace"]) == 2
    assert result["decision_trace"][-1]["chose"] == "generate_report"


def test_reopening_database_resumes_question_and_review_and_keeps_original_intake(monkeypatch, tmp_path):
    database_url = f"sqlite+aiosqlite:///{(tmp_path / 'restart.db').as_posix()}"
    engine = create_async_engine(database_url)
    monkeypatch.setattr(connection, "engine", engine)
    monkeypatch.setitem(connection.AsyncSessionLocal.kw, "bind", engine)

    with TestClient(app) as first:
        case = first.get("/api/patients/sample/p001").json()
        case["medical_history"] = "Synthetic prior history for source preservation."
        intake = first.post("/api/triage/run", headers=AUTH, json=case).json()
        assert intake["status"] == "awaiting_follow_up"
        encounter_id = intake["encounter_id"]

    url = f"/api/triage/encounters/{encounter_id}"
    with TestClient(app) as second:
        paused = second.get(url, headers=AUTH).json()
        assert paused["decision_trace"] == intake["decision_trace"]
        answer = second.post(f"{url}/answer", headers=NURSE, json={"vital_signs": {
            "blood_pressure_systolic": 100, "blood_pressure_diastolic": 65,
            "body_temperature": 37, "respiratory_rate": 18,
        }})
        assert answer.status_code == 200, answer.text
        assert answer.json()["status"] == "awaiting_human_validation"

    with TestClient(app) as third:
        decision = third.post(f"{url}/validate", headers=AUTH, json={"action": "Approve"})
        assert decision.status_code == 200, decision.text
        assert decision.json()["validation_status"] == "approved"

    with TestClient(app) as fourth:
        archived = fourth.get(f"/api/patients/{case['patient_id']}/history", headers=AUTH).json()["encounters"][0]
        source = archived["intake"]
        assert source["patient_description"] == case["patient_description"]
        assert source["medical_history"] == case["medical_history"]
        assert source["original_intake"]["vital_signs"]["blood_pressure_systolic"] is None
        assert source["vital_signs"]["blood_pressure_systolic"] == 100
        events = fourth.get(f"/api/reports/{encounter_id}/audit", headers=AUTH).json()["events"]
        recorded = next(event for event in events if event["event_type"] == "HUMAN_VALIDATION_APPROVE")
        assert recorded["actor_id"] == "DR-NAFII"
        assert recorded["details"]["action"] == "Approve"
        fourth.portal.call(engine.dispose)
