"""Triage workflow orchestration, HITL validation, and alert routes."""

import json
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.triage_agent import triage_agent
from app.database.connection import get_db_session
from app.database.repositories import EncounterRepository
from app.models.patient import PatientIntakeRequest
from app.models.triage import HumanValidationAction
from app.tools.escalation_tool import ACTIVE_ALERTS

router = APIRouter(prefix="/api/triage", tags=["Triage"])


@router.post("/run")
async def run_triage_workflow(intake: PatientIntakeRequest) -> dict:
    """Start EmergencyTriageAgent workflow up to the mandatory human-validation checkpoint."""
    result = await triage_agent.start_triage(intake)
    return result


@router.post("/encounters/{encounter_id}/validate")
async def validate_triage_encounter(
    encounter_id: str,
    decision: HumanValidationAction,
) -> dict:
    """Submit a clinician HITL decision (Approve, Modify, Reject, or Request_additional_information)."""
    try:
        return await triage_agent.submit_human_validation(encounter_id, decision)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/encounters")
async def list_triage_encounters(
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    """List recent triage encounters for the clinical monitoring dashboard."""
    repo = EncounterRepository(session)
    records = await repo.list_encounters(limit=50)
    return {
        "encounters": [
            {
                "encounter_id": rec.encounter_id,
                "patient_id": rec.patient_id,
                "safety_status": rec.safety_status,
                "validation_status": rec.validation_status,
                "intake": json.loads(rec.intake_json),
                "report": json.loads(rec.report_json) if rec.report_json else None,
                "tool_trace": json.loads(rec.tool_trace_json) if rec.tool_trace_json else [],
                "human_decision": json.loads(rec.human_decision_json) if rec.human_decision_json else None,
                "updated_at": rec.updated_at.isoformat(),
            }
            for rec in records
        ]
    }


@router.get("/encounters/{encounter_id}")
async def get_triage_encounter(
    encounter_id: str,
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    """Retrieve live or persisted state for a specific encounter."""
    live = await triage_agent.get_encounter_state(encounter_id)
    if live is not None:
        return live

    repo = EncounterRepository(session)
    rec = await repo.get_encounter(encounter_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Encounter '{encounter_id}' not found.")

    return {
        "encounter_id": rec.encounter_id,
        "patient_id": rec.patient_id,
        "safety_status": rec.safety_status,
        "validation_status": rec.validation_status,
        "escalation_triggered": rec.safety_status == "urgent_human_assessment_required",
        "escalation_records": [],
        "execution_plan": [],
        "tool_trace": json.loads(rec.tool_trace_json) if rec.tool_trace_json else [],
        "triage_report": json.loads(rec.report_json) if rec.report_json else None,
        "errors": [],
        "human_decision": json.loads(rec.human_decision_json) if rec.human_decision_json else None,
    }


@router.get("/alerts")
async def get_active_alerts() -> dict:
    """Return recent clinical escalation notifications dispatched by TOOL_08."""
    return {"alerts": ACTIVE_ALERTS}


@router.websocket("/ws/alerts")
async def alerts_websocket(websocket: WebSocket) -> None:
    """Simple WebSocket endpoint streaming current escalation alert snapshot."""
    await websocket.accept()
    try:
        await websocket.send_json({"alerts": ACTIVE_ALERTS})
        while True:
            await websocket.receive_text()
            await websocket.send_json({"alerts": ACTIVE_ALERTS})
    except WebSocketDisconnect:
        return
