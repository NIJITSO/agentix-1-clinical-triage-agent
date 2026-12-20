"""Clinical triage report and audit trail endpoints."""

import json
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.connection import get_db_session
from app.database.repositories import EncounterRepository
from app.safety.audit import audit_sink
from app.safety.auth import ClinicianIdentity, require_clinician

router = APIRouter(prefix="/api/reports", tags=["Reports"])


@router.get("/{encounter_id}")
async def get_clinical_report(
    encounter_id: str,
    session: AsyncSession = Depends(get_db_session),
    identity: ClinicianIdentity | None = Depends(require_clinician),
) -> dict:
    """Fetch the structured explainable triage report for an encounter."""
    repo = EncounterRepository(session)
    rec = await repo.get_encounter(encounter_id)
    if rec is None or not rec.report_json:
        raise HTTPException(status_code=404, detail=f"Report for encounter '{encounter_id}' not found.")

    return {
        "encounter_id": rec.encounter_id,
        "patient_id": rec.patient_id,
        "validation_status": rec.validation_status,
        "report": json.loads(rec.report_json),
        "tool_trace": json.loads(rec.tool_trace_json) if rec.tool_trace_json else [],
        "human_decision": json.loads(rec.human_decision_json) if rec.human_decision_json else None,
    }


@router.get("/{encounter_id}/audit")
async def get_encounter_audit_trail(
    encounter_id: str,
    session: AsyncSession = Depends(get_db_session),
    identity: ClinicianIdentity | None = Depends(require_clinician),
) -> dict:
    """Retrieve audit trail events recorded for a given encounter."""
    events = {event.audit_id: event for event in audit_sink.get_events(encounter_id)}
    for event in await EncounterRepository(session).list_audit_events(encounter_id):
        events[event.audit_id] = event
    return {
        "encounter_id": encounter_id,
        "events": [
            event.model_dump(mode="json")
            for event in sorted(events.values(), key=lambda event: event.timestamp)
        ],
    }
