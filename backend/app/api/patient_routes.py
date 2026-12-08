"""Patient history and authorized intake record routes."""

import json
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.connection import get_db_session
from app.database.repositories import EncounterRepository
from app.safety.audit import audit_sink

router = APIRouter(prefix="/api/patients", tags=["Patients"])


@router.get("/{patient_id}/history")
async def get_patient_history(
    patient_id: str,
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    """Retrieve stored triage encounters for a patient."""
    repo = EncounterRepository(session)
    records = await repo.get_patient_history(patient_id)
    audit_sink.record(
        encounter_id="HISTORY_QUERY",
        patient_id=patient_id,
        actor_id="api_client",
        actor_role="clinician",
        event_type="PATIENT_HISTORY_ACCESSED",
        details={"records_returned": len(records)},
    )
    return {
        "patient_id": patient_id,
        "encounters": [
            {
                "encounter_id": rec.encounter_id,
                "safety_status": rec.safety_status,
                "validation_status": rec.validation_status,
                "intake": json.loads(rec.intake_json),
                "report": json.loads(rec.report_json) if rec.report_json else None,
                "created_at": rec.created_at.isoformat(),
                "updated_at": rec.updated_at.isoformat(),
            }
            for rec in records
        ],
    }


@router.get("/sample/p001")
async def get_sample_p001_scenario() -> dict:
    """Return the synthetic P001 emergency scenario payload for demonstration."""
    return {
        "patient_id": "P001",
        "age": 58,
        "sex": "M",
        "patient_description": "58-year-old patient with acute chest pain and difficulty breathing.",
        "clinical_notes": "Arrived at triage clutching chest; blood pressure, temperature, and respiratory rate not yet recorded.",
        "reported_symptoms": ["Chest pain", "Difficulty breathing"],
        "vital_signs": {
            "age": 58,
            "heart_rate": 115,
            "oxygen_saturation": 91,
            "blood_pressure_systolic": None,
            "blood_pressure_diastolic": None,
            "body_temperature": None,
            "respiratory_rate": None,
        },
        "image_references": [],
    }
