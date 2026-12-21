"""Patient history and authorized intake record routes."""

import json
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.database.connection import get_db_session
from app.database.repositories import EncounterRepository
from app.models.triage import TriageCompletion
from app.safety.audit import audit_sink
from app.safety.auth import ClinicianIdentity, require_clinician

router = APIRouter(prefix="/api/patients", tags=["Patients"])


def require_demo() -> None:
    if not settings.demo_enabled:
        raise HTTPException(status_code=404, detail="Synthetic scenarios are disabled.")


@router.get("/{patient_id}/history")
async def get_patient_history(
    patient_id: str,
    session: AsyncSession = Depends(get_db_session),
    identity: ClinicianIdentity | None = Depends(require_clinician),
) -> dict:
    """Retrieve stored triage encounters for a patient."""
    repo = EncounterRepository(session)
    records = await repo.get_patient_history(patient_id)
    audit_sink.record(
        encounter_id="HISTORY_QUERY",
        patient_id=patient_id,
        actor_id=identity.actor_id if identity else "api_client",
        actor_role=identity.role if identity else "clinician",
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
                "triage_completion": (
                    TriageCompletion.model_validate(rec.triage_completion).model_dump(mode="json")
                    if rec.triage_completion else None
                ),
            }
            for rec in records
        ],
    }


@router.get("/sample/p001", dependencies=[Depends(require_demo)])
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


# ---------------------------------------------------------------------------
# Pre-defined test scenarios (loaded from the synthetic test suite JSON).
# ---------------------------------------------------------------------------

_SCENARIO_FILE = Path(__file__).resolve().parent.parent / "data" / "patient_scenarios.json"
_SCENARIO_CACHE: Optional[dict[str, Any]] = None


def _load_scenarios_raw() -> dict[str, Any]:
    global _SCENARIO_CACHE
    if _SCENARIO_CACHE is None:
        with open(_SCENARIO_FILE, encoding="utf-8") as handle:
            _SCENARIO_CACHE = json.load(handle)
    return _SCENARIO_CACHE


def _vitals_to_payload(vitals: dict[str, Any]) -> dict[str, Any]:
    return {
        "age": vitals.get("age_years") if "age_years" in vitals else None,
        "heart_rate": vitals.get("heart_rate_bpm"),
        "oxygen_saturation": vitals.get("oxygen_saturation_spo2_percent"),
        "blood_pressure_systolic": vitals.get("systolic_bp_mmhg"),
        "blood_pressure_diastolic": vitals.get("diastolic_bp_mmhg"),
        "body_temperature": vitals.get("temperature_celsius"),
        "respiratory_rate": vitals.get("respiratory_rate_per_min"),
    }


def _normalize_scenario(entry: dict[str, Any], variant: str = "single") -> dict[str, Any]:
    """Convert one raw scenario entry into a PatientIntakePayload-shaped dict."""
    if variant == "baseline":
        block = entry["baseline"]
        patient_id = entry["patient_id"]
        vitals_raw = block["vital_signs"]
        narrative = block["narrative"]
        symptoms = block["reported_symptoms"]
        history = block.get("medical_history_allergies_medications", "") or ""
        notes = ""
    elif variant == "deterioration":
        block = entry["deterioration_reassessment"]
        patient_id = block.get("same_patient_id", entry["patient_id"])
        base_vitals = dict(entry["baseline"]["vital_signs"])
        base_vitals.update(block.get("change_only", {}) or {})
        vitals_raw = base_vitals
        narrative = block.get("updated_narrative", entry["baseline"]["narrative"])
        symptoms = entry["baseline"]["reported_symptoms"]
        history = entry["baseline"].get("medical_history_allergies_medications", "") or ""
        notes = ""
    else:
        patient_id = entry["patient_id"]
        vitals_raw = entry["vital_signs"]
        narrative = entry["narrative"]
        symptoms = entry["reported_symptoms"]
        history = entry.get("medical_history_allergies_medications", "") or ""
        notes = entry.get("triage_clinician_notes", "") or ""

    patient = entry["patient"]
    sex_map = {"Male": "M", "Female": "F"}
    age = patient["age_years"]
    vitals = _vitals_to_payload(vitals_raw)
    vitals["age"] = age

    return {
        "patient_id": patient_id,
        "age": age,
        "sex": sex_map.get(patient["sex"], "Unknown"),
        "patient_description": narrative,
        "clinical_notes": notes,
        "reported_symptoms": list(symptoms),
        "medical_history": history,
        "vital_signs": vitals,
        "image_references": [],
    }


def _scenario_descriptors() -> list[dict[str, str]]:
    raw = _load_scenarios_raw()
    out: list[dict[str, str]] = []
    for entry in raw["patients"]:
        pid = entry["patient_id"]
        name = entry["test_name"]
        if "baseline" in entry and "deterioration_reassessment" in entry:
            out.append({"id": f"{pid}-baseline", "patient_id": pid, "label": f"{pid} - {name} (baseline)"})
            out.append({"id": f"{pid}-deterioration", "patient_id": pid, "label": f"{pid} - {name} (deterioration)"})
        else:
            out.append({"id": pid, "patient_id": pid, "label": f"{pid} - {name}"})
    return out


def _find_entry(scenario_id: str) -> tuple[dict[str, Any], str]:
    raw = _load_scenarios_raw()
    for entry in raw["patients"]:
        pid = entry["patient_id"]
        if "baseline" in entry and "deterioration_reassessment" in entry:
            if scenario_id == f"{pid}-baseline":
                return entry, "baseline"
            if scenario_id == f"{pid}-deterioration":
                return entry, "deterioration"
        elif scenario_id == pid:
            return entry, "single"
    raise KeyError(scenario_id)


@router.get("/scenarios", dependencies=[Depends(require_demo)])
async def list_scenarios() -> dict:
    """List the pre-defined synthetic test scenarios available for intake."""
    return {"scenarios": _scenario_descriptors()}


@router.get("/scenarios/{scenario_id}", dependencies=[Depends(require_demo)])
async def get_scenario(scenario_id: str) -> dict:
    """Return one pre-defined scenario as a ready-to-run intake payload."""
    try:
        entry, variant = _find_entry(scenario_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Scenario '{scenario_id}' not found.") from exc
    return _normalize_scenario(entry, variant)
