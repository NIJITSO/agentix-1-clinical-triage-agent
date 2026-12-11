"""Triage workflow orchestration, HITL validation, and alert routes."""

import json
from pathlib import Path
from typing import Any, Literal, Optional
from uuid import uuid4
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.triage_agent import triage_agent
from app.config import PROJECT_ROOT, settings
from app.database.connection import get_db_session
from app.database.repositories import EncounterRepository
from app.models.patient import PatientIntakeRequest
from app.models.triage import HumanValidationAction
from app.services.device_integration_service import (
    parse_fhir_observation_bundle_detailed,
    parse_hl7v2_oru_message_detailed,
)
from app.tools.escalation_tool import ACTIVE_ALERTS
from app.tools.medical_image_tool import SUPPORTED_IMAGE_EXTENSIONS, MedicalImageInput, run_medical_image_analyzer

router = APIRouter(prefix="/api/triage", tags=["Triage"])
UPLOADS_DIR = PROJECT_ROOT / "backend" / "uploads"


@router.post("/upload-image")
async def upload_medical_image(
    file: UploadFile = File(...),
    image_type: Literal["X-ray", "CT", "MRI", "Other"] = "X-ray",
    clinical_context: Optional[str] = None,
) -> dict:
    """Upload a PNG/JPEG/DICOM medical image with size/corruption checks and TOOL_03 preprocessing."""
    filename = Path(file.filename or "upload.bin").name
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image extension '{ext}'. Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File size ({len(content)} bytes) exceeds max upload limit ({settings.max_upload_bytes} bytes).",
        )

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOADS_DIR / f"{uuid4().hex[:10]}_{filename}"
    dest.write_bytes(content)

    analysis = run_medical_image_analyzer(
        MedicalImageInput(
            image_path=str(dest),
            image_type=image_type,
            clinical_context=clinical_context,
        )
    )
    if analysis.analysis_status == "failed":
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail={"error": "Corrupted or invalid medical image", "limitations": analysis.limitations})

    return {"image_path": str(dest), "analysis": analysis.model_dump()}


class DeviceIngestRequest(BaseModel):
    """Bedside monitor / EHR observation ingestion payload (FHIR R4 Bundle or HL7v2 ORU)."""

    patient_id: str = Field(..., min_length=1)
    age: Optional[int] = Field(default=None, ge=0, le=130)
    protocol: Literal["fhir_r4", "hl7v2_oru"]
    fhir_bundle: Optional[dict[str, Any]] = None
    hl7v2_message: Optional[str] = None
    patient_description: Optional[str] = None
    reported_symptoms: list[str] = Field(default_factory=list)


@router.post("/device-ingest")
async def ingest_device_vitals_and_run_triage(payload: DeviceIngestRequest) -> dict:
    """Parse HL7 FHIR R4 Observations or HL7v2 ORU^R01 monitor data and run EmergencyTriageAgent."""
    if payload.protocol == "fhir_r4":
        if not payload.fhir_bundle:
            raise HTTPException(status_code=400, detail="fhir_bundle is required for protocol='fhir_r4'.")
        ingestion = parse_fhir_observation_bundle_detailed(payload.fhir_bundle, age=payload.age)
    else:
        if not payload.hl7v2_message:
            raise HTTPException(status_code=400, detail="hl7v2_message is required for protocol='hl7v2_oru'.")
        ingestion = parse_hl7v2_oru_message_detailed(payload.hl7v2_message, age=payload.age)

    if ingestion.ack_status == "AR":
        raise HTTPException(status_code=400, detail={"ack": "AR", "errors": ingestion.errors})

    intake = PatientIntakeRequest(
        patient_id=payload.patient_id,
        age=payload.age,
        patient_description=payload.patient_description,
        reported_symptoms=payload.reported_symptoms,
        vital_signs=ingestion.vital_signs,
        source=f"device_{payload.protocol}",
    )
    triage_res = await triage_agent.start_triage(intake)
    triage_res["device_ingestion"] = {
        "ack_status": ingestion.ack_status,
        "warnings": ingestion.warnings,
        "errors": ingestion.errors,
        "patient_reference": ingestion.patient_reference,
        "encounter_reference": ingestion.encounter_reference,
        "device_reference": ingestion.device_reference,
        "live_transport_connected": ingestion.live_transport_connected,
    }
    return triage_res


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
