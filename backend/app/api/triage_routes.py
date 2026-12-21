"""Triage workflow orchestration, follow-up answers, HITL validation and alerts."""

import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.triage_agent import PendingFollowUpError, triage_agent
from app.config import settings
from app.database.connection import AlertHandoffORM, AsyncSessionLocal, get_db_session
from app.database.repositories import AlertHandoffConflict, EncounterRepository, TriageCompletionConflict
from app.models.patient import PatientIntakeRequest
from app.models.triage import FINAL_VALIDATION_STATUSES, FollowUpAnswer, HumanValidationAction, TriageCompletion
from app.safety.audit import AuditEvent, verify_clinical_role
from app.safety.auth import ClinicianIdentity, require_clinician

router = APIRouter(prefix="/api/triage", tags=["Triage"])

ALLOWED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}


async def _require_open_triage(encounter_id: str, session: AsyncSession = Depends(get_db_session)) -> None:
    if await EncounterRepository(session).get_triage_completion(encounter_id) is not None:
        raise HTTPException(status_code=409, detail="Triage is already complete for this encounter.")


def _ndjson_stream(events) -> StreamingResponse:
    """Stream workflow progress as newline-delimited JSON. One line is one event."""

    async def body():
        try:
            async for event in events:
                yield json.dumps(event, default=str) + "\n"
        except Exception as exc:  # the response headers are already sent
            yield json.dumps({"type": "error", "message": str(exc)}, default=str) + "\n"

    return StreamingResponse(
        body(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/run")
async def run_triage_workflow(
    intake: PatientIntakeRequest,
    mode: Optional[Literal["agent", "baseline"]] = None,
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    """Run the agent until a follow-up question or the human-validation checkpoint."""
    if settings.require_llm_planner and mode == "baseline":
        raise HTTPException(status_code=409, detail="This deployment requires an LLM planner.")
    if intake.encounter_id:
        await _require_open_triage(intake.encounter_id, session)
    return await triage_agent.start_triage(intake, mode=mode)


@router.post("/run/stream")
async def run_triage_workflow_stream(
    intake: PatientIntakeRequest,
    mode: Optional[Literal["agent", "baseline"]] = None,
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
    session: AsyncSession = Depends(get_db_session),
) -> StreamingResponse:
    """Same run, but stream one progress line per workflow step while it works."""
    if settings.require_llm_planner and mode == "baseline":
        raise HTTPException(status_code=409, detail="This deployment requires an LLM planner.")
    if intake.encounter_id:
        await _require_open_triage(intake.encounter_id, session)
    return _ndjson_stream(triage_agent.start_triage_stream(intake, mode=mode))


@router.post("/upload-image")
async def upload_medical_image(
    file: UploadFile = File(...),
    image_type: Literal["X-ray", "CT", "MRI", "Other"] = Form("X-ray"),
    clinical_context: Optional[str] = Form(None),
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
) -> dict:
    """Store one image in the local upload folder and return the reference for intake."""
    name = Path(file.filename or "image").name
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_IMAGE_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported image type '{suffix or 'none'}'. Allowed: {sorted(ALLOWED_IMAGE_SUFFIXES)}",
        )

    data = await file.read(settings.max_upload_bytes + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Image is larger than the {settings.max_upload_bytes // (1024 * 1024)} MB limit.",
        )

    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid4().hex[:12]}{suffix}"
    stored_path = settings.upload_dir / stored_name
    await asyncio.to_thread(stored_path.write_bytes, data)

    return {
        "image_path": stored_name,
        "image_type": image_type,
        "clinical_context": clinical_context,
        "size_bytes": len(data),
    }


@router.get("/imaging/status")
async def imaging_status() -> dict:
    """Report whether the optional imaging model can run on this server."""
    from app.services.medical_imaging_service import MedicalImagingModelRunner

    return {
        "tool_enabled": settings.enable_optional_imaging_tool,
        "model_enabled": settings.enable_imaging_models,
        "checkpoint": settings.imaging_checkpoint,
        "dependencies_installed": MedicalImagingModelRunner._cxr_deps_installed(),
    }


@router.post("/encounters/{encounter_id}/answer")
async def answer_follow_up_question(
    encounter_id: str,
    answer: FollowUpAnswer,
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
    open_triage: None = Depends(_require_open_triage),
) -> dict:
    """Answer the agent's open follow-up question; the workflow then reassesses."""
    try:
        return await triage_agent.answer_follow_up(encounter_id, answer)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/encounters/{encounter_id}/answer/stream")
async def answer_follow_up_question_stream(
    encounter_id: str,
    answer: FollowUpAnswer,
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
    open_triage: None = Depends(_require_open_triage),
) -> StreamingResponse:
    """Answer the open follow-up question and stream the reassessment steps."""
    state = await triage_agent.get_encounter_state(encounter_id)
    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"Encounter '{encounter_id}' not found in active agent checkpoints.",
        )
    if not state.get("pending_question"):
        raise HTTPException(
            status_code=404,
            detail=f"Encounter '{encounter_id}' has no open follow-up question.",
        )
    return _ndjson_stream(triage_agent.answer_follow_up_stream(encounter_id, answer))


def _verified_decision(
    decision: HumanValidationAction,
    identity: Optional[ClinicianIdentity],
) -> HumanValidationAction:
    """Replace body reviewer fields with the identity from the verified token."""
    if identity is None:
        return decision
    return decision.model_copy(
        update={"reviewer_id": identity.actor_id, "reviewer_role": identity.role}
    )


@router.post("/encounters/{encounter_id}/validate")
async def validate_triage_encounter(
    encounter_id: str,
    decision: HumanValidationAction,
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
    open_triage: None = Depends(_require_open_triage),
) -> dict:
    """Submit a clinician HITL decision (Approve, Modify, Reject, or Request_additional_information)."""
    decision = _verified_decision(decision, identity)
    try:
        return await triage_agent.submit_human_validation(encounter_id, decision)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except PendingFollowUpError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/encounters/{encounter_id}/validate/stream")
async def validate_triage_encounter_stream(
    encounter_id: str,
    decision: HumanValidationAction,
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
    open_triage: None = Depends(_require_open_triage),
) -> StreamingResponse:
    """Record the clinician decision and stream the final workflow steps."""
    decision = _verified_decision(decision, identity)
    if not verify_clinical_role(decision.reviewer_role):
        raise HTTPException(
            status_code=403,
            detail=(
                f"Role '{decision.reviewer_role}' is not authorized to validate "
                "clinical triage reports."
            ),
        )
    state = await triage_agent.get_encounter_state(encounter_id)
    if state is None:
        raise HTTPException(
            status_code=404,
            detail=f"Encounter '{encounter_id}' not found in active agent checkpoints.",
        )
    try:
        triage_agent.check_review_decision(encounter_id, state, decision)
    except PendingFollowUpError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _ndjson_stream(
        triage_agent.submit_human_validation_stream(encounter_id, decision)
    )


@router.post("/encounters/{encounter_id}/retry-planner/stream")
async def retry_triage_planner(
    encounter_id: str,
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
    open_triage: None = Depends(_require_open_triage),
) -> StreamingResponse:
    state = await triage_agent.get_encounter_state(encounter_id)
    if state is None:
        raise HTTPException(status_code=404, detail="Encounter has no active checkpoint.")
    if state["status"] != "planner_paused":
        raise HTTPException(status_code=409, detail="The encounter is not waiting for an LLM decision.")
    return _ndjson_stream(triage_agent.retry_planner_stream(encounter_id))


@router.post("/encounters/{encounter_id}/complete")
async def complete_triage_encounter(
    encounter_id: str,
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
    session: AsyncSession = Depends(get_db_session),
) -> TriageCompletion:
    """Record completion and remove a reviewed encounter from the active queue."""
    if identity is None:
        raise HTTPException(status_code=401, detail="A clinician token is required to complete triage.")
    try:
        completion = await EncounterRepository(session).complete_triage(encounter_id, identity.actor_id, identity.role)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Encounter not found.") from exc
    except TriageCompletionConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return TriageCompletion.model_validate(completion)


@router.get("/encounters")
async def list_triage_encounters(
    session: AsyncSession = Depends(get_db_session),
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
) -> dict:
    """List active encounters by safety status and then by arrival for the dashboard."""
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
                "updated_at": _utc_timestamp(rec.updated_at),
            }
            for rec in records
        ]
    }


@router.get("/encounters/{encounter_id}")
async def get_triage_encounter(
    encounter_id: str,
    session: AsyncSession = Depends(get_db_session),
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
) -> dict:
    """Retrieve live or persisted state for a specific encounter."""
    repo = EncounterRepository(session)
    completion = await repo.get_triage_completion(encounter_id)
    completion_data = TriageCompletion.model_validate(completion).model_dump(mode="json") if completion else None
    live = await triage_agent.get_encounter_state(encounter_id)
    if live is not None:
        snapshot = await _alert_snapshot(identity, encounter_id)
        live["escalation_records"] = snapshot["alerts"]
        live["triage_completion"] = completion_data
        return live

    rec = await repo.get_encounter(encounter_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Encounter '{encounter_id}' not found.")

    snapshot = await _alert_snapshot(identity, encounter_id)
    return {
        "encounter_id": rec.encounter_id,
        "patient_id": rec.patient_id,
        "agent_mode": "agent",
        "status": "validated" if rec.validation_status in FINAL_VALIDATION_STATUSES else "awaiting_human_validation",
        "safety_status": rec.safety_status,
        "validation_status": rec.validation_status,
        "escalation_triggered": rec.safety_status == "urgent_human_assessment_required",
        "escalation_records": snapshot["alerts"],
        "execution_plan": [],
        "tool_trace": json.loads(rec.tool_trace_json) if rec.tool_trace_json else [],
        "triage_report": json.loads(rec.report_json) if rec.report_json else None,
        "observations": None,
        "decision_trace": [],
        "pending_question": None,
        "answered_questions": [],
        "verification": None,
        "errors": [],
        "human_decision": json.loads(rec.human_decision_json) if rec.human_decision_json else None,
        "triage_completion": completion_data,
    }


@router.get("/alerts")
async def get_active_alerts(
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
) -> dict:
    """Return recent clinical escalation notifications dispatched by TOOL_08."""
    return await _alert_snapshot(identity)


def _utc_timestamp(value: datetime) -> str:
    utc = value.astimezone(timezone.utc) if value.tzinfo else value.replace(tzinfo=timezone.utc)
    return utc.isoformat()


def _alert_item(event: AuditEvent, handoff: AlertHandoffORM | None, actor_id: str | None) -> dict:
    alert = {
        "patient_id": event.patient_id,
        "encounter_id": event.encounter_id,
        **event.details,
        "timestamp": event.model_dump(mode="json")["timestamp"],
        "audit_reference": event.audit_id,
    }
    if handoff is not None:
        alert["handoff"] = {
            "owner_id": handoff.owner_id,
            "owner_role": handoff.owner_role,
            "claimed_at": _utc_timestamp(handoff.claimed_at),
            "acknowledged_at": _utc_timestamp(handoff.acknowledged_at) if handoff.acknowledged_at else None,
            "owned_by_you": handoff.owner_id == actor_id,
        }
    return alert


async def _alert_snapshot(identity: ClinicianIdentity | None, encounter_id: str | None = None) -> dict:
    async with AsyncSessionLocal() as session:
        repo = EncounterRepository(session)
        events = await repo.list_escalation_events(encounter_id)
        handoffs = await repo.list_alert_handoffs([event.audit_id for event in events])
    return {
        "alerts": [
            _alert_item(event, handoffs.get(event.audit_id), identity.actor_id if identity else None)
            for event in events
        ]
    }


@router.post("/alerts/{audit_reference}/{action}")
async def update_alert_handoff(
    audit_reference: str,
    action: Literal["claim", "acknowledge"],
    identity: Optional[ClinicianIdentity] = Depends(require_clinician),
    session: AsyncSession = Depends(get_db_session),
) -> dict:
    """Claim an unassigned alert or acknowledge an alert you own."""
    if identity is None:
        raise HTTPException(status_code=401, detail="A clinician token is required for alert handoff.")
    try:
        event, handoff = await EncounterRepository(session).update_alert_handoff(
            reference=audit_reference, action=action, actor_id=identity.actor_id, actor_role=identity.role
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Escalation alert not found.") from exc
    except AlertHandoffConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _alert_item(event, handoff, identity.actor_id)


@router.websocket("/ws/alerts")
async def alerts_websocket(websocket: WebSocket) -> None:
    """Stream the escalation alert snapshot. Needs `?token=<clinician token>`."""
    identity = None
    token = websocket.query_params.get("token")
    if settings.require_auth_headers or token:
        try:
            identity = require_clinician(f"Bearer {token}" if token else None)
        except HTTPException:
            await websocket.close(code=1008)
            return
    await websocket.accept()
    try:
        await websocket.send_json(await _alert_snapshot(identity))
        while True:
            await websocket.receive_text()
            await websocket.send_json(await _alert_snapshot(identity))
    except WebSocketDisconnect:
        return
