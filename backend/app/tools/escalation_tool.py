"""TOOL_08: Clinical Escalation and Notification Tool."""

import logging
from typing import Literal
from uuid import UUID, uuid4

from langchain_core.tools import tool
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError

from app.database.connection import AsyncSessionLocal
from app.database.repositories import ESCALATION_EVENT_TYPE, EncounterRepository
from app.models.triage import EscalationOutput
from app.safety.audit import AuditEvent


logger = logging.getLogger("agentix.escalation")


class EscalationInput(BaseModel):
    patient_id: str
    encounter_id: str
    alert_type: str
    severity: Literal["CRITICAL", "HIGH", "MODERATE"] = "CRITICAL"
    evidence: list[str] = Field(default_factory=list)
    recipient_role: str = "authorized_clinical_staff"
    dispatch_id: UUID = Field(default_factory=uuid4)


async def run_clinical_escalation(input_data: EscalationInput) -> EscalationOutput:
    """Dispatch an urgent safety alert to authorized clinical staff and log audit trail."""
    dispatch_id = input_data.dispatch_id.hex.upper()
    alert_id = f"ALT-{dispatch_id[:10]}"
    audit_event = AuditEvent(
        audit_id=f"AUD-{dispatch_id}",
        encounter_id=input_data.encounter_id,
        patient_id=input_data.patient_id,
        actor_id="DeterministicSafetyGuardrail",
        actor_role="safety_layer",
        event_type=ESCALATION_EVENT_TYPE,
        details={
            "alert_id": alert_id,
            "alert_type": input_data.alert_type,
            "severity": input_data.severity,
            "evidence": input_data.evidence,
            "recipient_role": input_data.recipient_role,
            "notification_status": "dispatched",
        },
    )

    async with AsyncSessionLocal() as session:
        repo = EncounterRepository(session)
        try:
            await repo.write_audit_log(audit_event)
        except IntegrityError:
            await session.rollback()
            existing = await repo.get_audit_event(audit_event.audit_id)
            if existing is None or (
                existing.encounter_id, existing.patient_id, existing.event_type, existing.details
            ) != (
                audit_event.encounter_id, audit_event.patient_id, audit_event.event_type, audit_event.details
            ):
                raise
            audit_event = existing
        else:
            logger.warning(
                "CRITICAL TRIAGE ESCALATION %s | patient=%s | encounter=%s | type=%s | evidence=%s",
                alert_id,
                input_data.patient_id,
                input_data.encounter_id,
                input_data.alert_type,
                input_data.evidence,
            )
    return EscalationOutput(
        **audit_event.details, timestamp=audit_event.timestamp, audit_reference=audit_event.audit_id
    )


@tool("clinical_escalation_notification", args_schema=EscalationInput)
async def escalation_tool(
    patient_id: str,
    encounter_id: str,
    alert_type: str,
    severity: Literal["CRITICAL", "HIGH", "MODERATE"] = "CRITICAL",
    evidence: list[str] | None = None,
    recipient_role: str = "authorized_clinical_staff",
) -> dict:
    """Notify authorized clinical staff immediately when deterministic safety escalation rules trigger."""
    result = await run_clinical_escalation(
        EscalationInput(
            patient_id=patient_id,
            encounter_id=encounter_id,
            alert_type=alert_type,
            severity=severity,
            evidence=evidence or [],
            recipient_role=recipient_role,
        )
    )
    return result.model_dump()
