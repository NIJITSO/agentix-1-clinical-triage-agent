"""TOOL_08: Clinical Escalation and Notification Tool."""

import logging
from typing import Literal
from uuid import uuid4

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import EscalationOutput
from app.safety.audit import audit_sink


logger = logging.getLogger("agentix.escalation")


class EscalationInput(BaseModel):
    patient_id: str
    encounter_id: str
    alert_type: str
    severity: Literal["CRITICAL", "HIGH", "MODERATE"] = "CRITICAL"
    evidence: list[str] = Field(default_factory=list)
    recipient_role: str = "authorized_clinical_staff"


# In-process alert feed exposed to dashboard / WebSocket subscribers
ACTIVE_ALERTS: list[dict] = []


def run_clinical_escalation(input_data: EscalationInput) -> EscalationOutput:
    """Dispatch an urgent safety alert to authorized clinical staff and log audit trail."""
    alert_id = f"ALT-{uuid4().hex[:10].upper()}"
    audit_event = audit_sink.record(
        encounter_id=input_data.encounter_id,
        patient_id=input_data.patient_id,
        actor_id="DeterministicSafetyGuardrail",
        actor_role="safety_layer",
        event_type="CLINICAL_ESCALATION_DISPATCHED",
        details={
            "alert_id": alert_id,
            "alert_type": input_data.alert_type,
            "severity": input_data.severity,
            "evidence": input_data.evidence,
            "recipient_role": input_data.recipient_role,
        },
    )

    output = EscalationOutput(
        alert_id=alert_id,
        alert_type=input_data.alert_type,
        severity=input_data.severity,
        evidence=input_data.evidence,
        recipient_role=input_data.recipient_role,
        notification_status="dispatched",
        audit_reference=audit_event.audit_id,
    )

    ACTIVE_ALERTS.insert(
        0,
        {
            "patient_id": input_data.patient_id,
            "encounter_id": input_data.encounter_id,
            **output.model_dump(mode="json"),
        },
    )
    if len(ACTIVE_ALERTS) > 100:
        ACTIVE_ALERTS.pop()

    logger.warning(
        "CRITICAL TRIAGE ESCALATION %s | patient=%s | encounter=%s | type=%s | evidence=%s",
        alert_id,
        input_data.patient_id,
        input_data.encounter_id,
        input_data.alert_type,
        input_data.evidence,
    )
    return output


@tool("clinical_escalation_notification", args_schema=EscalationInput)
def escalation_tool(
    patient_id: str,
    encounter_id: str,
    alert_type: str,
    severity: Literal["CRITICAL", "HIGH", "MODERATE"] = "CRITICAL",
    evidence: list[str] | None = None,
    recipient_role: str = "authorized_clinical_staff",
) -> dict:
    """Notify authorized clinical staff immediately when deterministic safety escalation rules trigger."""
    result = run_clinical_escalation(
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
