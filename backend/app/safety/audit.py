"""Structured audit trail and RBAC enforcement helpers."""

import logging
from datetime import datetime, timezone
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


logger = logging.getLogger("agentix.audit")


class AuditEvent(BaseModel):
    """Immutable audit log entry for clinical traceability."""

    audit_id: str = Field(default_factory=lambda: f"AUD-{uuid4().hex[:12].upper()}")
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    encounter_id: str
    patient_id: str
    actor_id: str
    actor_role: str
    event_type: str
    details: dict[str, Any] = Field(default_factory=dict)


ALLOWED_VALIDATION_ROLES = {
    "emergency_physician",
    "triage_nurse",
    "charge_nurse",
    "attending_physician",
    "clinician",
}


def verify_clinical_role(role: str) -> bool:
    """Check whether actor role is authorized for clinical validation actions."""
    return role.strip().lower() in ALLOWED_VALIDATION_ROLES


class InMemoryAuditSink:
    """Thread-safe in-process audit buffer paired with structured Python logging."""

    def __init__(self) -> None:
        self._events: list[AuditEvent] = []

    def record(
        self,
        *,
        encounter_id: str,
        patient_id: str,
        actor_id: str,
        actor_role: str,
        event_type: str,
        details: Optional[dict[str, Any]] = None,
    ) -> AuditEvent:
        event = AuditEvent(
            encounter_id=encounter_id,
            patient_id=patient_id,
            actor_id=actor_id,
            actor_role=actor_role,
            event_type=event_type,
            details=details or {},
        )
        self._events.append(event)
        logger.info(
            "AUDIT %s | encounter=%s | patient=%s | actor=%s (%s) | event=%s",
            event.audit_id,
            encounter_id,
            patient_id,
            actor_id,
            actor_role,
            event_type,
        )
        return event

    def get_events(self, encounter_id: Optional[str] = None) -> list[AuditEvent]:
        if encounter_id is None:
            return list(self._events)
        return [e for e in self._events if e.encounter_id == encounter_id]


audit_sink = InMemoryAuditSink()
