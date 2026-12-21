"""Repository layer for encounters, reports, and audit records."""

import json
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from sqlalchemy import case, desc, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from app.database.connection import AlertHandoffORM, AuditLogORM, EncounterRecordORM, TriageCompletionORM
from app.models.triage import FINAL_VALIDATION_STATUSES, SafetyStatus
from app.safety.audit import AuditEvent


ESCALATION_EVENT_TYPE = "CLINICAL_ESCALATION_DISPATCHED"


class AlertHandoffConflict(RuntimeError):
    """The requested action is unavailable for this clinician."""


class TriageCompletionConflict(RuntimeError):
    """The encounter requires clinical review before it can leave the queue."""


class EncounterRepository:
    """Data access operations for triage encounters and audit logs."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_encounter(
        self,
        *,
        encounter_id: str,
        patient_id: str,
        intake_data: dict[str, Any] | None = None,
        report_data: Optional[dict[str, Any]] = None,
        tool_trace: Optional[list[dict[str, Any]]] = None,
        safety_status: str = "routine",
        validation_status: str = "pending_human_review",
        human_decision: Optional[dict[str, Any]] = None,
    ) -> EncounterRecordORM:
        existing = await self.get_encounter(encounter_id)
        now = datetime.now(timezone.utc)
        if existing is None:
            record = EncounterRecordORM(
                encounter_id=encounter_id,
                patient_id=patient_id,
                intake_json=json.dumps(intake_data or {}, default=str),
                report_json=json.dumps(report_data, default=str) if report_data else None,
                tool_trace_json=json.dumps(tool_trace or [], default=str),
                safety_status=safety_status,
                validation_status=validation_status,
                human_decision_json=json.dumps(human_decision, default=str) if human_decision else None,
                created_at=now,
                updated_at=now,
            )
            self.session.add(record)
        else:
            if intake_data is not None:
                existing.intake_json = json.dumps(intake_data, default=str)
            if report_data is not None:
                existing.report_json = json.dumps(report_data, default=str)
            if tool_trace is not None:
                existing.tool_trace_json = json.dumps(tool_trace, default=str)
            existing.safety_status = safety_status
            existing.validation_status = validation_status
            if human_decision is not None:
                existing.human_decision_json = json.dumps(human_decision, default=str)
            existing.updated_at = now
            record = existing

        await self.session.commit()
        await self.session.refresh(record)
        return record

    async def get_encounter(self, encounter_id: str) -> Optional[EncounterRecordORM]:
        result = await self.session.execute(
            select(EncounterRecordORM).where(EncounterRecordORM.encounter_id == encounter_id)
        )
        return result.scalar_one_or_none()

    async def list_encounters(self, limit: int = 50) -> list[EncounterRecordORM]:
        urgency = case(
            {
                SafetyStatus.URGENT_HUMAN_ASSESSMENT_REQUIRED.value: 0,
                SafetyStatus.ELEVATED_ATTENTION.value: 1,
            },
            value=EncounterRecordORM.safety_status,
            else_=2,
        )
        result = await self.session.execute(
            select(EncounterRecordORM)
            .where(~EncounterRecordORM.triage_completion.has())
            .order_by(urgency, EncounterRecordORM.created_at, EncounterRecordORM.encounter_id)
            .limit(limit)
        )
        return list(result.scalars().all())

    async def get_patient_history(self, patient_id: str) -> list[EncounterRecordORM]:
        result = await self.session.execute(
            select(EncounterRecordORM)
            .options(joinedload(EncounterRecordORM.triage_completion))
            .where(EncounterRecordORM.patient_id == patient_id)
            .order_by(desc(EncounterRecordORM.created_at))
        )
        return list(result.scalars().all())

    async def get_triage_completion(self, encounter_id: str) -> TriageCompletionORM | None:
        return await self.session.get(TriageCompletionORM, encounter_id)

    async def complete_triage(self, encounter_id: str, actor_id: str, actor_role: str) -> TriageCompletionORM:
        completion = await self.get_triage_completion(encounter_id)
        if completion is not None:
            return completion

        encounter = await self.get_encounter(encounter_id)
        if encounter is None:
            raise KeyError(encounter_id)
        if encounter.validation_status not in FINAL_VALIDATION_STATUSES or not encounter.report_json:
            raise TriageCompletionConflict("Record a clinician review decision before completing triage.")

        completed_at = datetime.now(timezone.utc)
        completion = TriageCompletionORM(encounter_id=encounter_id, completed_by=actor_id, completed_at=completed_at)
        self.session.add(completion)
        try:
            await self.session.flush()
        except IntegrityError:
            # The primary key arbitrates concurrent completion requests.
            await self.session.rollback()
            existing = await self.get_triage_completion(encounter_id)
            if existing is None:
                raise
            return existing

        await self.write_audit_log(AuditEvent(
            encounter_id=encounter_id,
            patient_id=encounter.patient_id,
            actor_id=actor_id,
            actor_role=actor_role,
            event_type="TRIAGE_COMPLETED",
            timestamp=completed_at,
            details={"validation_status": encounter.validation_status},
        ))
        return completion

    async def write_audit_log(self, event: AuditEvent) -> None:
        entry = AuditLogORM(
            audit_id=event.audit_id,
            encounter_id=event.encounter_id,
            patient_id=event.patient_id,
            actor_id=event.actor_id,
            actor_role=event.actor_role,
            event_type=event.event_type,
            details_json=json.dumps(event.details, default=str),
            timestamp=event.timestamp,
        )
        self.session.add(entry)
        await self.session.commit()

    @staticmethod
    def _audit_event(entry: AuditLogORM) -> AuditEvent:
        return AuditEvent(
            audit_id=entry.audit_id,
            encounter_id=entry.encounter_id,
            patient_id=entry.patient_id,
            actor_id=entry.actor_id,
            actor_role=entry.actor_role,
            event_type=entry.event_type,
            details=json.loads(entry.details_json),
            timestamp=entry.timestamp.astimezone(timezone.utc) if entry.timestamp.tzinfo
            else entry.timestamp.replace(tzinfo=timezone.utc),
        )

    async def get_audit_event(self, audit_id: str) -> AuditEvent | None:
        entry = await self.session.get(AuditLogORM, audit_id)
        return self._audit_event(entry) if entry else None

    async def list_audit_events(self, encounter_id: str) -> list[AuditEvent]:
        result = await self.session.scalars(
            select(AuditLogORM).where(AuditLogORM.encounter_id == encounter_id)
        )
        return [self._audit_event(entry) for entry in result]

    async def list_escalation_events(self, encounter_id: str | None = None) -> list[AuditEvent]:
        query = (
            select(AuditLogORM)
            .where(AuditLogORM.event_type == ESCALATION_EVENT_TYPE)
            .order_by(desc(AuditLogORM.timestamp), desc(AuditLogORM.audit_id))
        )
        if encounter_id is not None:
            query = query.where(AuditLogORM.encounter_id == encounter_id)
        else:
            query = query.limit(100)
        result = await self.session.scalars(query)
        return [self._audit_event(entry) for entry in result]

    async def list_alert_handoffs(self, references: list[str]) -> dict[str, AlertHandoffORM]:
        rows = await self.session.scalars(
            select(AlertHandoffORM).where(AlertHandoffORM.audit_reference.in_(references))
        )
        return {row.audit_reference: row for row in rows}

    async def update_alert_handoff(
        self, *, reference: str, action: Literal["claim", "acknowledge"], actor_id: str, actor_role: str
    ) -> tuple[AuditEvent, AlertHandoffORM]:
        alert = await self.get_audit_event(reference)
        if alert is None or alert.event_type != ESCALATION_EVENT_TYPE:
            raise KeyError(reference)

        now = datetime.now(timezone.utc)
        if action == "claim":
            handoff = AlertHandoffORM(
                audit_reference=reference, owner_id=actor_id, owner_role=actor_role, claimed_at=now
            )
            self.session.add(handoff)
            try:
                await self.session.flush()
            except IntegrityError:
                # The primary key arbitrates concurrent claims across API workers.
                await self.session.rollback()
                handoff = await self.session.get(AlertHandoffORM, reference)
                if handoff is None:
                    raise
                if handoff.owner_id != actor_id:
                    raise AlertHandoffConflict("This alert is already claimed by another clinician.")
                return alert, handoff
        else:
            changed = await self.session.execute(
                update(AlertHandoffORM)
                .where(
                    AlertHandoffORM.audit_reference == reference,
                    AlertHandoffORM.owner_id == actor_id,
                    AlertHandoffORM.acknowledged_at.is_(None),
                )
                .values(acknowledged_at=now)
            )
            handoff = await self.session.get(AlertHandoffORM, reference)
            if handoff is None or handoff.owner_id != actor_id:
                raise AlertHandoffConflict("Only the clinician who claimed this alert can acknowledge it.")
            if not changed.rowcount:
                return alert, handoff

        await self.write_audit_log(AuditEvent(
            encounter_id=alert.encounter_id,
            patient_id=alert.patient_id,
            actor_id=actor_id,
            actor_role=actor_role,
            event_type="CLINICAL_ALERT_CLAIMED" if action == "claim" else "CLINICAL_ALERT_ACKNOWLEDGED",
            details={"alert_id": alert.details["alert_id"], "audit_reference": reference},
            timestamp=now,
        ))
        return alert, handoff
