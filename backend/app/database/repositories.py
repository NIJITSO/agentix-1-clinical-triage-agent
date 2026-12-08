"""Repository layer for encounters, reports, and audit records."""

import json
from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.connection import AuditLogORM, EncounterRecordORM


class EncounterRepository:
    """Data access operations for triage encounters and audit logs."""

    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def upsert_encounter(
        self,
        *,
        encounter_id: str,
        patient_id: str,
        intake_data: dict[str, Any],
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
                intake_json=json.dumps(intake_data, default=str),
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
        result = await self.session.execute(
            select(EncounterRecordORM).order_by(desc(EncounterRecordORM.updated_at)).limit(limit)
        )
        return list(result.scalars().all())

    async def get_patient_history(self, patient_id: str) -> list[EncounterRecordORM]:
        result = await self.session.execute(
            select(EncounterRecordORM)
            .where(EncounterRecordORM.patient_id == patient_id)
            .order_by(desc(EncounterRecordORM.created_at))
        )
        return list(result.scalars().all())

    async def write_audit_log(
        self,
        *,
        audit_id: str,
        encounter_id: str,
        patient_id: str,
        actor_id: str,
        actor_role: str,
        event_type: str,
        details: dict[str, Any],
    ) -> None:
        entry = AuditLogORM(
            audit_id=audit_id,
            encounter_id=encounter_id,
            patient_id=patient_id,
            actor_id=actor_id,
            actor_role=actor_role,
            event_type=event_type,
            details_json=json.dumps(details, default=str),
            timestamp=datetime.now(timezone.utc),
        )
        self.session.add(entry)
        await self.session.commit()
