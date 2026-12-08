"""TOOL_06: Patient Record Manager (database retrieval and persistence)."""

import json
from typing import Any, Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.database.connection import AsyncSessionLocal
from app.database.repositories import EncounterRepository
from app.safety.audit import audit_sink


class PatientRecordInput(BaseModel):
    patient_id: str
    encounter_id: Optional[str] = None
    operation: Literal["read", "write"] = "read"
    actor_id: str = "EmergencyTriageAgent"
    actor_role: str = "system_agent"
    payload: dict[str, Any] = Field(default_factory=dict)


async def run_patient_record_manager(input_data: PatientRecordInput) -> dict[str, Any]:
    """Read authorized patient history or persist validated triage documentation."""
    async with AsyncSessionLocal() as session:
        repo = EncounterRepository(session)
        if input_data.operation == "read":
            history = await repo.get_patient_history(input_data.patient_id)
            current = (
                await repo.get_encounter(input_data.encounter_id)
                if input_data.encounter_id
                else None
            )
            audit_event = audit_sink.record(
                encounter_id=input_data.encounter_id or "LOOKUP",
                patient_id=input_data.patient_id,
                actor_id=input_data.actor_id,
                actor_role=input_data.actor_role,
                event_type="PATIENT_RECORD_READ",
                details={"prior_encounters_count": len(history)},
            )
            await repo.write_audit_log(
                audit_id=audit_event.audit_id,
                encounter_id=audit_event.encounter_id,
                patient_id=audit_event.patient_id,
                actor_id=audit_event.actor_id,
                actor_role=audit_event.actor_role,
                event_type=audit_event.event_type,
                details=audit_event.details,
            )
            return {
                "patient_record": {
                    "patient_id": input_data.patient_id,
                    "prior_encounters": [
                        {
                            "encounter_id": rec.encounter_id,
                            "safety_status": rec.safety_status,
                            "validation_status": rec.validation_status,
                            "updated_at": rec.updated_at.isoformat(),
                        }
                        for rec in history
                    ],
                },
                "encounter_information": (
                    {
                        "encounter_id": current.encounter_id,
                        "validation_status": current.validation_status,
                        "intake": json.loads(current.intake_json),
                    }
                    if current
                    else {}
                ),
                "operation_status": "completed",
                "audit_id": audit_event.audit_id,
            }

        # operation == "write"
        if not input_data.encounter_id:
            return {"patient_record": {}, "encounter_information": {}, "operation_status": "failed_missing_encounter_id"}

        payload = input_data.payload
        record = await repo.upsert_encounter(
            encounter_id=input_data.encounter_id,
            patient_id=input_data.patient_id,
            intake_data=payload.get("intake_data", {}),
            report_data=payload.get("report_data"),
            tool_trace=payload.get("tool_trace"),
            safety_status=payload.get("safety_status", "routine"),
            validation_status=payload.get("validation_status", "pending_human_review"),
            human_decision=payload.get("human_decision"),
        )
        audit_event = audit_sink.record(
            encounter_id=input_data.encounter_id,
            patient_id=input_data.patient_id,
            actor_id=input_data.actor_id,
            actor_role=input_data.actor_role,
            event_type="PATIENT_RECORD_WRITE",
            details={"validation_status": record.validation_status, "safety_status": record.safety_status},
        )
        await repo.write_audit_log(
            audit_id=audit_event.audit_id,
            encounter_id=audit_event.encounter_id,
            patient_id=audit_event.patient_id,
            actor_id=audit_event.actor_id,
            actor_role=audit_event.actor_role,
            event_type=audit_event.event_type,
            details=audit_event.details,
        )
        return {
            "patient_record": {"patient_id": record.patient_id},
            "encounter_information": {
                "encounter_id": record.encounter_id,
                "validation_status": record.validation_status,
                "safety_status": record.safety_status,
            },
            "operation_status": "completed",
            "audit_id": audit_event.audit_id,
        }


@tool("patient_record_manager", args_schema=PatientRecordInput)
async def patient_record_manager_tool(
    patient_id: str,
    encounter_id: Optional[str] = None,
    operation: Literal["read", "write"] = "read",
    actor_id: str = "EmergencyTriageAgent",
    actor_role: str = "system_agent",
    payload: Optional[dict[str, Any]] = None,
) -> dict:
    """Retrieve authorized patient encounter records or persist validated triage documentation."""
    return await run_patient_record_manager(
        PatientRecordInput(
            patient_id=patient_id,
            encounter_id=encounter_id,
            operation=operation,
            actor_id=actor_id,
            actor_role=actor_role,
            payload=payload or {},
        )
    )
