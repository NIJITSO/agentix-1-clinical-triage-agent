"""High-level EmergencyTriageAgent service wrapping the compiled LangGraph workflow."""

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.agents.agent_state import TriageState
from app.agents.workflow import build_triage_graph
from app.config import settings
from app.database.connection import AsyncSessionLocal
from app.database.repositories import EncounterRepository
from app.models.patient import PatientIntakeRequest
from app.models.triage import HumanValidationAction, SafetyStatus, ValidationStatus
from app.safety.audit import verify_clinical_role


class EmergencyTriageAgent:
    """Single-orchestrator clinical workflow agent with HITL checkpointing."""

    def __init__(self) -> None:
        self._checkpointer = MemorySaver()
        self._graph = build_triage_graph(checkpointer=self._checkpointer)

    def _build_initial_state(self, intake: PatientIntakeRequest, encounter_id: str) -> TriageState:
        vitals_dict = intake.vital_signs.model_dump()
        if vitals_dict.get("age") is None and intake.age is not None:
            vitals_dict["age"] = intake.age

        return TriageState(
            patient_id=intake.patient_id,
            encounter_id=encounter_id,
            encounter_started_at=datetime.now(timezone.utc),
            source=intake.source,
            submitted_by_role=intake.submitted_by_role,
            age=intake.age,
            sex=intake.sex,
            raw_patient_description=intake.patient_description,
            raw_clinical_notes=intake.clinical_notes,
            raw_medical_history=intake.medical_history,
            reported_symptoms=list(intake.reported_symptoms),
            raw_vital_signs=vitals_dict,
            image_references=[img.model_dump() for img in intake.image_references],
            patient_record=None,
            extracted_nlp=None,
            vital_signs_analysis=None,
            image_analysis=None,
            retrieved_protocols=None,
            risk_assessment=None,
            missing_information=[],
            warning_signs=[],
            conflicting_findings=[],
            safety_status=SafetyStatus.ROUTINE,
            escalation_triggered=False,
            escalation_records=[],
            execution_plan=[],
            next_action=None,
            iteration_count=0,
            max_iterations=settings.max_orchestrator_iterations,
            triage_report=None,
            validation_status=ValidationStatus.PENDING_HUMAN_REVIEW,
            human_decision=None,
            tool_trace=[],
            errors=[],
        )

    async def start_triage(self, intake: PatientIntakeRequest) -> dict[str, Any]:
        """Run the workflow from intake until the mandatory HITL validation pause."""
        encounter_id = intake.encounter_id or f"ENC-{uuid4().hex[:10].upper()}"
        initial_state = self._build_initial_state(intake, encounter_id)
        config = {"configurable": {"thread_id": encounter_id}}

        result_state = await self._graph.ainvoke(initial_state, config=config)
        await self._persist_snapshot(intake, encounter_id, result_state)
        return self._format_response(encounter_id, result_state)

    async def submit_human_validation(
        self,
        encounter_id: str,
        decision: HumanValidationAction,
    ) -> dict[str, Any]:
        """Resume the paused LangGraph workflow with clinician validation action."""
        if not verify_clinical_role(decision.reviewer_role):
            raise PermissionError(
                f"Role '{decision.reviewer_role}' is not authorized to validate clinical triage reports."
            )

        config = {"configurable": {"thread_id": encounter_id}}
        snapshot = await self._graph.aget_state(config)
        if not snapshot or not snapshot.values:
            raise KeyError(f"Encounter '{encounter_id}' not found in active agent checkpoints.")

        result_state = await self._graph.ainvoke(
            Command(resume=decision.model_dump(mode="json")),
            config=config,
        )
        await self._persist_snapshot(None, encounter_id, result_state)
        return self._format_response(encounter_id, result_state)

    async def get_encounter_state(self, encounter_id: str) -> dict[str, Any] | None:
        config = {"configurable": {"thread_id": encounter_id}}
        snapshot = await self._graph.aget_state(config)
        if snapshot and snapshot.values:
            return self._format_response(encounter_id, snapshot.values)
        return None

    async def _persist_snapshot(
        self,
        intake: PatientIntakeRequest | None,
        encounter_id: str,
        state: dict[str, Any],
    ) -> None:
        trace_serialized = [
            t.model_dump(mode="json") if hasattr(t, "model_dump") else t
            for t in (state.get("tool_trace") or [])
        ]
        async with AsyncSessionLocal() as session:
            repo = EncounterRepository(session)
            existing = await repo.get_encounter(encounter_id)
            intake_payload = (
                intake.model_dump(mode="json")
                if intake is not None
                else (
                    {"patient_id": state["patient_id"], "raw_vital_signs": state.get("raw_vital_signs")}
                    if existing is None
                    else __import__("json").loads(existing.intake_json)
                )
            )
            safety_val = state.get("safety_status", SafetyStatus.ROUTINE)
            val_status = state.get("validation_status", ValidationStatus.PENDING_HUMAN_REVIEW)
            await repo.upsert_encounter(
                encounter_id=encounter_id,
                patient_id=state["patient_id"],
                intake_data=intake_payload,
                report_data=state.get("triage_report"),
                tool_trace=trace_serialized,
                safety_status=safety_val.value if hasattr(safety_val, "value") else str(safety_val),
                validation_status=val_status.value if hasattr(val_status, "value") else str(val_status),
                human_decision=state.get("human_decision"),
            )

    @staticmethod
    def _format_response(encounter_id: str, state: dict[str, Any]) -> dict[str, Any]:
        safety = state.get("safety_status", SafetyStatus.ROUTINE)
        validation = state.get("validation_status", ValidationStatus.PENDING_HUMAN_REVIEW)
        trace = [
            t.model_dump(mode="json") if hasattr(t, "model_dump") else t
            for t in (state.get("tool_trace") or [])
        ]
        return {
            "encounter_id": encounter_id,
            "patient_id": state["patient_id"],
            "safety_status": safety.value if hasattr(safety, "value") else str(safety),
            "validation_status": validation.value if hasattr(validation, "value") else str(validation),
            "escalation_triggered": state.get("escalation_triggered", False),
            "escalation_records": state.get("escalation_records", []),
            "execution_plan": state.get("execution_plan", []),
            "tool_trace": trace,
            "triage_report": state.get("triage_report"),
            "errors": state.get("errors", []),
            "human_decision": state.get("human_decision"),
        }


triage_agent = EmergencyTriageAgent()
