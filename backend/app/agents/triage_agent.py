"""High-level EmergencyTriageAgent service wrapping the compiled LangGraph workflow."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Literal, Optional
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from app.agents.agent_state import TriageState
from app.agents.progress import bind_progress_sink, unbind_progress_sink
from app.agents.workflow import build_triage_graph
from app.config import settings
from app.database.connection import AsyncSessionLocal
from app.database.repositories import EncounterRepository
from app.models.patient import PatientIntakeRequest
from app.models.triage import FollowUpAnswer, HumanValidationAction, SafetyStatus, ValidationStatus
from app.safety.audit import verify_clinical_role


class PendingFollowUpError(RuntimeError):
    """Raised when a clinician decision arrives while a follow-up question is open."""


class EmergencyTriageAgent:
    """Single-orchestrator clinical workflow agent with HITL checkpointing."""

    def __init__(self, mode: Optional[Literal["agent", "baseline"]] = None) -> None:
        self._checkpointer = MemorySaver()
        self._graph = build_triage_graph(checkpointer=self._checkpointer)
        self._mode: Literal["agent", "baseline"] = mode or settings.agent_mode

    @property
    def mode(self) -> str:
        return self._mode

    @contextmanager
    def use_checkpoint_store(self, store: BaseCheckpointSaver):
        previous = self._graph
        self._graph = build_triage_graph(checkpointer=store)
        try:
            yield
        finally:
            self._graph = previous

    def _build_initial_state(
        self,
        intake: PatientIntakeRequest,
        encounter_id: str,
        mode: Literal["agent", "baseline"],
    ) -> TriageState:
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
            original_intake=intake.model_dump(mode="json"),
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
            escalated_rule_ids=[],
            escalation_records=[],
            vitals_fingerprint=None,
            agent_mode=mode,
            observations=None,
            decision_trace=[],
            pending_question=None,
            answered_questions=[],
            questions_asked=0,
            max_follow_up_questions=settings.max_follow_up_questions,
            rag_search_count=0,
            rag_query_override=None,
            verification=None,
            verification_attempts=0,
            execution_plan=[],
            next_action=None,
            planner_error=None,
            iteration_count=0,
            max_iterations=settings.max_orchestrator_iterations,
            triage_report=None,
            validation_status=ValidationStatus.PENDING_HUMAN_REVIEW,
            human_decision=None,
            tool_trace=[],
            errors=[],
        )

    async def start_triage(
        self,
        intake: PatientIntakeRequest,
        mode: Optional[Literal["agent", "baseline"]] = None,
    ) -> dict[str, Any]:
        """Run the workflow until the clinician must answer a question or validate the report."""
        encounter_id = intake.encounter_id or f"ENC-{uuid4().hex[:10].upper()}"
        run_mode: Literal["agent", "baseline"] = "agent" if settings.require_llm_planner else (mode or self._mode)
        initial_state = self._build_initial_state(intake, encounter_id, run_mode)
        config = {"configurable": {"thread_id": encounter_id}}

        result_state = await self._graph.ainvoke(initial_state, config=config)
        await self._persist_snapshot(intake, encounter_id, result_state)
        return self._format_response(encounter_id, result_state)

    async def _stream_run(
        self,
        encounter_id: str,
        graph_input: Any,
        intake: PatientIntakeRequest | None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run the workflow and yield live progress events, then the final result."""
        queue: asyncio.Queue = asyncio.Queue()
        token = bind_progress_sink(queue)
        config = {"configurable": {"thread_id": encounter_id}}

        async def runner() -> dict[str, Any]:
            try:
                return await self._graph.ainvoke(graph_input, config=config)
            finally:
                queue.put_nowait(None)

        task = asyncio.create_task(runner())
        try:
            yield {
                "type": "stage",
                "status": "running",
                "node": "start",
                "message": f"Workflow started for encounter {encounter_id}.",
            }
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item
            result_state = await task
            await self._persist_snapshot(intake, encounter_id, result_state)
            yield {
                "type": "result",
                "message": "The agent stopped at the next human checkpoint.",
                "result": self._format_response(encounter_id, result_state),
            }
        finally:
            unbind_progress_sink(token)

    async def start_triage_stream(
        self,
        intake: PatientIntakeRequest,
        mode: Optional[Literal["agent", "baseline"]] = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Same as start_triage, but stream every step while the agent works."""
        encounter_id = intake.encounter_id or f"ENC-{uuid4().hex[:10].upper()}"
        run_mode: Literal["agent", "baseline"] = "agent" if settings.require_llm_planner else (mode or self._mode)
        initial_state = self._build_initial_state(intake, encounter_id, run_mode)
        async for event in self._stream_run(encounter_id, initial_state, intake):
            yield event

    async def answer_follow_up_stream(
        self,
        encounter_id: str,
        answer: FollowUpAnswer,
    ) -> AsyncIterator[dict[str, Any]]:
        """Resume after a follow-up answer and stream the reassessment."""
        async for event in self._stream_run(
            encounter_id, Command(resume=answer.model_dump(mode="json")), None
        ):
            yield event

    async def submit_human_validation_stream(
        self,
        encounter_id: str,
        decision: HumanValidationAction,
    ) -> AsyncIterator[dict[str, Any]]:
        """Resume after a clinician decision and stream the remaining steps."""
        snapshot = await self._graph.aget_state({"configurable": {"thread_id": encounter_id}})
        if snapshot and snapshot.values:
            self.check_review_decision(encounter_id, snapshot.values, decision)
        async for event in self._stream_run(
            encounter_id, Command(resume=decision.model_dump(mode="json")), None
        ):
            yield event

    async def retry_planner_stream(self, encounter_id: str) -> AsyncIterator[dict[str, Any]]:
        async for event in self._stream_run(encounter_id, Command(resume=True), None):
            yield event

    async def answer_follow_up(self, encounter_id: str, answer: FollowUpAnswer) -> dict[str, Any]:
        """Resume a paused encounter with the clinician's answer to a follow-up question."""
        config = {"configurable": {"thread_id": encounter_id}}
        snapshot = await self._graph.aget_state(config)
        if not snapshot or not snapshot.values:
            raise KeyError(f"Encounter '{encounter_id}' not found in active agent checkpoints.")
        if not snapshot.values.get("pending_question"):
            raise KeyError(f"Encounter '{encounter_id}' has no open follow-up question.")

        result_state = await self._graph.ainvoke(
            Command(resume=answer.model_dump(mode="json")),
            config=config,
        )
        await self._persist_snapshot(None, encounter_id, result_state)
        return self._format_response(encounter_id, result_state)

    async def submit_human_validation(
        self,
        encounter_id: str,
        decision: HumanValidationAction,
    ) -> dict[str, Any]:
        """Resume the paused workflow with clinician validation action."""
        if not verify_clinical_role(decision.reviewer_role):
            raise PermissionError(
                f"Role '{decision.reviewer_role}' is not authorized to validate clinical triage reports."
            )

        config = {"configurable": {"thread_id": encounter_id}}
        snapshot = await self._graph.aget_state(config)
        if not snapshot or not snapshot.values:
            raise KeyError(f"Encounter '{encounter_id}' not found in active agent checkpoints.")
        self.check_review_decision(encounter_id, snapshot.values, decision)

        result_state = await self._graph.ainvoke(
            Command(resume=decision.model_dump(mode="json")),
            config=config,
        )
        await self._persist_snapshot(None, encounter_id, result_state)
        return self._format_response(encounter_id, result_state)

    @staticmethod
    def check_review_decision(encounter_id: str, state: dict[str, Any], decision: HumanValidationAction) -> None:
        EmergencyTriageAgent._reject_open_follow_up(encounter_id, state)
        if decision.action in {"Approve", "Modify"} and (state.get("verification") or {}).get("supported") is not True:
            raise PendingFollowUpError("Report verification must pass before approving or modifying the assessment.")

    @staticmethod
    def _reject_open_follow_up(encounter_id: str, state: dict[str, Any]) -> None:
        """Stop a validation decision when a follow-up question is still open.

        The workflow is paused on that question. A resume with a validation decision
        would answer the question with it, so the clinician's decision is lost.
        """
        if state.get("planner_error"):
            raise PendingFollowUpError(f"Encounter '{encounter_id}' is waiting for an LLM decision. Retry the planner first.")
        pending = state.get("pending_question")
        if pending:
            question_id = pending.get("id") if isinstance(pending, dict) else None
            detail = f" (question '{question_id}')" if question_id else ""
            raise PendingFollowUpError(
                f"Encounter '{encounter_id}' has an open follow-up question{detail}. "
                "Answer it before you submit a validation decision."
            )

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
            original_intake = state.get("original_intake")
            if original_intake is None and intake is not None:
                original_intake = intake.model_dump(mode="json")
            previous_intake = json.loads(existing.intake_json) if existing else {}
            intake_payload = {**(original_intake or {"patient_id": state["patient_id"]}), **previous_intake}
            if original_intake is not None:
                intake_payload.setdefault("original_intake", original_intake)
            intake_payload["clinical_notes"] = state.get("raw_clinical_notes")
            intake_payload.pop("raw_vital_signs", None)
            intake_payload["vital_signs"] = state.get("raw_vital_signs")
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
        pending_question = state.get("pending_question")
        report = state.get("triage_report")

        if state.get("planner_error"):
            status = "planner_paused"
        elif pending_question:
            status = "awaiting_follow_up"
        elif report is not None and validation == ValidationStatus.PENDING_HUMAN_REVIEW:
            status = "awaiting_human_validation"
        else:
            status = "validated"

        return {
            "encounter_id": encounter_id,
            "patient_id": state["patient_id"],
            "agent_mode": state.get("agent_mode", "agent"),
            "status": status,
            "safety_status": safety.value if hasattr(safety, "value") else str(safety),
            "validation_status": validation.value if hasattr(validation, "value") else str(validation),
            "escalation_triggered": state.get("escalation_triggered", False),
            "escalation_records": state.get("escalation_records", []),
            "execution_plan": state.get("execution_plan", []),
            "tool_trace": trace,
            "triage_report": report,
            "observations": state.get("observations"),
            "decision_trace": state.get("decision_trace", []),
            "pending_question": pending_question,
            "planner_error": state.get("planner_error"),
            "answered_questions": state.get("answered_questions", []),
            "verification": state.get("verification"),
            "errors": state.get("errors", []),
            "human_decision": state.get("human_decision"),
        }


triage_agent = EmergencyTriageAgent()
