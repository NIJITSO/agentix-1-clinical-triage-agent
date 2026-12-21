"""LangGraph workflow for EmergencyTriageAgent.

Design:
- Deterministic safety runs outside the agent: vital-sign analysis, red-flag
  rules, escalation and clinician approval always run.
- The orchestrator sees clinical observations (not flags) and chooses:
  run a tool, repeat the protocol search with a better query, ask one
  follow-up question, or generate the report.
- The report is verified against input, tool results and protocols before
  the clinician sees it.
"""

import asyncio
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.agent_observations import (
    build_agent_options,
    build_triage_observations,
    parse_follow_up_answer,
)
from app.agents.agent_prompts import ORCHESTRATOR_SYSTEM_PROMPT
from app.agents.agent_state import TriageState
from app.agents.progress import emit_progress, wrap_node
from app.config import settings
from app.database.connection import AsyncSessionLocal
from app.database.repositories import EncounterRepository
from app.models.clinical_report import ClinicalTriageReport
from app.models.triage import (
    EscalationOutput,
    KnowledgeRetrievalOutput,
    MedicalImageAnalysisOutput,
    NLPExtractionOutput,
    RiskAssessmentOutput,
    SafetyStatus,
    ToolExecutionRecord,
    ValidationStatus,
    VitalSignsAnalysisOutput,
)
from app.safety.audit import audit_sink
from app.safety.clinical_guardrails import evaluate_clinical_guardrails
from app.safety.data_validation import detect_clinical_contradictions
from app.safety.report_verifier import pending_review_sources, verify_report
from app.services.llm_service import PlannerUnavailable, llm_service
from app.services.tool_gateway import tool_gateway
from app.tools.escalation_tool import EscalationInput, run_clinical_escalation
from app.tools.medical_image_tool import MedicalImageInput, run_medical_image_analyzer
from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor
from app.tools.medical_rag_tool import MedicalRAGInput, run_medical_knowledge_retrieval
from app.tools.patient_record_tool import PatientRecordInput, run_patient_record_manager
from app.tools.report_generator_tool import ReportGeneratorInput, run_report_generator
from app.tools.risk_assessment_tool import RiskAssessmentInput, run_risk_assessment
from app.tools.vital_signs_tool import VitalSignsAnalyzerInput, run_vital_signs_analyzer

MAX_VERIFICATION_ATTEMPTS = 2


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _symptoms(state: TriageState) -> list[str]:
    return list(
        dict.fromkeys(
            (state.get("extracted_nlp") or {}).get("symptoms", [])
            + (state.get("reported_symptoms") or [])
        )
    )


def _resolve_image_path(raw_path: str) -> Path | None:
    """Resolve an image reference inside the upload folder only."""
    raw = (raw_path or "").strip()
    if not raw:
        return None
    candidate = Path(raw)
    if not candidate.is_absolute():
        candidate = settings.upload_dir / candidate
    try:
        resolved = candidate.resolve()
        root = settings.upload_dir.resolve()
    except OSError:
        return None
    if resolved != root and root not in resolved.parents:
        return None
    return resolved if resolved.is_file() else None


def _available_tools_for_state(state: TriageState) -> list[str]:
    """Tools the orchestrator may pick right now (safety tools are never listed)."""
    observations = build_triage_observations(state)
    tools = list(build_agent_options(state, observations)["tools"])
    if state.get("raw_vital_signs"):
        tools.insert(0, "vital_signs_analyzer")
    if not tools:
        tools.append("triage_report_generator")
    return tools


async def intake_node(state: TriageState) -> dict[str, Any]:
    """Step 1: Initialize encounter and read prior patient record (TOOL_06)."""
    started = _utc_now()
    audit_sink.record(
        encounter_id=state["encounter_id"],
        patient_id=state["patient_id"],
        actor_id=state.get("submitted_by_role", "triage_nurse"),
        actor_role=state.get("submitted_by_role", "triage_nurse"),
        event_type="ENCOUNTER_INTAKE_STARTED",
        details={"source": state.get("source", "patient_intake_form"), "agent_mode": state.get("agent_mode", "agent")},
    )

    record_result: dict[str, Any] = {}
    errors: list[str] = []
    status: Literal["success", "failed"] = "success"
    err_msg = None

    transport = "direct"
    try:
        record_result, transport = await tool_gateway.call(
            "patient_record_manager",
            {
                "patient_id": state["patient_id"],
                "encounter_id": state["encounter_id"],
                "operation": "read",
            },
        )
    except Exception as exc:
        status = "failed"
        err_msg = f"PatientRecordManager read failed: {exc}"
        errors.append(err_msg)

    completed = _utc_now()
    trace = ToolExecutionRecord(
        tool_id="TOOL_06",
        tool_name="Patient Record Manager",
        status=status,
        started_at=started,
        completed_at=completed,
        input_summary={"patient_id": state["patient_id"], "operation": "read", "transport": transport},
        output_summary={"operation_status": record_result.get("operation_status", "failed")},
        error_message=err_msg,
    )

    return {
        "patient_record": record_result,
        "execution_plan": ["intake: initialized encounter and checked prior authorized records"],
        "tool_trace": [trace],
        "errors": errors,
    }


async def safety_gate_node(state: TriageState) -> dict[str, Any]:
    """Step 2: Mandatory deterministic safety. Runs whatever the agent decides.

    TOOL_02 (vital-sign analysis) always runs here, then the red-flag rules,
    then TOOL_08 escalation when a rule triggers.
    """
    started = _utc_now()
    raw_vitals = dict(state.get("raw_vital_signs") or {})
    if raw_vitals.get("age") is None and state.get("age") is not None:
        raw_vitals["age"] = state["age"]

    allowed_fields = VitalSignsAnalyzerInput.model_fields
    analyzer_input = {k: v for k, v in raw_vitals.items() if k in allowed_fields}
    fingerprint = json.dumps(analyzer_input, sort_keys=True, default=str)

    updates: dict[str, Any] = {}
    new_trace: list[ToolExecutionRecord] = []

    vitals_analysis = state.get("vital_signs_analysis")
    if vitals_analysis is None or fingerprint != state.get("vitals_fingerprint"):
        try:
            vitals_payload, vitals_transport = await tool_gateway.call(
                "vital_signs_analyzer", dict(analyzer_input)
            )
            out = VitalSignsAnalysisOutput.model_validate(vitals_payload)
            vitals_analysis = out.model_dump()
            completed = _utc_now()

            updates["vital_signs_analysis"] = vitals_analysis
            updates["vitals_fingerprint"] = fingerprint
            updates["missing_information"] = out.missing_measurements

            new_trace.append(
                ToolExecutionRecord(
                    tool_id="TOOL_02",
                    tool_name="Vital Signs Analyzer (mandatory safety step)",
                    status="success" if out.analysis_status != "failed" else "failed",
                    started_at=started,
                    completed_at=completed,
                    input_summary={
                        **{k: v for k, v in analyzer_input.items() if v is not None},
                        "transport": vitals_transport,
                    },
                    output_summary={
                        "validated_measurements": out.validated_measurements,
                        "abnormal_findings": out.abnormal_findings,
                        "missing_measurements": out.missing_measurements,
                        "invalid_measurements": out.invalid_measurements,
                        "unit_conversions": out.unit_conversions,
                        "age_group": out.age_group,
                        "news2_applicable": out.news2_applicable,
                        "news2_score": out.news2_score,
                        "news2_risk_band": out.news2_risk_band,
                        "trend_findings": out.trend_findings,
                    },
                )
            )
        except Exception as exc:
            err = f"TOOL_02 Vital Signs Analyzer failed: {exc}"
            updates["errors"] = [err]
            updates["vital_signs_analysis"] = {
                "analysis_status": "failed",
                "validated_measurements": {},
                "missing_measurements": [],
                "abnormal_findings": [],
                "safety_alerts": [],
            }
            vitals_analysis = updates["vital_signs_analysis"]

    nlp = state.get("extracted_nlp") or {}
    vitals_analysis = vitals_analysis or {}
    warnings = list(dict.fromkeys(
        (nlp.get("warning_signs") or []) + (vitals_analysis.get("safety_alerts") or [])
    ))
    updates["warning_signs"] = warnings
    updates["conflicting_findings"] = detect_clinical_contradictions(
        reported_symptoms=_symptoms(state),
        negated_symptoms=nlp.get("negated_symptoms") or [],
        vital_abnormalities=vitals_analysis.get("abnormal_findings") or [],
    )
    eval_result = evaluate_clinical_guardrails(
        symptoms=_symptoms(state),
        warning_signs=warnings,
        vital_signs=raw_vitals,
        vital_analysis=vitals_analysis,
        age=state.get("age"),
    )

    current_status = state.get("safety_status", SafetyStatus.ROUTINE)
    new_status = eval_result.safety_status
    if current_status == SafetyStatus.URGENT_HUMAN_ASSESSMENT_REQUIRED:
        new_status = SafetyStatus.URGENT_HUMAN_ASSESSMENT_REQUIRED
    updates["safety_status"] = new_status

    escalated_rules = state.get("escalated_rule_ids") or []
    new_rules = [rule for rule in eval_result.triggered_rules if rule not in escalated_rules]
    if new_rules:
        try:
            escalation_payload, escalation_transport = await tool_gateway.call(
                "clinical_escalation",
                {
                    "patient_id": state["patient_id"],
                    "encounter_id": state["encounter_id"],
                    "alert_type": new_rules[0],
                    "severity": "CRITICAL",
                    "evidence": eval_result.evidence,
                    "recipient_role": "authorized_clinical_staff",
                },
            )
            escalation = EscalationOutput.model_validate(escalation_payload)
            completed = _utc_now()
            updates["escalation_triggered"] = True
            updates["escalated_rule_ids"] = [*escalated_rules, *new_rules]
            updates["safety_status"] = SafetyStatus.URGENT_HUMAN_ASSESSMENT_REQUIRED
            updates["escalation_records"] = [escalation.model_dump(mode="json")]
            updates["execution_plan"] = [
                f"SAFETY (outside agent): {', '.join(new_rules)} -> "
                f"alert {escalation.alert_id} ({escalation.alert_type}) dispatched"
            ]
            new_trace.append(
                ToolExecutionRecord(
                    tool_id="TOOL_08",
                    tool_name="Clinical Escalation and Notification Tool",
                    status="success",
                    started_at=started,
                    completed_at=completed,
                    input_summary={
                        "alert_type": escalation.alert_type,
                        "evidence": escalation.evidence,
                        "transport": escalation_transport,
                    },
                    output_summary={"alert_id": escalation.alert_id, "notification_status": escalation.notification_status},
                )
            )
        except Exception as exc:
            updates["errors"] = list(updates.get("errors") or []) + [f"TOOL_08 escalation failed: {exc}"]

    if new_trace:
        updates["tool_trace"] = new_trace
    return updates


async def orchestrator_node(state: TriageState) -> dict[str, Any]:
    """Step 3: Observe the findings and choose the next action."""
    iteration = state.get("iteration_count", 0) + 1
    observations = build_triage_observations(state)
    options = build_agent_options(state, observations)

    if iteration > state.get("max_iterations", 12):
        if settings.require_llm_planner:
            return {"next_action": "planner_pause", "planner_error": "The agent reached its step limit. Review this case directly."}
        return {
            "next_action": "report",
            "iteration_count": iteration,
            "observations": observations,
            "decision_trace": [
                {
                    "step": iteration,
                    "stage": "orchestrator",
                    "mode": "guard",
                    "observed": observations,
                    "considered": ["generate_report"],
                    "chose": "generate_report",
                    "rationale": "Maximum step count reached. The report is generated and clinician approval still applies.",
                }
            ],
            "execution_plan": [f"step {iteration}: max iterations reached -> generate report"],
        }

    planner_started = perf_counter()
    if state.get("agent_mode") == "baseline":
        step = _baseline_step(options)
    else:
        emit_progress(
            "Choosing the next step with the configured planner.",
            status="running",
            node="orchestrator_node",
            event_type="thinking",
        )
        try:
            step = await llm_service.decide_next_step(
                system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
                observations=observations,
                options=options,
            )
        except PlannerUnavailable as exc:
            return {
                "next_action": "planner_pause",
                "planner_error": str(exc),
                "observations": observations,
                "decision_trace": [{
                    "step": iteration,
                    "stage": "orchestrator",
                    "mode": "planner_unavailable",
                    "planner_duration_ms": round((perf_counter() - planner_started) * 1000),
                    "observed": observations,
                    "considered": options["actions"],
                    "chose": "paused",
                    "rationale": str(exc),
                }],
            }

    planner_duration_ms = round((perf_counter() - planner_started) * 1000)
    # A report must never come before the narrative is structured. The red-flag
    # rules read the extracted symptoms, so a skipped NLP step can hide an alert.
    has_narrative = bool(
        (state.get("raw_patient_description") or "").strip()
        or (state.get("raw_clinical_notes") or "").strip()
        or (state.get("raw_medical_history") or "").strip()
    )
    if (
        not settings.require_llm_planner
        and step["action"] == "generate_report"
        and has_narrative
        and state.get("extracted_nlp") is None
        and "medical_nlp_extractor" in (options.get("tools") or [])
    ):
        step = {
            "action": "run_tool",
            "tool": "medical_nlp_extractor",
            "query": None,
            "question": None,
            "rationale": (
                "Report blocked by the workflow guard: the clinical narrative has not been "
                "structured yet, and the red-flag rules need the extracted symptoms."
            ),
            "mode": "guard",
        }

    # A valid attached image is analysed before the workflow asks for missing
    # vitals or writes the report. Safety has already run, so an urgent
    # escalation still defers imaging. Missing vital signs never block it.
    if (
        not settings.require_llm_planner
        and state.get("image_references")
        and state.get("image_analysis") is None
        and settings.enable_optional_imaging_tool
        and not state.get("escalation_triggered", False)
    ):
        step = {
            "action": "run_tool",
            "tool": "medical_image_analyzer",
            "query": None,
            "question": None,
            "rationale": (
                "Image attached and not yet analysed; run TOOL_03 before asking "
                "for missing measurements or generating the report."
            ),
            "mode": "guard",
        }

    action = step["action"]
    if action == "run_tool":
        next_action = step.get("tool") or "report"
        chose = f"run_tool: {next_action}"
    elif action == "ask_question":
        next_action = "ask_follow_up"
        chose = f"ask_question: {(step.get('question') or {}).get('id')}"
    elif action == "repeat_search":
        next_action = "medical_knowledge_retrieval"
        chose = "repeat_search"
    else:
        next_action = "report"
        chose = "generate_report"

    updates: dict[str, Any] = {
        "next_action": next_action,
        "planner_error": None,
        "iteration_count": iteration,
        "observations": observations,
        "decision_trace": [
            {
                "step": iteration,
                "stage": "orchestrator",
                "mode": step.get("mode", "unknown"),
                "model": step.get("model"),
                "planner_duration_ms": planner_duration_ms,
                "observed": {
                    "symptoms": observations.get("symptoms"),
                    "available_measurements": observations.get("available_measurements"),
                    "vital_analysis_status": observations.get("vital_analysis_status"),
                    "missing_measurements": observations.get("missing_measurements"),
                    "abnormal_observations": observations.get("abnormal_observations"),
                    "contradictions": observations.get("contradictions"),
                    "available_images": observations.get("available_images"),
                    "image_findings": observations.get("image_findings"),
                    "protocols": observations.get("protocol_titles"),
                    "safety_status": observations.get("safety_status"),
                    "questions_answered": observations.get("questions_answered"),
                },
                "considered": list(options.get("actions") or [])
                + list(options.get("tools") or [])
                + [q["id"] for q in options.get("questions") or []],
                "chose": chose,
                "rationale": step.get("rationale", ""),
            }
        ],
        "execution_plan": [f"step {iteration} ({step.get('mode', 'agent')}): {chose} — {step.get('rationale', '')}"],
    }

    if action == "ask_question":
        question = step.get("question")
        if question:
            question = await llm_service.phrase_follow_up_question(
                question=question, observations=observations
            )
            step["question"] = question
        updates["pending_question"] = question
        updates["questions_asked"] = int(state.get("questions_asked", 0) or 0) + 1
    if action == "repeat_search":
        updates["rag_query_override"] = step.get("query")
    return updates


def _baseline_step(options: dict[str, Any]) -> dict[str, Any]:
    """Fixed pipeline kept as baseline and fallback. No questions, no re-search."""
    tools = options.get("tools") or []
    for name in ("medical_nlp_extractor", "medical_knowledge_retrieval", "clinical_risk_assessment"):
        if name in tools:
            return {
                "action": "run_tool",
                "tool": name,
                "query": options.get("default_query"),
                "question": None,
                "rationale": f"Baseline pipeline runs '{name}' in fixed order.",
                "mode": "baseline_pipeline",
            }
    return {
        "action": "generate_report",
        "tool": None,
        "query": None,
        "question": None,
        "rationale": "Baseline pipeline runs the fixed sequence and stops.",
        "mode": "baseline_pipeline",
    }


async def nlp_node(state: TriageState) -> dict[str, Any]:
    """Execute TOOL_01 Medical NLP Extractor."""
    started = _utc_now()
    desc = state.get("raw_patient_description") or ""
    if state.get("reported_symptoms"):
        joined = ", ".join(state["reported_symptoms"])
        desc = f"{desc}. Reported symptoms: {joined}".strip(". ")

    try:
        nlp_payload, nlp_transport = await tool_gateway.call(
            "medical_nlp_extractor",
            {
                "patient_description": desc or None,
                "clinical_notes": state.get("raw_clinical_notes"),
                "medical_history": state.get("raw_medical_history"),
            },
        )
        out = NLPExtractionOutput.model_validate(nlp_payload)
        merged_symptoms = list(dict.fromkeys((state.get("reported_symptoms") or []) + out.symptoms))
        out_dict = out.model_dump()
        out_dict["symptoms"] = merged_symptoms
        emit_progress(
            f"Found {len(merged_symptoms)} symptom(s), {len(out.warning_signs)} warning sign(s).",
            status="info",
            node="nlp_node",
        )
        completed = _utc_now()
        return {
            "extracted_nlp": out_dict,
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_01",
                    tool_name="Medical NLP Extractor",
                    status="success",
                    started_at=started,
                    completed_at=completed,
                    input_summary={
                        "has_description": bool(desc),
                        "has_notes": bool(state.get("raw_clinical_notes")),
                        "transport": nlp_transport,
                    },
                    output_summary={
                        "symptoms": merged_symptoms,
                        "negated_symptoms": out.negated_symptoms,
                        "warning_signs": out.warning_signs,
                        "terminology_codes": out.terminology_codes,
                        "confidence": out.confidence,
                        "requires_human_review": out.requires_human_review,
                        "review_reasons": out.review_reasons,
                        "extraction_method": out.extraction_method,
                    },
                )
            ],
        }
    except Exception as exc:
        completed = _utc_now()
        err = f"TOOL_01 Medical NLP Extractor failed: {exc}"
        return {
            "extracted_nlp": {"symptoms": list(state.get("reported_symptoms") or []), "error": str(exc)},
            "errors": [err],
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_01",
                    tool_name="Medical NLP Extractor",
                    status="failed",
                    started_at=started,
                    completed_at=completed,
                    input_summary={},
                    output_summary={},
                    error_message=err,
                )
            ],
        }


async def rag_node(state: TriageState) -> dict[str, Any]:
    """Execute TOOL_04 Medical Knowledge Retrieval, with an optional refined query."""
    started = _utc_now()
    symptoms = _symptoms(state)
    observations = list((state.get("vital_signs_analysis") or {}).get("abnormal_findings", []))
    question = state.get("rag_query_override") or (
        f"Emergency triage protocol for {', '.join(symptoms)}"
        if symptoms
        else "General emergency triage assessment protocol"
    )

    try:
        rag_payload, rag_transport = await tool_gateway.call(
            "medical_knowledge_retrieval",
            {
                "clinical_question": question,
                "symptoms": symptoms,
                "observations": observations,
            },
        )
        out = KnowledgeRetrievalOutput.model_validate(rag_payload)
        completed = _utc_now()
        previous = (state.get("retrieved_protocols") or {}).get("protocol_references", [])
        merged_refs = list(dict.fromkeys(previous + out.protocol_references))
        merged_passages = list(
            dict.fromkeys(
                ((state.get("retrieved_protocols") or {}).get("relevant_passages", []))
                + out.relevant_passages
            )
        )
        payload = out.model_dump()
        payload["protocol_references"] = merged_refs
        payload["relevant_passages"] = merged_passages
        # Keep the structured documents from earlier searches too, so the
        # approval status of every cited passage stays visible.
        previous_docs = (state.get("retrieved_protocols") or {}).get("retrieved_documents") or []
        merged_docs: list[dict[str, Any]] = []
        seen_docs: set[tuple[str, str]] = set()
        for doc in list(previous_docs) + [d.model_dump() for d in out.retrieved_documents]:
            if not isinstance(doc, dict):
                continue
            key = (str(doc.get("document_id")), str(doc.get("passage")))
            if key in seen_docs:
                continue
            seen_docs.add(key)
            merged_docs.append(doc)
        payload["retrieved_documents"] = merged_docs
        emit_progress(
            f"Found {len(merged_refs)} protocol reference(s) for this case.",
            status="info",
            node="rag_node",
        )

        return {
            "retrieved_protocols": payload,
            "rag_query_override": None,
            "rag_search_count": int(state.get("rag_search_count", 0) or 0) + 1,
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_04",
                    tool_name="Medical Knowledge Retrieval",
                    status="success",
                    started_at=started,
                    completed_at=completed,
                    input_summary={"question": question, "symptoms": symptoms, "transport": rag_transport},
                    output_summary={
                        "protocol_references": out.protocol_references,
                        "confidence": out.retrieval_confidence,
                        "retrieval_method": out.retrieval_method,
                        "search_number": int(state.get("rag_search_count", 0) or 0) + 1,
                    },
                )
            ],
        }
    except Exception as exc:
        completed = _utc_now()
        err = f"TOOL_04 Medical Knowledge Retrieval failed: {exc}"
        return {
            "retrieved_protocols": {"protocol_references": [], "relevant_passages": []},
            "rag_search_count": int(state.get("rag_search_count", 0) or 0) + 1,
            "errors": [err],
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_04",
                    tool_name="Medical Knowledge Retrieval",
                    status="failed",
                    started_at=started,
                    completed_at=completed,
                    input_summary={"question": question},
                    output_summary={},
                    error_message=err,
                )
            ],
        }


async def risk_node(state: TriageState) -> dict[str, Any]:
    """Execute TOOL_05 Clinical Risk Assessment Engine."""
    started = _utc_now()
    symptoms = _symptoms(state)
    protocol_criteria = (state.get("retrieved_protocols") or {}).get("relevant_passages", [])

    try:
        emit_progress(
            "Score NEWS2, qSOFA and the acuity band.",
            status="running",
            node="risk_node",
        )
        risk_payload, risk_transport = await tool_gateway.call(
            "clinical_risk_assessment",
            {
                "symptoms": symptoms,
                "vital_signs": state.get("raw_vital_signs") or {},
                "vital_analysis": state.get("vital_signs_analysis"),
                "patient_context": {
                    "age": state.get("age"),
                    "warning_signs": state.get("warning_signs") or [],
                },
                "protocol_criteria": protocol_criteria,
            },
        )
        out = RiskAssessmentOutput.model_validate(risk_payload)
        emit_progress(
            f"NEWS2 {out.news2_score} ({out.news2_risk_band}), "
            f"{len(out.critical_alerts)} critical alert(s).",
            status="info",
            node="risk_node",
        )
        completed = _utc_now()
        return {
            "risk_assessment": out.model_dump(),
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_05",
                    tool_name="Clinical Risk Assessment Engine",
                    status="success",
                    started_at=started,
                    completed_at=completed,
                    input_summary={"symptoms": symptoms, "age": state.get("age"), "transport": risk_transport},
                    output_summary={
                        "critical_alerts": out.critical_alerts,
                        "proposed_acuity_band": out.proposed_acuity_band,
                        "news2_score": out.news2_score,
                        "news2_risk_band": out.news2_risk_band,
                        "qsofa_score": out.qsofa_score,
                        "insufficient_evidence_flags": out.insufficient_evidence_flags,
                    },
                )
            ],
        }
    except Exception as exc:
        completed = _utc_now()
        err = f"TOOL_05 Clinical Risk Assessment Engine failed: {exc}"
        return {
            "risk_assessment": {"critical_alerts": [], "proposed_acuity_band": "requires_professional_assessment"},
            "errors": [err],
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_05",
                    tool_name="Clinical Risk Assessment Engine",
                    status="failed",
                    started_at=started,
                    completed_at=completed,
                    input_summary={},
                    output_summary={},
                    error_message=err,
                )
            ],
        }


async def image_node(state: TriageState) -> dict[str, Any]:
    """Execute TOOL_03 Medical Image Analyzer on the attached images."""
    import hashlib

    started = _utc_now()
    refs = list(state.get("image_references") or [])[: settings.max_images_per_encounter]
    results: list[dict[str, Any]] = []
    findings: list[str] = []
    limitations: list[str] = []
    model_summaries: list[dict[str, Any]] = []
    raw_predictions: list[list[dict[str, Any]]] = []
    preprocessing_summaries: list[dict[str, Any]] = []
    image_details: list[dict[str, Any]] = []
    errors: list[str] = []
    not_analyzed_reasons: list[str] = []
    image_transport = "direct"

    if not refs:
        not_analyzed_reasons.append("No image references were attached to this encounter.")

    if refs:
        emit_progress(
            "Load the image model once, then read each image. This can take about 20 to 30 seconds.",
            status="running",
            node="image_node",
        )

    for ref in refs:
        image_path_raw = str(ref.get("image_path") or "")
        filename = Path(image_path_raw).name
        image_hash: str | None = None
        resolved = _resolve_image_path(image_path_raw)
        detail: dict[str, Any] = {
            "filename": filename,
            "image_hash": None,
            "image_type": ref.get("image_type", "X-ray"),
            "image_path": image_path_raw,
        }
        image_details.append(detail)

        if resolved is None:
            reason = "Image file not found in the authorized upload folder."
            errors.append(f"TOOL_03 skipped image '{filename}': {reason}")
            not_analyzed_reasons.append(f"{filename}: {reason}")
            continue
        try:
            image_hash = hashlib.sha256(resolved.read_bytes()).hexdigest()
            detail["image_hash"] = image_hash
        except OSError as exc:
            reason = f"Could not read image for hashing: {exc}"
            errors.append(f"TOOL_03 skipped image '{filename}': {reason}")
            not_analyzed_reasons.append(f"{filename}: {reason}")
            continue

        try:
            image_payload, image_transport = await tool_gateway.call(
                "medical_image_analyzer",
                {
                    "image_path": str(resolved),
                    "image_type": ref.get("image_type", "X-ray"),
                    "clinical_context": ref.get("clinical_context"),
                },
            )
            out = MedicalImageAnalysisOutput.model_validate(image_payload)
            dumped = out.model_dump(mode="json")
            results.append(dumped)
            findings.extend(out.candidate_findings)
            limitations.extend(out.limitations)
            raw_predictions.append(list(out.abnormality_predictions or []))
            preprocessing_summaries.append(dict(out.preprocessing_summary or {}))
            summary = {
                "image_type": out.image_type,
                "pipeline": out.selected_pipeline,
                "model_name": "torchxrayvision DenseNet-121",
                "model_version": out.model_status.model_identifier,
                "inference_status": out.model_status.inference_status,
                "model_identifier": out.model_status.model_identifier,
                "model_loaded": out.model_status.model_loaded,
                "device": out.model_status.device,
                "inference_duration_ms": out.model_status.inference_duration_ms,
                "load_duration_ms": out.model_status.load_duration_ms,
                "analysis_status": out.analysis_status,
                "patient_id": state.get("patient_id"),
                "encounter_id": state.get("encounter_id"),
                "filename": filename,
                "image_hash": image_hash,
            }
            model_summaries.append(summary)
            if out.analysis_status != "completed" or out.model_status.inference_status != "completed":
                reason = (
                    out.model_status.fallback_reason
                    or "; ".join(out.limitations)
                    or f"Analysis status: {out.analysis_status}"
                )
                errors.append(f"TOOL_03 image '{filename}' was not fully analysed: {reason}")
                not_analyzed_reasons.append(f"{filename}: {reason}")
        except Exception as exc:
            reason = f"Medical Image Analyzer raised an exception: {exc}"
            errors.append(f"TOOL_03 Medical Image Analyzer failed for '{filename}': {exc}")
            not_analyzed_reasons.append(f"{filename}: {reason}")

    findings = list(dict.fromkeys(findings))
    limitations = list(dict.fromkeys(limitations))
    completed = _utc_now()
    ran = bool(results)
    any_failed = any(
        (r.get("analysis_status") != "completed") or (r.get("model_status", {}).get("inference_status") != "completed")
        for r in results
    )
    if refs:
        emit_progress(
            f"Image read finished. {len(findings)} candidate finding(s).",
            status="info" if (not errors and not any_failed) else "failed",
            node="image_node",
        )

    status = "success"
    if not refs:
        status = "skipped"
    elif errors or any_failed:
        status = "failed"
    elif not ran:
        status = "failed"

    not_analyzed_reason = "; ".join(not_analyzed_reasons) if not_analyzed_reasons else None
    if not_analyzed_reason:
        limitations = list(dict.fromkeys(limitations + [f"Not analysed: {not_analyzed_reason}"]))

    updates: dict[str, Any] = {
        "image_analysis": {
            "images": results,
            "candidate_findings": findings,
            "limitations": limitations,
            "model_status": model_summaries,
            "image_details": image_details,
            "raw_predictions": raw_predictions,
            "preprocessing": preprocessing_summaries,
            "not_analyzed_reason": not_analyzed_reason,
        },
        "tool_trace": [
            ToolExecutionRecord(
                tool_id="TOOL_03",
                tool_name="Medical Image Analyzer",
                status=status,
                started_at=started,
                completed_at=completed,
                input_summary={
                    "patient_id": state.get("patient_id"),
                    "encounter_id": state.get("encounter_id"),
                    "image_count": len(refs),
                    "image_types": [r.get("image_type") for r in refs],
                    "images": image_details,
                    "image_filenames": [d.get("filename") for d in image_details],
                    "image_hashes": [d.get("image_hash") for d in image_details],
                    "transport": image_transport,
                },
                output_summary={
                    "patient_id": state.get("patient_id"),
                    "encounter_id": state.get("encounter_id"),
                    "candidate_findings": findings,
                    "raw_predictions": raw_predictions,
                    "model_status": model_summaries,
                    "preprocessing": preprocessing_summaries,
                    "inference_duration_ms": [
                        s.get("inference_duration_ms") for s in model_summaries
                    ],
                    "limitations": limitations,
                    "not_analyzed_reason": not_analyzed_reason,
                },
                error_message="; ".join(errors) if errors else None,
            )
        ],
    }
    if errors:
        updates["errors"] = errors
    return updates


async def follow_up_question_node(state: TriageState) -> dict[str, Any]:
    """Ask one follow-up question, wait for the answer, then return to safety."""
    question = dict(state.get("pending_question") or {})
    if not question:
        return {"execution_plan": ["follow-up: no pending question"]}

    answer = interrupt(
        {
            "type": "follow_up_question",
            "encounter_id": state["encounter_id"],
            "patient_id": state["patient_id"],
            "question": question,
            "available_actions": ["answer_question", "skip_question"],
        }
    )

    skip = bool(answer.get("skip")) or str(answer.get("action") or "").lower() == "skip_question"
    parsed = (
        {}
        if skip
        else parse_follow_up_answer(
            fields=question.get("fields") or [],
            answer_text=answer.get("answer"),
            supplied_vitals=answer.get("vital_signs"),
        )
    )

    updated_vitals = dict(state.get("raw_vital_signs") or {})
    updated_vitals.update(parsed)

    record = {
        "id": question.get("id"),
        "question": question.get("question"),
        "why": question.get("reason"),
        "answer": answer.get("answer") or parsed or ("skipped" if skip else ""),
        "parsed_vital_signs": parsed,
        "skipped": skip,
        "answered_by": answer.get("answered_by", "triage_nurse"),
        "timestamp": _utc_now().isoformat(),
    }

    audit_event = audit_sink.record(
        encounter_id=state["encounter_id"],
        patient_id=state["patient_id"],
        actor_id=record["answered_by"],
        actor_role="triage_nurse",
        event_type="AGENT_FOLLOW_UP_ANSWERED" if not skip else "AGENT_FOLLOW_UP_SKIPPED",
        details={"question_id": record["id"], "parsed_vital_signs": parsed},
    )
    async with AsyncSessionLocal() as session:
        await EncounterRepository(session).write_audit_log(audit_event)

    return {
        "raw_vital_signs": updated_vitals,
        "pending_question": None,
        "answered_questions": [record],
        "vital_signs_analysis": None,
        "vitals_fingerprint": None,
        "risk_assessment": None,
        "retrieved_protocols": None,
        "rag_search_count": 0,
        "rag_query_override": None,
        "execution_plan": [
            f"follow-up: {record['id']} "
            + ("skipped by clinician" if skip else f"answered with {parsed or 'no parsed value'}")
        ],
    }


async def report_node(state: TriageState) -> dict[str, Any]:
    """Execute TOOL_07 Triage Report Generator."""
    started = _utc_now()
    protocols = (state.get("retrieved_protocols") or {}).get("protocol_references", [])
    pending_ids, _ = pending_review_sources(state)
    protocols = [reference for reference in protocols if reference.partition(":")[0].strip() not in pending_ids]

    unsupported = list((state.get("verification") or {}).get("unsupported") or [])
    retry = bool(unsupported)

    missing_info = list(state.get("missing_information") or [])
    if state.get("vital_signs_analysis") is None:
        missing_info.append("Vital signs not provided")
    missing_info = [item for item in missing_info if item not in unsupported]

    emit_progress(
        "Assemble the report from the selected tools' structured findings.",
        status="running",
        node="report_node",
        event_type="thinking",
    )
    report_payload, report_transport = await tool_gateway.call(
        "triage_report_generator",
        ReportGeneratorInput(
            patient_id=state["patient_id"],
            encounter_id=state["encounter_id"],
            patient_information={
                "age": state.get("age"),
                "sex": state.get("sex"),
                "reported_symptoms": state.get("reported_symptoms") or [],
            },
            extracted_symptoms=state.get("extracted_nlp") or {},
            vital_sign_analysis=state.get("vital_signs_analysis") or {},
            retrieved_protocols=[p for p in protocols if p not in unsupported],
            image_findings={
                "candidate_findings": (state.get("image_analysis") or {}).get("candidate_findings", []),
                "limitations": (state.get("image_analysis") or {}).get("limitations", []),
            },
            risk_assessment=state.get("risk_assessment") or {},
            missing_information=missing_info,
            conflicting_findings=state.get("conflicting_findings") or [],
            safety_status=state.get("safety_status", SafetyStatus.ROUTINE),
            tool_failures=state.get("errors") or [],
            force_deterministic_explanation=retry,
        ).model_dump(mode="json"),
    )
    report = ClinicalTriageReport.model_validate(report_payload)
    completed = _utc_now()
    report_dict = report.model_dump(mode="json")
    emit_progress(
        f"Report {report.report_id} is ready for clinician review.",
        status="info",
        node="report_node",
    )

    return {
        "triage_report": report_dict,
        "validation_status": ValidationStatus.PENDING_HUMAN_REVIEW,
        "tool_trace": [
            ToolExecutionRecord(
                tool_id="TOOL_07",
                tool_name="Triage Report Generator",
                status="success",
                started_at=started,
                completed_at=completed,
                input_summary={
                    "patient_id": state["patient_id"],
                    "safety_status": report.safety_status.value,
                    "regeneration": retry,
                    "transport": report_transport,
                },
                output_summary={"report_id": report.report_id, "validation_status": report.validation_status.value},
            )
        ],
    }


async def verify_node(state: TriageState) -> dict[str, Any]:
    """Check every report statement against input, tool results and protocols."""
    attempts = int(state.get("verification_attempts", 0) or 0) + 1
    verdict = verify_report(report=state.get("triage_report") or {}, state=state, require_structured_explanation=True)
    verdict["attempt"] = attempts
    emit_progress(
        f"Checked {verdict['claims_checked']} statement(s): "
        f"{len(verdict['unsupported'])} unsupported.",
        status="info" if not verdict["unsupported"] else "failed",
        node="verify_node",
    )

    updates: dict[str, Any] = {
        "verification": verdict,
        "verification_attempts": attempts,
        "execution_plan": [
            "verification: "
            + (
                f"{len(verdict['unsupported'])} unsupported statement(s) -> send back once"
                if verdict["unsupported"] and attempts < MAX_VERIFICATION_ATTEMPTS
                else f"{verdict['claims_checked']} statement(s) checked, "
                f"{len(verdict['unsupported'])} unsupported"
            )
        ],
    }
    if verdict["unsupported"] and attempts >= MAX_VERIFICATION_ATTEMPTS:
        updates["errors"] = [
            f"Report verification: unsupported statement kept for clinician review: {claim}"
            for claim in verdict["unsupported"]
        ]
    return updates


async def human_validation_node(state: TriageState) -> dict[str, Any]:
    """Mandatory HITL interrupt. Cannot be skipped by the agent."""
    decision: dict[str, Any] = interrupt(
        {
            "type": "human_validation",
            "encounter_id": state["encounter_id"],
            "patient_id": state["patient_id"],
            "triage_report": state.get("triage_report"),
            "safety_status": state.get("safety_status", SafetyStatus.ROUTINE).value,
            "verification": state.get("verification"),
            "available_actions": ["Approve", "Modify", "Reject", "Request_additional_information"],
        }
    )

    action = decision.get("action")
    audit_event = audit_sink.record(
        encounter_id=state["encounter_id"],
        patient_id=state["patient_id"],
        actor_id=decision.get("reviewer_id", "unknown_clinician"),
        actor_role=decision.get("reviewer_role", "emergency_physician"),
        event_type=f"HUMAN_VALIDATION_{str(action).upper()}",
        details=decision,
    )
    async with AsyncSessionLocal() as session:
        await EncounterRepository(session).write_audit_log(audit_event)

    if action == "Request_additional_information":
        updated_vitals = dict(state.get("raw_vital_signs") or {})
        if decision.get("additional_vital_signs"):
            updated_vitals.update(decision["additional_vital_signs"])
        extra_notes = (decision.get("additional_notes") or "").strip()
        combined_notes = state.get("raw_clinical_notes") or ""
        if extra_notes:
            combined_notes = f"{combined_notes}\n[Clinician Addendum]: {extra_notes}".strip()

        return {
            "raw_vital_signs": updated_vitals,
            "raw_clinical_notes": combined_notes or None,
            "extracted_nlp": None if extra_notes else state.get("extracted_nlp"),
            "vital_signs_analysis": None,
            "vitals_fingerprint": None,
            "risk_assessment": None,
            "retrieved_protocols": None,
            "rag_search_count": 0,
            "rag_query_override": None,
            "iteration_count": 0,
            "triage_report": None,
            "verification": None,
            "verification_attempts": 0,
            "validation_status": ValidationStatus.ADDITIONAL_INFO_REQUESTED,
            "human_decision": decision,
            "execution_plan": ["HITL: clinician requested additional evaluation with updated inputs"],
        }

    status_map = {
        "Approve": ValidationStatus.APPROVED,
        "Modify": ValidationStatus.MODIFIED,
        "Reject": ValidationStatus.REJECTED,
    }
    final_status = status_map.get(action, ValidationStatus.PENDING_HUMAN_REVIEW)
    updated_report = dict(state.get("triage_report") or {})
    updated_report["validation_status"] = final_status.value
    updated_report["reviewer_decision"] = decision
    if action == "Modify" and decision.get("modified_priority"):
        updated_report["proposed_priority"] = decision["modified_priority"]

    return {
        "triage_report": updated_report,
        "validation_status": final_status,
        "human_decision": decision,
        "execution_plan": [f"HITL: clinician action '{action}' recorded by {decision.get('reviewer_id')}"],
    }


async def documentation_node(state: TriageState) -> dict[str, Any]:
    """Persist validated encounter and audit record via TOOL_06."""
    started = _utc_now()
    decision = state.get("human_decision") or {}
    trace_serialized = [t.model_dump(mode="json") for t in (state.get("tool_trace") or [])]

    try:
        res, doc_transport = await tool_gateway.call(
            "patient_record_manager",
            PatientRecordInput(
                patient_id=state["patient_id"],
                encounter_id=state["encounter_id"],
                operation="write",
                actor_id=decision.get("reviewer_id", "EmergencyTriageAgent"),
                actor_role=decision.get("reviewer_role", "emergency_physician"),
                payload={
                    "report_data": state.get("triage_report"),
                    "tool_trace": trace_serialized,
                    "safety_status": state.get("safety_status", SafetyStatus.ROUTINE).value,
                    "validation_status": state.get("validation_status", ValidationStatus.PENDING_HUMAN_REVIEW).value,
                    "human_decision": decision,
                    "agent_mode": state.get("agent_mode", "agent"),
                    "decision_trace": state.get("decision_trace", []),
                    "answered_questions": state.get("answered_questions", []),
                    "verification": state.get("verification"),
                },
            ).model_dump(mode="json"),
        )
        completed = _utc_now()
        return {
            "patient_record": res,
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_06",
                    tool_name="Patient Record Manager",
                    status="success",
                    started_at=started,
                    completed_at=completed,
                    input_summary={
                        "operation": "write",
                        "encounter_id": state["encounter_id"],
                        "transport": doc_transport,
                    },
                    output_summary={"operation_status": res.get("operation_status")},
                )
            ],
        }
    except Exception as exc:
        completed = _utc_now()
        err = f"TOOL_06 documentation write failed: {exc}"
        return {
            "errors": [err],
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_06",
                    tool_name="Patient Record Manager",
                    status="failed",
                    started_at=started,
                    completed_at=completed,
                    input_summary={"operation": "write"},
                    output_summary={},
                    error_message=err,
                )
            ],
        }


def route_from_orchestrator(state: TriageState) -> str:
    mapping = {
        "medical_nlp_extractor": "nlp_node",
        "medical_knowledge_retrieval": "rag_node",
        "clinical_risk_assessment": "risk_node",
        "medical_image_analyzer": "image_node",
        "ask_follow_up": "follow_up_question_node",
        "report": "report_node",
        "triage_report_generator": "report_node",
        "planner_pause": "planner_pause_node",
    }
    return mapping.get(state.get("next_action") or "", "report_node")


async def planner_pause_node(state: TriageState) -> dict[str, Any]:
    interrupt({"planner_error": state["planner_error"]})
    return {"planner_error": None}


def route_from_verify(state: TriageState) -> Literal["report_node", "human_validation_node"]:
    verdict = state.get("verification") or {}
    attempts = int(state.get("verification_attempts", 0) or 0)
    if verdict.get("unsupported") and attempts < MAX_VERIFICATION_ATTEMPTS:
        return "report_node"
    return "human_validation_node"


def route_from_hitl(state: TriageState) -> Literal["safety_gate_node", "documentation_node"]:
    if state.get("validation_status") == ValidationStatus.ADDITIONAL_INFO_REQUESTED:
        return "safety_gate_node"
    return "documentation_node"


def route_from_safety(state: TriageState) -> Literal["nlp_node", "orchestrator_node"]:
    if (
        state.get("validation_status") == ValidationStatus.ADDITIONAL_INFO_REQUESTED
        and state.get("extracted_nlp") is None
        and state.get("raw_clinical_notes")
    ):
        return "nlp_node"
    return "orchestrator_node"


def build_triage_graph(checkpointer: Any = None):
    """Compile the single-orchestrator EmergencyTriageAgent LangGraph workflow."""
    graph = StateGraph(TriageState)

    # Every node is wrapped so a live stream can show its start, end and pause.
    for name, node_fn in (
        ("intake_node", intake_node),
        ("safety_gate_node", safety_gate_node),
        ("orchestrator_node", orchestrator_node),
        ("planner_pause_node", planner_pause_node),
        ("nlp_node", nlp_node),
        ("rag_node", rag_node),
        ("risk_node", risk_node),
        ("image_node", image_node),
        ("follow_up_question_node", follow_up_question_node),
        ("report_node", report_node),
        ("verify_node", verify_node),
        ("human_validation_node", human_validation_node),
        ("documentation_node", documentation_node),
    ):
        graph.add_node(name, wrap_node(name, node_fn))

    graph.add_edge(START, "intake_node")
    graph.add_edge("intake_node", "safety_gate_node")
    graph.add_conditional_edges(
        "safety_gate_node",
        route_from_safety,
        {"nlp_node": "nlp_node", "orchestrator_node": "orchestrator_node"},
    )

    graph.add_conditional_edges(
        "orchestrator_node",
        route_from_orchestrator,
        {
            "nlp_node": "nlp_node",
            "rag_node": "rag_node",
            "risk_node": "risk_node",
            "image_node": "image_node",
            "follow_up_question_node": "follow_up_question_node",
            "report_node": "report_node",
            "planner_pause_node": "planner_pause_node",
        },
    )
    graph.add_edge("planner_pause_node", "orchestrator_node")

    # Every analytical tool returns to the mandatory deterministic safety step
    for tool_node in ("nlp_node", "rag_node", "risk_node", "image_node"):
        graph.add_edge(tool_node, "safety_gate_node")

    # After an answer the vitals are re-analysed and the red flags re-checked
    graph.add_edge("follow_up_question_node", "safety_gate_node")

    graph.add_edge("report_node", "verify_node")
    graph.add_conditional_edges(
        "verify_node",
        route_from_verify,
        {"report_node": "report_node", "human_validation_node": "human_validation_node"},
    )
    graph.add_conditional_edges(
        "human_validation_node",
        route_from_hitl,
        {"safety_gate_node": "safety_gate_node", "documentation_node": "documentation_node"},
    )
    graph.add_edge("documentation_node", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())
