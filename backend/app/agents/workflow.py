"""LangGraph conditional workflow for EmergencyTriageAgent."""

from datetime import datetime, timezone
from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agents.agent_prompts import ORCHESTRATOR_SYSTEM_PROMPT
from app.agents.agent_state import TriageState
from app.config import settings
from app.models.triage import SafetyStatus, ToolExecutionRecord, ValidationStatus
from app.safety.audit import audit_sink
from app.safety.clinical_guardrails import evaluate_clinical_guardrails
from app.safety.data_validation import detect_clinical_contradictions
from app.services.llm_service import llm_service
from app.tools.escalation_tool import EscalationInput, run_clinical_escalation
from app.tools.medical_image_tool import MedicalImageInput, run_medical_image_analyzer
from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor
from app.tools.medical_rag_tool import MedicalRAGInput, run_medical_knowledge_retrieval
from app.tools.patient_record_tool import PatientRecordInput, run_patient_record_manager
from app.tools.report_generator_tool import ReportGeneratorInput, run_report_generator
from app.tools.risk_assessment_tool import RiskAssessmentInput, run_risk_assessment
from app.tools.vital_signs_tool import VitalSignsAnalyzerInput, run_vital_signs_analyzer


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _available_tools_for_state(state: TriageState) -> list[str]:
    """Compute which tools are eligible given current state (prevents duplicate calls & unnecessary work)."""
    tools: list[str] = []

    has_text = bool(
        (state.get("raw_patient_description") or "").strip()
        or (state.get("raw_clinical_notes") or "").strip()
        or (state.get("raw_medical_history") or "").strip()
        or state.get("reported_symptoms")
    )
    if has_text and state.get("extracted_nlp") is None:
        tools.append("medical_nlp_extractor")

    vitals = state.get("raw_vital_signs") or {}
    has_any_vital_field = len(vitals) > 0
    if has_any_vital_field and state.get("vital_signs_analysis") is None:
        tools.append("vital_signs_analyzer")

    has_clinical_context = bool(
        state.get("extracted_nlp")
        or state.get("vital_signs_analysis")
        or state.get("reported_symptoms")
    )
    if has_clinical_context and state.get("retrieved_protocols") is None:
        tools.append("medical_knowledge_retrieval")

    if has_clinical_context and state.get("risk_assessment") is None:
        tools.append("clinical_risk_assessment")

    # Optional imaging: never delay critical escalation; only run if image provided and enabled
    if (
        settings.enable_optional_imaging_tool
        and state.get("image_references")
        and state.get("image_analysis") is None
        and not state.get("escalation_triggered")
    ):
        tools.append("medical_image_analyzer")

    if not tools or state.get("iteration_count", 0) >= state.get("max_iterations", 12):
        tools.append("triage_report_generator")

    return tools


async def intake_node(state: TriageState) -> dict[str, Any]:
    """Step 1: Initialize encounter and optionally read prior patient record (TOOL_06)."""
    started = _utc_now()
    audit_sink.record(
        encounter_id=state["encounter_id"],
        patient_id=state["patient_id"],
        actor_id=state.get("submitted_by_role", "triage_nurse"),
        actor_role=state.get("submitted_by_role", "triage_nurse"),
        event_type="ENCOUNTER_INTAKE_STARTED",
        details={"source": state.get("source", "patient_intake_form")},
    )

    record_result: dict[str, Any] = {}
    errors: list[str] = []
    status: Literal["success", "failed"] = "success"
    err_msg = None

    try:
        record_result = await run_patient_record_manager(
            PatientRecordInput(
                patient_id=state["patient_id"],
                encounter_id=state["encounter_id"],
                operation="read",
            )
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
        input_summary={"patient_id": state["patient_id"], "operation": "read"},
        output_summary={"operation_status": record_result.get("operation_status", "failed")},
        error_message=err_msg,
    )

    return {
        "patient_record": record_result,
        "execution_plan": ["intake: initialized encounter and checked prior authorized records"],
        "tool_trace": [trace],
        "errors": errors,
    }


async def orchestrator_node(state: TriageState) -> dict[str, Any]:
    """Bounded LLM/planner orchestrator that picks the next specialized tool."""
    iteration = state.get("iteration_count", 0) + 1
    eligible = _available_tools_for_state(state)

    if iteration >= state.get("max_iterations", 12):
        return {
            "next_action": "triage_report_generator",
            "iteration_count": iteration,
            "execution_plan": [f"step {iteration}: max iterations reached -> generate report"],
        }

    # Summarize state concisely without exposing raw PII beyond encounter context
    summary = {
        "has_nlp": state.get("extracted_nlp") is not None,
        "has_vitals_analysis": state.get("vital_signs_analysis") is not None,
        "has_protocols": state.get("retrieved_protocols") is not None,
        "has_risk_assessment": state.get("risk_assessment") is not None,
        "has_images": bool(state.get("image_references")),
        "escalation_triggered": state.get("escalation_triggered", False),
        "errors_count": len(state.get("errors") or []),
    }

    decision = await llm_service.decide_next_action(
        system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
        state_summary=summary,
        available_tools=eligible,
    )
    chosen = decision["next_tool"]
    rationale = decision.get("rationale", "")

    return {
        "next_action": chosen,
        "iteration_count": iteration,
        "execution_plan": [f"step {iteration} ({decision.get('mode', 'planner')}): {chosen} — {rationale}"],
    }


async def nlp_node(state: TriageState) -> dict[str, Any]:
    """Step 2: Execute TOOL_01 Medical NLP Extractor."""
    started = _utc_now()
    # Combine narrative description with explicit reported_symptoms list if present
    desc = state.get("raw_patient_description") or ""
    if state.get("reported_symptoms"):
        joined = ", ".join(state["reported_symptoms"])
        desc = f"{desc}. Reported symptoms: {joined}".strip(". ")

    try:
        out = await run_medical_nlp_extractor(
            MedicalNLPInput(
                patient_description=desc or None,
                clinical_notes=state.get("raw_clinical_notes"),
                medical_history=state.get("raw_medical_history"),
            )
        )
        # Preserve explicitly submitted reported symptoms alongside extracted symptoms
        merged_symptoms = list(dict.fromkeys((state.get("reported_symptoms") or []) + out.symptoms))
        out_dict = out.model_dump()
        out_dict["symptoms"] = merged_symptoms
        completed = _utc_now()
        return {
            "extracted_nlp": out_dict,
            "warning_signs": out.warning_signs,
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_01",
                    tool_name="Medical NLP Extractor",
                    status="success",
                    started_at=started,
                    completed_at=completed,
                    input_summary={"has_description": bool(desc), "has_notes": bool(state.get("raw_clinical_notes"))},
                    output_summary={
                        "symptoms": merged_symptoms,
                        "warning_signs": out.warning_signs,
                        "terminology_codes": out.terminology_codes,
                        "normalized_entities_count": len(out.normalized_entities),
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


async def vitals_node(state: TriageState) -> dict[str, Any]:
    """Step 3: Execute TOOL_02 Vital Signs Analyzer."""
    started = _utc_now()
    raw_vitals = dict(state.get("raw_vital_signs") or {})
    if "age" not in raw_vitals or raw_vitals["age"] is None:
        raw_vitals["age"] = state.get("age")

    try:
        out = run_vital_signs_analyzer(VitalSignsAnalyzerInput(**raw_vitals))
        out_dict = out.model_dump()
        completed = _utc_now()

        # Cross-check NLP negations vs vital abnormalities
        nlp_negated = (state.get("extracted_nlp") or {}).get("negated_symptoms", [])
        nlp_reported = (state.get("extracted_nlp") or {}).get("symptoms", [])
        conflicts = detect_clinical_contradictions(
            reported_symptoms=nlp_reported,
            negated_symptoms=nlp_negated,
            vital_abnormalities=out.abnormal_findings,
        )

        return {
            "vital_signs_analysis": out_dict,
            "missing_information": out.missing_measurements,
            "warning_signs": out.safety_alerts,
            "conflicting_findings": conflicts,
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_02",
                    tool_name="Vital Signs Analyzer",
                    status="success" if out.analysis_status != "failed" else "failed",
                    started_at=started,
                    completed_at=completed,
                    input_summary=raw_vitals,
                    output_summary={
                        "abnormal_findings": out.abnormal_findings,
                        "missing_measurements": out.missing_measurements,
                        "invalid_measurements": out.invalid_measurements,
                        "validation_warnings": out.validation_warnings,
                        "unit_conversions": out.unit_conversions,
                        "age_group": out.age_group,
                        "threshold_source_version": out.threshold_source_version,
                        "requires_obstetric_review": out.requires_obstetric_review,
                        "news2_applicable": out.news2_applicable,
                        "news2_score": out.news2_score,
                        "news2_risk_band": out.news2_risk_band,
                        "news2_component_scores": out.news2_component_scores,
                        "trend_findings": out.trend_findings,
                    },
                )
            ],
        }
    except Exception as exc:
        completed = _utc_now()
        err = f"TOOL_02 Vital Signs Analyzer failed: {exc}"
        return {
            "vital_signs_analysis": {"analysis_status": "failed", "missing_measurements": [], "abnormal_findings": []},
            "errors": [err],
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_02",
                    tool_name="Vital Signs Analyzer",
                    status="failed",
                    started_at=started,
                    completed_at=completed,
                    input_summary=raw_vitals,
                    output_summary={},
                    error_message=err,
                )
            ],
        }


async def image_node(state: TriageState) -> dict[str, Any]:
    """Step 4: Execute optional TOOL_03 Medical Image Analyzer."""
    started = _utc_now()
    refs = state.get("image_references") or []
    if not refs:
        return {"image_analysis": {"analysis_status": "skipped", "limitations": ["No images provided."]}}

    first_ref = refs[0]
    try:
        out = run_medical_image_analyzer(
            MedicalImageInput(
                image_path=first_ref.get("image_path", ""),
                image_type=first_ref.get("image_type", "X-ray"),
                clinical_context=first_ref.get("clinical_context"),
            )
        )
        completed = _utc_now()
        return {
            "image_analysis": out.model_dump(),
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_03",
                    tool_name="Medical Image Analyzer",
                    status="skipped" if out.analysis_status == "skipped" else ("failed" if out.analysis_status == "failed" else "success"),
                    started_at=started,
                    completed_at=completed,
                    input_summary=first_ref,
                    output_summary={
                        "analysis_status": out.analysis_status,
                        "selected_pipeline": out.selected_pipeline,
                        "model_backend": out.model_backend,
                        "model_status": out.model_status.model_dump(),
                        "preprocessing_summary": out.preprocessing_summary,
                        "dicom_metadata": out.dicom_metadata,
                        "requires_radiologist_review": out.requires_radiologist_review,
                        "limitations": out.limitations,
                    },
                )
            ],
        }
    except Exception as exc:
        completed = _utc_now()
        err = f"TOOL_03 Medical Image Analyzer failed: {exc}"
        return {
            "image_analysis": {"analysis_status": "failed", "limitations": [err]},
            "errors": [err],
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_03",
                    tool_name="Medical Image Analyzer",
                    status="failed",
                    started_at=started,
                    completed_at=completed,
                    input_summary=first_ref,
                    output_summary={},
                    error_message=err,
                )
            ],
        }


async def rag_node(state: TriageState) -> dict[str, Any]:
    """Step 5: Execute TOOL_04 Medical Knowledge Retrieval."""
    started = _utc_now()
    symptoms = list(
        dict.fromkeys(
            (state.get("extracted_nlp") or {}).get("symptoms", [])
            + (state.get("reported_symptoms") or [])
        )
    )
    observations = list((state.get("vital_signs_analysis") or {}).get("abnormal_findings", []))
    question = (
        f"Emergency triage protocol for {', '.join(symptoms)}"
        if symptoms
        else "General emergency triage assessment protocol"
    )

    try:
        out = run_medical_knowledge_retrieval(
            MedicalRAGInput(
                clinical_question=question,
                symptoms=symptoms,
                observations=observations,
            )
        )
        completed = _utc_now()
        return {
            "retrieved_protocols": out.model_dump(),
            "tool_trace": [
                ToolExecutionRecord(
                    tool_id="TOOL_04",
                    tool_name="Medical Knowledge Retrieval",
                    status="success",
                    started_at=started,
                    completed_at=completed,
                    input_summary={"question": question, "symptoms": symptoms},
                    output_summary={
                        "protocol_references": out.protocol_references,
                        "confidence": out.retrieval_confidence,
                        "retrieval_method": out.retrieval_method,
                    },
                )
            ],
        }
    except Exception as exc:
        completed = _utc_now()
        err = f"TOOL_04 Medical Knowledge Retrieval failed: {exc}"
        return {
            "retrieved_protocols": {"protocol_references": [], "relevant_passages": []},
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
    """Step 6: Execute TOOL_05 Clinical Risk Assessment Engine."""
    started = _utc_now()
    symptoms = list(
        dict.fromkeys(
            (state.get("extracted_nlp") or {}).get("symptoms", [])
            + (state.get("reported_symptoms") or [])
        )
    )
    protocol_criteria = (state.get("retrieved_protocols") or {}).get("relevant_passages", [])

    try:
        out = run_risk_assessment(
            RiskAssessmentInput(
                symptoms=symptoms,
                vital_signs=state.get("raw_vital_signs") or {},
                vital_analysis=state.get("vital_signs_analysis"),
                patient_context={
                    "age": state.get("age"),
                    "warning_signs": state.get("warning_signs") or [],
                },
                protocol_criteria=protocol_criteria,
            )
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
                    input_summary={"symptoms": symptoms, "age": state.get("age")},
                    output_summary={
                        "critical_alerts": out.critical_alerts,
                        "proposed_acuity_band": out.proposed_acuity_band,
                        "news2_score": out.news2_score,
                        "news2_risk_band": out.news2_risk_band,
                        "qsofa_score": out.qsofa_score,
                        "risk_score": out.risk_score,
                        "model_status": out.model_status,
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


async def safety_gate_node(state: TriageState) -> dict[str, Any]:
    """Step 7a: Deterministic clinical guardrails checked after every analytical tool."""
    symptoms = list(
        dict.fromkeys(
            (state.get("extracted_nlp") or {}).get("symptoms", [])
            + (state.get("reported_symptoms") or [])
        )
    )
    eval_result = evaluate_clinical_guardrails(
        symptoms=symptoms,
        warning_signs=state.get("warning_signs") or [],
        vital_signs=state.get("raw_vital_signs") or {},
        vital_analysis=state.get("vital_signs_analysis"),
        age=state.get("age"),
    )

    # Preserve urgent status once triggered
    current_status = state.get("safety_status", SafetyStatus.ROUTINE)
    new_status = eval_result.safety_status
    if current_status == SafetyStatus.URGENT_HUMAN_ASSESSMENT_REQUIRED:
        new_status = SafetyStatus.URGENT_HUMAN_ASSESSMENT_REQUIRED

    return {
        "safety_status": new_status,
        "next_action": (
            "escalate"
            if (eval_result.should_escalate and not state.get("escalation_triggered", False))
            else "continue"
        ),
    }


async def escalation_node(state: TriageState) -> dict[str, Any]:
    """Step 7b: Immediate deterministic escalation via TOOL_08."""
    started = _utc_now()
    symptoms = list(
        dict.fromkeys(
            (state.get("extracted_nlp") or {}).get("symptoms", [])
            + (state.get("reported_symptoms") or [])
        )
    )
    eval_result = evaluate_clinical_guardrails(
        symptoms=symptoms,
        warning_signs=state.get("warning_signs") or [],
        vital_signs=state.get("raw_vital_signs") or {},
        vital_analysis=state.get("vital_signs_analysis"),
        age=state.get("age"),
    )

    out = run_clinical_escalation(
        EscalationInput(
            patient_id=state["patient_id"],
            encounter_id=state["encounter_id"],
            alert_type=eval_result.alert_type or "URGENT_CLINICAL_WARNING",
            severity="CRITICAL",
            evidence=eval_result.evidence,
            recipient_role="authorized_clinical_staff",
        )
    )
    completed = _utc_now()
    return {
        "escalation_triggered": True,
        "safety_status": SafetyStatus.URGENT_HUMAN_ASSESSMENT_REQUIRED,
        "escalation_records": [out.model_dump(mode="json")],
        "execution_plan": [f"ESCALATION: immediate alert {out.alert_id} ({out.alert_type}) dispatched"],
        "tool_trace": [
            ToolExecutionRecord(
                tool_id="TOOL_08",
                tool_name="Clinical Escalation and Notification Tool",
                status="success",
                started_at=started,
                completed_at=completed,
                input_summary={"alert_type": out.alert_type, "evidence": out.evidence},
                output_summary={"alert_id": out.alert_id, "notification_status": out.notification_status},
            )
        ],
    }


async def report_node(state: TriageState) -> dict[str, Any]:
    """Step 8: Generate explainable triage report via TOOL_07."""
    started = _utc_now()
    protocols = (state.get("retrieved_protocols") or {}).get("protocol_references", [])

    # Ensure missing_information also catches missing vitals if VitalSignsAnalyzer wasn't run
    missing_info = list(state.get("missing_information") or [])
    if state.get("vital_signs_analysis") is None:
        missing_info.append("Vital signs not provided")

    report = await run_report_generator(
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
            image_findings=state.get("image_analysis") or {},
            retrieved_protocols=protocols,
            risk_assessment=state.get("risk_assessment") or {},
            missing_information=missing_info,
            conflicting_findings=state.get("conflicting_findings") or [],
            safety_status=state.get("safety_status", SafetyStatus.ROUTINE),
            tool_failures=state.get("errors") or [],
        )
    )
    completed = _utc_now()
    report_dict = report.model_dump(mode="json")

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
                input_summary={"patient_id": state["patient_id"], "safety_status": report.safety_status.value},
                output_summary={"report_id": report.report_id, "validation_status": report.validation_status.value},
            )
        ],
    }


async def human_validation_node(state: TriageState) -> dict[str, Any]:
    """Step 9: Mandatory HITL interrupt pausing execution until clinician validates."""
    decision: dict[str, Any] = interrupt(
        {
            "encounter_id": state["encounter_id"],
            "patient_id": state["patient_id"],
            "triage_report": state.get("triage_report"),
            "safety_status": state.get("safety_status", SafetyStatus.ROUTINE).value,
            "available_actions": ["Approve", "Modify", "Reject", "Request_additional_information"],
        }
    )

    action = decision.get("action")
    audit_sink.record(
        encounter_id=state["encounter_id"],
        patient_id=state["patient_id"],
        actor_id=decision.get("reviewer_id", "unknown_clinician"),
        actor_role=decision.get("reviewer_role", "emergency_physician"),
        event_type=f"HUMAN_VALIDATION_{str(action).upper()}",
        details=decision,
    )

    if action == "Request_additional_information":
        # Merge clinician-supplied data and reset derived analyses for re-evaluation
        updated_vitals = dict(state.get("raw_vital_signs") or {})
        if decision.get("additional_vital_signs"):
            updated_vitals.update(decision["additional_vital_signs"])
        extra_notes = decision.get("additional_notes")
        combined_notes = state.get("raw_clinical_notes") or ""
        if extra_notes:
            combined_notes = f"{combined_notes}\n[Clinician Addendum]: {extra_notes}".strip()

        return {
            "raw_vital_signs": updated_vitals,
            "raw_clinical_notes": combined_notes or None,
            "vital_signs_analysis": None,
            "risk_assessment": None,
            "triage_report": None,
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
    """Step 10: Persist validated encounter & audit record via TOOL_06."""
    started = _utc_now()
    decision = state.get("human_decision") or {}
    trace_serialized = [t.model_dump(mode="json") for t in (state.get("tool_trace") or [])]

    try:
        res = await run_patient_record_manager(
            PatientRecordInput(
                patient_id=state["patient_id"],
                encounter_id=state["encounter_id"],
                operation="write",
                actor_id=decision.get("reviewer_id", "EmergencyTriageAgent"),
                actor_role=decision.get("reviewer_role", "emergency_physician"),
                payload={
                    "intake_data": {
                        "patient_id": state["patient_id"],
                        "age": state.get("age"),
                        "sex": state.get("sex"),
                        "reported_symptoms": state.get("reported_symptoms"),
                        "raw_vital_signs": state.get("raw_vital_signs"),
                    },
                    "report_data": state.get("triage_report"),
                    "tool_trace": trace_serialized,
                    "safety_status": state.get("safety_status", SafetyStatus.ROUTINE).value,
                    "validation_status": state.get("validation_status", ValidationStatus.PENDING_HUMAN_REVIEW).value,
                    "human_decision": decision,
                },
            )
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
                    input_summary={"operation": "write", "encounter_id": state["encounter_id"]},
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


def route_from_orchestrator(
    state: TriageState,
) -> Literal[
    "nlp_node",
    "vitals_node",
    "image_node",
    "rag_node",
    "risk_node",
    "report_node",
]:
    mapping = {
        "medical_nlp_extractor": "nlp_node",
        "vital_signs_analyzer": "vitals_node",
        "medical_image_analyzer": "image_node",
        "medical_knowledge_retrieval": "rag_node",
        "clinical_risk_assessment": "risk_node",
        "triage_report_generator": "report_node",
    }
    return mapping.get(state.get("next_action") or "", "report_node")


def route_from_safety_gate(state: TriageState) -> Literal["escalation_node", "orchestrator_node"]:
    if state.get("next_action") == "escalate":
        return "escalation_node"
    return "orchestrator_node"


def route_from_hitl(state: TriageState) -> Literal["orchestrator_node", "documentation_node"]:
    if state.get("validation_status") == ValidationStatus.ADDITIONAL_INFO_REQUESTED:
        return "orchestrator_node"
    return "documentation_node"


def build_triage_graph(checkpointer: Any = None):
    """Compile the single-orchestrator EmergencyTriageAgent LangGraph workflow."""
    graph = StateGraph(TriageState)

    graph.add_node("intake_node", intake_node)
    graph.add_node("orchestrator_node", orchestrator_node)
    graph.add_node("nlp_node", nlp_node)
    graph.add_node("vitals_node", vitals_node)
    graph.add_node("image_node", image_node)
    graph.add_node("rag_node", rag_node)
    graph.add_node("risk_node", risk_node)
    graph.add_node("safety_gate_node", safety_gate_node)
    graph.add_node("escalation_node", escalation_node)
    graph.add_node("report_node", report_node)
    graph.add_node("human_validation_node", human_validation_node)
    graph.add_node("documentation_node", documentation_node)

    graph.add_edge(START, "intake_node")
    graph.add_edge("intake_node", "orchestrator_node")

    graph.add_conditional_edges(
        "orchestrator_node",
        route_from_orchestrator,
        {
            "nlp_node": "nlp_node",
            "vitals_node": "vitals_node",
            "image_node": "image_node",
            "rag_node": "rag_node",
            "risk_node": "risk_node",
            "report_node": "report_node",
        },
    )

    for tool_node in ("nlp_node", "vitals_node", "image_node", "rag_node", "risk_node"):
        graph.add_edge(tool_node, "safety_gate_node")

    graph.add_conditional_edges(
        "safety_gate_node",
        route_from_safety_gate,
        {
            "escalation_node": "escalation_node",
            "orchestrator_node": "orchestrator_node",
        },
    )
    graph.add_edge("escalation_node", "orchestrator_node")

    graph.add_edge("report_node", "human_validation_node")
    graph.add_conditional_edges(
        "human_validation_node",
        route_from_hitl,
        {
            "orchestrator_node": "orchestrator_node",
            "documentation_node": "documentation_node",
        },
    )
    graph.add_edge("documentation_node", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())
