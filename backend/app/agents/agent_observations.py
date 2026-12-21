"""Clinical observations and decision options handed to the orchestrator.

The orchestrator sees what the patient has, what is missing, what conflicts and
which protocols were found. It gets no patient name and no patient ID.
It also gets the list of actions it may take next.
"""

from __future__ import annotations

import re
from typing import Any

from app.config import settings

VITAL_LABELS = {
    "heart_rate": "Heart rate",
    "blood_pressure_systolic": "Blood pressure (systolic)",
    "blood_pressure_diastolic": "Blood pressure (diastolic)",
    "oxygen_saturation": "Oxygen saturation",
    "body_temperature": "Temperature",
    "respiratory_rate": "Respiratory rate",
}

CHEST_TERMS = ("chest pain", "chest tightness", "chest discomfort", "angina")
RESPIRATORY_TERMS = ("difficulty breathing", "shortness of breath", "dyspnea", "breathless")
FEVER_TERMS = ("fever", "chills", "pyrexia")

BP_RE = re.compile(r"(\d{2,3})\s*(?:/|over)\s*(\d{2,3})")
NUMBER_RE = re.compile(r"(\d+(?:\.\d+)?)")


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(i for i in items if isinstance(i, str) and i.strip()))


def _has_any(items: list[str], needles: tuple[str, ...]) -> bool:
    lowered = [i.lower() for i in items]
    return any(n in item for item in lowered for n in needles)


def documented_symptoms(state: dict[str, Any]) -> list[str]:
    nlp = state.get("extracted_nlp") or {}
    return _dedupe(list(state.get("reported_symptoms") or []) + list(nlp.get("symptoms") or []))


def build_triage_observations(state: dict[str, Any]) -> dict[str, Any]:
    """Build the clinical picture the agent is allowed to reason about."""
    nlp = state.get("extracted_nlp") or {}
    vitals = state.get("vital_signs_analysis") or {}
    risk = state.get("risk_assessment") or {}
    rag = state.get("retrieved_protocols") or {}
    safety_status = state.get("safety_status")

    validated = vitals.get("validated_measurements") or {}
    available_measurements = {
        VITAL_LABELS.get(key, key): value for key, value in validated.items() if value is not None
    }

    protocol_ids: list[str] = []
    protocol_titles: list[str] = []
    for ref in rag.get("protocol_references") or []:
        doc_id = str(ref).split(":")[0].strip()
        if doc_id and doc_id not in protocol_ids:
            protocol_ids.append(doc_id)
        title = str(ref).split(":", 1)[1].strip() if ":" in str(ref) else ""
        title = title.split("(v")[0].strip()
        if title and title not in protocol_titles:
            protocol_titles.append(title)

    image_refs = list(state.get("image_references") or [])
    image = state.get("image_analysis") or {}

    return {
        "symptoms": documented_symptoms(state),
        "negated_symptoms": _dedupe(list(nlp.get("negated_symptoms") or [])),
        "available_measurements": available_measurements,
        "vital_analysis_status": vitals.get("analysis_status"),
        "missing_measurements": _dedupe(list(vitals.get("missing_measurements") or [])),
        "abnormal_observations": _dedupe(list(vitals.get("abnormal_findings") or [])),
        "safety_alerts": _dedupe(list(vitals.get("safety_alerts") or [])),
        "warning_signs": _dedupe(list(state.get("warning_signs") or [])),
        "contradictions": _dedupe(list(state.get("conflicting_findings") or [])),
        "safety_status": safety_status.value if hasattr(safety_status, "value") else str(safety_status or "routine"),
        "critical_rules": _dedupe(list(risk.get("critical_alerts") or [])),
        "risk_band": risk.get("proposed_acuity_band"),
        "available_images": [
            {
                "image_type": ref.get("image_type", "X-ray"),
                "clinical_context": ref.get("clinical_context"),
            }
            for ref in image_refs
        ],
        "image_findings": _dedupe(list(image.get("candidate_findings") or [])),
        "protocol_ids": protocol_ids,
        "protocol_titles": protocol_titles,
        "tools_completed": _completed_tools(state),
        "questions_answered": [
            q.get("question", "") for q in (state.get("answered_questions") or []) if q.get("question")
        ],
        "evidence_note": (
            "Missing measurements are unknown values. They are never normal values."
        ),
    }


def _completed_tools(state: dict[str, Any]) -> list[str]:
    done: list[str] = []
    if state.get("extracted_nlp") is not None:
        done.append("medical_nlp_extractor")
    if state.get("vital_signs_analysis") is not None:
        done.append("vital_signs_analyzer (mandatory safety step)")
    if state.get("retrieved_protocols") is not None:
        done.append("medical_knowledge_retrieval")
    if state.get("risk_assessment") is not None:
        done.append("clinical_risk_assessment")
    if state.get("image_analysis") is not None:
        done.append("medical_image_analyzer")
    return done


def build_follow_up_questions(state: dict[str, Any]) -> list[dict[str, Any]]:
    """High-yield missing measurements the agent may ask a clinician to supply."""
    max_questions = int(state.get("max_follow_up_questions", 2) or 0)
    if int(state.get("questions_asked", 0) or 0) >= max_questions:
        return []

    symptoms = documented_symptoms(state)
    validated = (state.get("vital_signs_analysis") or {}).get("validated_measurements") or {}
    asked_ids = {q.get("id") for q in (state.get("answered_questions") or [])}
    pending_id = (state.get("pending_question") or {}).get("id")

    candidates: list[dict[str, Any]] = []

    if _has_any(symptoms, CHEST_TERMS) and "blood_pressure_systolic" not in validated:
        candidates.append(
            {
                "id": "bp_missing_with_chest_pain",
                "priority": 1,
                "question": "Blood pressure is not recorded. What is the patient's blood pressure?",
                "fields": ["blood_pressure_systolic", "blood_pressure_diastolic"],
                "reason": (
                    "Chest pain with an unknown blood pressure cannot be checked for hypotension "
                    "(systolic below 90 mmHg), and NEWS2 stays incomplete."
                ),
            }
        )

    if symptoms and "oxygen_saturation" not in validated:
        candidates.append(
            {
                "id": "spo2_missing_with_symptoms",
                "priority": 2,
                "question": "Oxygen saturation is not recorded. What is the SpO2 on room air?",
                "fields": ["oxygen_saturation"],
                "reason": (
                    "Hypoxaemia (SpO2 at or below 92%) is a red flag. Without SpO2 the red-flag "
                    "rule for low oxygen cannot run."
                ),
            }
        )

    if _has_any(symptoms, RESPIRATORY_TERMS) and "respiratory_rate" not in validated:
        candidates.append(
            {
                "id": "rr_missing_with_dyspnea",
                "priority": 3,
                "question": "Respiratory rate is not recorded. What is the respiratory rate per minute?",
                "fields": ["respiratory_rate"],
                "reason": "Respiratory distress needs a measured respiratory rate for NEWS2 and for the red-flag check.",
            }
        )

    if _has_any(symptoms, FEVER_TERMS) and "body_temperature" not in validated:
        candidates.append(
            {
                "id": "temp_missing_with_fever",
                "priority": 4,
                "question": "Temperature is not recorded. What is the measured body temperature in Celsius?",
                "fields": ["body_temperature"],
                "reason": "A reported fever needs a measured temperature to confirm it and to complete NEWS2.",
            }
        )

    candidates = [c for c in candidates if c["id"] not in asked_ids and c["id"] != pending_id]
    candidates.sort(key=lambda c: c["priority"])
    return candidates[:1]


def has_approved_protocol_evidence(rag: dict[str, Any] | None) -> bool:
    """True when retrieval returned evidence a clinician can rely on.

    A passage from a pending_review document does not count as protocol evidence.
    Empty retrieval keeps the old behaviour (retrieval ran, nothing was found).
    """
    if rag is None:
        return False
    documents = rag.get("retrieved_documents") or []
    if documents:
        return any(str(doc.get("approval_status") or "") != "pending_review" for doc in documents)
    passages = rag.get("relevant_passages") or []
    if passages:
        return any("| pending_review]" not in str(p) for p in passages)
    return True


def build_agent_options(state: dict[str, Any], observations: dict[str, Any]) -> dict[str, Any]:
    """List the actions and tools the agent may choose from on this turn."""
    has_text = bool(
        (state.get("raw_patient_description") or "").strip()
        or (state.get("raw_clinical_notes") or "").strip()
        or (state.get("raw_medical_history") or "").strip()
        or state.get("reported_symptoms")
    )
    has_context = bool(
        state.get("extracted_nlp")
        or state.get("vital_signs_analysis")
        or state.get("reported_symptoms")
    )

    tools: list[str] = []
    if has_text and state.get("extracted_nlp") is None:
        tools.append("medical_nlp_extractor")
    if has_context and state.get("retrieved_protocols") is None:
        tools.append("medical_knowledge_retrieval")
    if has_context and state.get("risk_assessment") is None:
        tools.append("clinical_risk_assessment")
    # Imaging is optional and never delays a critical escalation
    if (
        state.get("image_references")
        and state.get("image_analysis") is None
        and settings.enable_optional_imaging_tool
        and not state.get("escalation_triggered", False)
    ):
        tools.append("medical_image_analyzer")

    searches_used = int(state.get("rag_search_count", 0) or 0)
    can_refine_search = searches_used >= 1 and searches_used < 2 and state.get("retrieved_protocols") is not None

    questions = build_follow_up_questions(state)

    actions: list[str] = []
    if tools:
        actions.append("run_tool")
    if can_refine_search:
        actions.append("repeat_search")
    if questions:
        actions.append("ask_question")
    # The narrative holds the symptoms that drive the red-flag rules. Do not
    # offer a report before the narrative has been structured.
    narrative_present = bool(
        (state.get("raw_patient_description") or "").strip()
        or (state.get("raw_clinical_notes") or "").strip()
        or (state.get("raw_medical_history") or "").strip()
    )
    narrative_pending = narrative_present and state.get("extracted_nlp") is None
    # The report must carry protocol evidence and a risk score. The agent may
    # choose the order and skip optional tools, but not the evidence itself.
    evidence_ready = (
        has_approved_protocol_evidence(state.get("retrieved_protocols"))
        and state.get("risk_assessment") is not None
    )
    if not narrative_pending and (evidence_ready or not tools):
        actions.append("generate_report")

    return {
        "actions": actions,
        "tools": tools,
        "questions": questions,
        "searches_used": searches_used,
        "can_refine_search": can_refine_search,
        "default_query": default_search_query(state, observations),
    }


def default_search_query(state: dict[str, Any], observations: dict[str, Any]) -> str:
    symptoms = observations.get("symptoms") or []
    observations_text = list(observations.get("abnormal_observations") or [])
    if symptoms:
        base = f"Emergency triage protocol for {', '.join(symptoms)}"
    else:
        base = "General emergency triage assessment protocol"
    if observations_text:
        base = f"{base}. Observations: {', '.join(observations_text[:3])}"
    return base


def parse_follow_up_answer(
    *,
    fields: list[str],
    answer_text: str | None,
    supplied_vitals: dict[str, Any] | None,
) -> dict[str, float]:
    """Turn a clinician answer into validated numeric vital signs."""
    parsed: dict[str, float] = {}

    for key, value in (supplied_vitals or {}).items():
        if key in VITAL_LABELS and isinstance(value, (int, float)):
            parsed[key] = float(value)

    text = (answer_text or "").strip()
    if text:
        bp_match = BP_RE.search(text)
        if bp_match and "blood_pressure_systolic" in fields:
            parsed["blood_pressure_systolic"] = float(bp_match.group(1))
            parsed["blood_pressure_diastolic"] = float(bp_match.group(2))
        for field in fields:
            if field in parsed or field.startswith("blood_pressure"):
                continue
            number = NUMBER_RE.search(text)
            if number:
                parsed[field] = float(number.group(1))

    return parsed
