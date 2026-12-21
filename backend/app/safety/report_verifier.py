"""Claim verification for the generated triage report.

Every statement in the report must come from one of three places:
1. the patient input,
2. a tool result,
3. a retrieved protocol.

The verifier is deterministic. It runs before the report reaches a clinician.
"""

from __future__ import annotations

import json
import re
from typing import Any

from app.services.clinical_terminology_service import extract_normalized_entities
from app.services.llm_service import llm_service

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")

# Diagnoses and high-risk terms that must never appear unless a tool or protocol states them
DIAGNOSIS_TERMS = (
    "pulmonary embolism",
    "myocardial infarction",
    "heart attack",
    "sepsis",
    "septic shock",
    "pneumonia",
    "pneumothorax",
    "aortic dissection",
    "stroke",
    "meningitis",
    "covid-19",
    "embolie pulmonaire",
    "infarctus",
    "septicémie",
)


def _norm(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def _is_supported(claim: str, sources: list[str]) -> bool:
    claim_norm = _norm(claim)
    if not claim_norm:
        return True
    for source in sources:
        source_norm = _norm(source)
        if not source_norm:
            continue
        if claim_norm == source_norm or claim_norm in source_norm or source_norm in claim_norm:
            return True
    return False


def _flatten(items: Any) -> list[str]:
    if not items:
        return []
    if isinstance(items, str):
        return [items]
    out: list[str] = []
    for item in items:
        if isinstance(item, str):
            out.append(item)
        elif isinstance(item, dict):
            out.extend(str(v) for v in item.values() if isinstance(v, (str, int, float)))
        elif isinstance(item, (list, tuple)):
            out.extend(str(v) for v in item if isinstance(v, (str, int, float)))
    return out


def _evidence(state: dict[str, Any]) -> dict[str, list[str]]:
    nlp = state.get("extracted_nlp") or {}
    vitals = state.get("vital_signs_analysis") or {}
    risk = state.get("risk_assessment") or {}
    esc = state.get("escalation_records") or []

    input_text = _flatten(
        [
            state.get("raw_patient_description"),
            state.get("raw_clinical_notes"),
            state.get("raw_medical_history"),
            state.get("reported_symptoms"),
        ]
    )

    symptoms = (
        _flatten(state.get("reported_symptoms"))
        + _flatten(nlp.get("symptoms"))
        + _flatten(vitals.get("abnormal_findings"))
        + input_text
    )

    observations = (
        _flatten(vitals.get("abnormal_findings"))
        + _flatten(vitals.get("trend_findings"))
        + _flatten(vitals.get("safety_alerts"))
        + _flatten(risk.get("supporting_evidence"))
    )

    warning_signs = (
        _flatten(nlp.get("warning_signs"))
        + _flatten(vitals.get("safety_alerts"))
        + _flatten(risk.get("critical_alerts"))
        + _flatten([record.get("alert_type") for record in esc])
        + _flatten([record.get("evidence") for record in esc])
    )

    protocols = (
        _flatten((state.get("retrieved_protocols") or {}).get("protocol_references"))
        + _flatten((state.get("retrieved_protocols") or {}).get("relevant_passages"))
    )

    image = state.get("image_analysis") or {}
    image_findings = _flatten(image.get("candidate_findings")) + _flatten(image.get("limitations"))

    missing = (
        _flatten(vitals.get("missing_measurements"))
        + _flatten(nlp.get("missing_information"))
        + ["Vital signs not provided"]
    )

    return {
        "symptoms": symptoms,
        "observations": observations,
        "warning_signs": warning_signs,
        "protocols": protocols,
        "image_findings": image_findings,
        "missing_information": missing,
    }


def pending_review_sources(state: dict[str, Any]) -> tuple[set[str], list[str]]:
    """Document IDs and passage text that come from unreviewed ingestions."""
    rag = state.get("retrieved_protocols") or {}
    pending_ids: set[str] = set()
    pending_passages: list[str] = []
    for doc in rag.get("retrieved_documents") or []:
        if isinstance(doc, dict) and str(doc.get("approval_status") or "") == "pending_review":
            doc_id = str(doc.get("document_id") or "").strip()
            if doc_id:
                pending_ids.add(doc_id)
            passage = str(doc.get("passage") or "").strip()
            if passage:
                pending_passages.append(passage)
    for passage in _flatten(rag.get("relevant_passages")):
        if "| pending_review]" in passage:
            pending_passages.append(passage)
            marker = passage.split(" v", 1)[0].lstrip("[").strip()
            if marker:
                pending_ids.add(marker)
    return pending_ids, pending_passages


def _cites_pending_review(claim: str, pending_ids: set[str], pending_passages: list[str]) -> bool:
    claim_norm = _norm(claim)
    if not claim_norm:
        return False
    for doc_id in pending_ids:
        doc_norm = _norm(doc_id)
        if doc_norm and (claim_norm.startswith(doc_norm) or doc_norm in claim_norm):
            return True
    return any(_norm(passage) in claim_norm for passage in pending_passages if _norm(passage))


def verify_report(*, report: dict[str, Any], state: dict[str, Any], require_structured_explanation: bool = False) -> dict[str, Any]:
    """Check each report statement against input, tool output or protocol evidence."""
    evidence = _evidence(state)
    pending_ids, pending_passages = pending_review_sources(state)
    unsupported: list[str] = []
    unreviewed: list[str] = []
    checked = 0

    field_map = {
        "symptoms": "symptoms",
        "clinical_observations": "observations",
        "warning_signs": "warning_signs",
        "supporting_protocols": "protocols",
        "image_findings_summary": "image_findings",
        "missing_information": "missing_information",
    }

    for field, evidence_key in field_map.items():
        for claim in report.get(field) or []:
            checked += 1
            supported = _is_supported(str(claim), evidence[evidence_key])
            if require_structured_explanation and field == "symptoms":
                active_symptoms = _flatten(state.get("reported_symptoms")) + _flatten(
                    (state.get("extracted_nlp") or {}).get("symptoms")
                )
                supported = any(_norm(claim) == _norm(symptom) for symptom in active_symptoms)
            if not supported:
                unsupported.append(f"{field}: {claim}")
            elif _cites_pending_review(str(claim), pending_ids, pending_passages):
                # Grounded in the passage, but not a reviewed protocol: flag it
                # as an unreviewed source and never treat it as approved evidence.
                unreviewed.append(f"{field}: {claim}")
                unsupported.append(
                    f"{field}: {claim} (unreviewed source: pending clinician review)"
                )

    # The bounded synthesis must not introduce clinical terms outside the verified findings
    allowed_text = " ".join(
        evidence["symptoms"]
        + evidence["observations"]
        + evidence["warning_signs"]
        + evidence["missing_information"]
        + evidence["protocols"]
        + evidence["image_findings"]
    )
    allowed_terms = {_norm(term) for term in allowed_text.split()}

    explanation = str(report.get("explanation") or "")
    if require_structured_explanation:
        expected = llm_service.deterministic_explanation(report)
        checked += 1
        if explanation != expected:
            unsupported.append("explanation: does not match the summary of verified report fields")
    elif explanation:
        entities, _ = extract_normalized_entities(explanation)
        for entity in entities:
            checked += 1
            term_words = _norm(entity.canonical_term).split()
            if not all(word in allowed_terms for word in term_words):
                unsupported.append(f"explanation: '{entity.canonical_term}' is not in the verified evidence")

        for number in NUMBER_RE.findall(explanation):
            checked += 1
            if number not in allowed_text:
                unsupported.append(f"explanation: value {number} is not in the verified evidence")

        explanation_lower = _norm(explanation)
        allowed_lower = _norm(allowed_text)
        for term in DIAGNOSIS_TERMS:
            if term in explanation_lower and term not in allowed_lower:
                checked += 1
                unsupported.append(f"explanation: '{term}' is not in the verified evidence")

    unsupported = list(dict.fromkeys(unsupported))
    unreviewed = list(dict.fromkeys(unreviewed))
    return {
        "supported": not unsupported,
        "claims_checked": checked,
        "unsupported": unsupported,
        "unreviewed_citations": unreviewed,
        "requires_review": bool(unreviewed),
        "retry_allowed": bool(unsupported),
        "source_counts": {
            "input_items": len(evidence["symptoms"]) - len(_flatten(state.get("reported_symptoms"))),
            "tool_items": len(evidence["observations"]) + len(evidence["warning_signs"]),
            "protocol_items": len(evidence["protocols"]),
        },
        "evidence_digest": json.dumps(
            {key: value[:20] for key, value in evidence.items()}, default=str
        ),
    }
