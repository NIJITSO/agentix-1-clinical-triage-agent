"""TOOL_01: Medical NLP Extractor (EN/FR Clinical NER, Negation, Temporal, SNOMED/ICD-10/RxNorm, Confidence Review)."""

import re
from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import ModelExecutionStatus, NLPExtractionOutput, NormalizedClinicalEntity
from app.services.clinical_bert_service import clinical_bert_service
from app.services.clinical_terminology_service import (
    extract_normalized_entities,
    normalize_llm_term,
    summarize_terminology_codes,
)
from app.services.llm_service import llm_service


class MedicalNLPInput(BaseModel):
    patient_description: Optional[str] = Field(default=None, description="Patient narrative symptoms")
    clinical_notes: Optional[str] = Field(default=None, description="Triage nurse or clinician notes")
    medical_history: Optional[str] = Field(default=None, description="Stated past medical history")


def _looks_french(text: str) -> bool:
    lower = text.lower()
    french_markers = ("j'ai", "douleur", "fièvre", "depuis", "pas de", "antécédents", "toux", "respirer", "je n'ai")
    return sum(1 for m in french_markers if m in lower) >= 2


def _compute_confidence_and_review(
    *,
    entities: list[NormalizedClinicalEntity],
    uncertainty_markers: list[str],
    has_text: bool,
    model_disagreement: bool = False,
    clinical_bert_threshold: float = 0.75,
) -> tuple[float, bool, list[str]]:
    if not has_text:
        return 0.0, False, []
    if not entities:
        return 0.42, True, ["No structured clinical entities recognized in provided narrative"]

    avg_conf = sum(e.confidence for e in entities) / len(entities)
    reasons: list[str] = []

    uncertain_ents = [e.canonical_term for e in entities if e.uncertain]
    if uncertain_ents or uncertainty_markers:
        reasons.append(
            f"Uncertain clinical phrasing or negation scope ({', '.join(dict.fromkeys(uncertain_ents + uncertainty_markers))})"
        )

    unknown_temporal = [
        e.canonical_term for e in entities if e.entity_type == "SYMPTOM" and e.temporal_status == "unknown"
    ]
    if unknown_temporal:
        reasons.append(f"Ambiguous temporal status for symptom(s): {', '.join(unknown_temporal)}")

    unmapped = [e.surface_text for e in entities if e.terminology_system == "UNMAPPED"]
    if unmapped:
        reasons.append(f"Unmapped terminology expressions requiring review ({', '.join(unmapped)})")

    if model_disagreement:
        reasons.append("Rule-based and neural/LLM entity extractions disagreed; verify merged output")

    if avg_conf < clinical_bert_threshold and not reasons:
        reasons.append(f"Extraction confidence below threshold ({avg_conf:.2f} < {clinical_bert_threshold:.2f})")

    return round(avg_conf, 4), bool(reasons), reasons


def _extract_rule_based(
    *,
    patient_description: Optional[str],
    clinical_notes: Optional[str],
    medical_history: Optional[str],
) -> NLPExtractionOutput:
    combined = " ".join(
        part.strip() for part in [patient_description or "", clinical_notes or ""] if part and part.strip()
    )
    history_text = (medical_history or "").strip()
    full_text = " ".join(part for part in [combined, history_text] if part).strip()
    combined_lower = combined.lower()

    entities, warning_signs_set = extract_normalized_entities(full_text)

    if history_text and not combined:
        for ent in entities:
            ent.temporal_status = "historical"

    symptoms = list(
        dict.fromkeys(
            e.preferred_display or e.canonical_term
            for e in entities
            if e.entity_type == "SYMPTOM"
            and not e.negated
            and e.temporal_status in ("current", "unknown")
        )
    )
    negated = list(
        dict.fromkeys(
            e.canonical_term
            for e in entities
            if e.entity_type in ("SYMPTOM", "CONDITION") and e.negated
        )
    )
    resolved = list(
        dict.fromkeys(
            e.canonical_term
            for e in entities
            if e.entity_type == "SYMPTOM" and not e.negated and e.temporal_status == "resolved"
        )
    )
    recurrent = list(
        dict.fromkeys(
            e.canonical_term for e in entities if e.entity_type == "SYMPTOM" and e.recurrent
        )
    )
    locations = list(
        dict.fromkeys(e.canonical_term for e in entities if e.entity_type == "ANATOMY")
    )
    history_items = list(
        dict.fromkeys(
            e.canonical_term
            for e in entities
            if (e.entity_type == "CONDITION" and not e.negated)
            or (e.entity_type == "SYMPTOM" and not e.negated and e.temporal_status == "historical")
        )
    )
    medications = list(
        dict.fromkeys(e.canonical_term for e in entities if e.entity_type == "MEDICATION")
    )
    allergies = list(
        dict.fromkeys(e.canonical_term for e in entities if e.entity_type == "ALLERGY")
    )
    warning_signs = list(dict.fromkeys(s for s in symptoms if s in warning_signs_set))

    # Duration & onset extraction (EN + FR)
    duration_match = re.search(
        r"\b(?:for|since|past|depuis|pendant)\s+(?:\d+|two|three|four|five|six|deux|trois)\s+"
        r"(?:minute|minutes|hour|hours|heure|heures|day|days|jour|jours|week|weeks|semaine|semaines)\b",
        combined_lower,
    )
    symptom_duration = duration_match.group(0) if duration_match else None

    onset_match = re.search(
        r"\bstarted\s+(?:\d+\s+(?:minute|minutes|hour|hours|day|days)\s+ago|suddenly|gradually)\b"
        r"|\b(?:since|depuis)\s+(?:this morning|yesterday|last night|ce matin|hier|cette nuit)\b"
        r"|\b(?:sudden|acute)\s+onset\b",
        combined_lower,
    )
    symptom_onset = onset_match.group(0) if onset_match else None

    # Fallback free-text medication / allergy list extraction for unmapped items
    med_match = re.search(r"(?:takes|medications?:|on|prend|traitement:?)\s+([a-z0-9,\s-]+?)(?:\.|$)", full_text.lower())
    if med_match:
        for item in med_match.group(1).split(","):
            cleaned = item.strip()
            if cleaned and len(cleaned) < 40 and cleaned not in medications:
                medications.append(cleaned)
                ent = normalize_llm_term(cleaned, "MEDICATION")
                entities.append(ent)

    allergy_match = re.search(r"allerg(?:y|ies|ic to|ique [àa]):?\s+([a-z0-9,\s-]+?)(?:\.|$)", full_text.lower())
    if allergy_match:
        for item in allergy_match.group(1).split(","):
            cleaned = item.strip()
            if cleaned and len(cleaned) < 40 and cleaned not in allergies:
                allergies.append(cleaned)
                ent = normalize_llm_term(cleaned, "ALLERGY")
                entities.append(ent)

    uncertainty_markers = [
        marker
        for marker in (
            "possible",
            "unsure",
            "uncertain",
            "maybe",
            "unclear",
            "cannot be ruled out",
            "peut-être",
            "probable",
        )
        if re.search(rf"\b{re.escape(marker)}\b", combined_lower)
    ]

    missing_info: list[str] = []
    if not symptom_duration and not symptom_onset and symptoms:
        missing_info.append("Symptom onset / duration")
    if not allergies:
        missing_info.append("Allergy status")
    if not medications:
        missing_info.append("Current medications")
    if not history_items and not history_text:
        missing_info.append("Past medical history")

    confidence, requires_review, review_reasons = _compute_confidence_and_review(
        entities=entities,
        uncertainty_markers=uncertainty_markers,
        has_text=bool(full_text),
    )

    return NLPExtractionOutput(
        symptoms=symptoms,
        negated_symptoms=negated,
        resolved_symptoms=resolved,
        recurrent_symptoms=recurrent,
        anatomical_locations=locations,
        medical_history=history_items,
        medications=medications,
        allergies=allergies,
        symptom_onset=symptom_onset,
        symptom_duration=symptom_duration,
        warning_signs=warning_signs,
        missing_information=missing_info,
        uncertainty_markers=uncertainty_markers,
        normalized_entities=entities,
        terminology_codes=summarize_terminology_codes(entities),
        confidence=confidence,
        requires_human_review=requires_review,
        review_reasons=review_reasons,
        extraction_method="clinical_ner_terminology_v2",
    )


async def run_medical_nlp_extractor(input_data: MedicalNLPInput) -> NLPExtractionOutput:
    """Execute TOOL_01 combining Clinical NER, negation/temporal detection, terminology normalization, and optional BioClinicalBERT/LLM."""
    baseline = _extract_rule_based(
        patient_description=input_data.patient_description,
        clinical_notes=input_data.clinical_notes,
        medical_history=input_data.medical_history,
    )

    combined_text = " ".join(
        part.strip()
        for part in [
            input_data.patient_description or "",
            input_data.clinical_notes or "",
            input_data.medical_history or "",
        ]
        if part and part.strip()
    )
    is_fr = _looks_french(combined_text)
    bert_entities, bert_status = clinical_bert_service.extract_entities(combined_text, is_french=is_fr)

    llm_data = await llm_service.extract_clinical_entities(
        patient_description=input_data.patient_description,
        clinical_notes=input_data.clinical_notes,
        medical_history=input_data.medical_history,
    )
    if not llm_data and not bert_entities:
        baseline.model_status = bert_status
        return baseline

    merged_entities: list[NormalizedClinicalEntity] = list(baseline.normalized_entities)
    current_narrative = " ".join((input_data.patient_description or "", input_data.clinical_notes or "")).casefold()
    existing_keys = {(e.canonical_term.lower(), e.entity_type, e.negated) for e in merged_entities}
    negated_or_past_terms = {
        e.canonical_term.lower()
        for e in merged_entities
        if e.negated or e.temporal_status in ("historical", "resolved")
    }
    model_disagreement = False

    def _merge_list(
        base_items: list[str],
        extra_items: list[str],
        entity_type: str,
        negated: bool = False,
        temporal_status: str = "unknown",
        model_score: Optional[float] = None,
        span_only_model: bool = False,
    ) -> list[str]:
        nonlocal model_disagreement
        result = list(base_items)
        for raw_item in extra_items:
            if not isinstance(raw_item, str) or not raw_item.strip():
                continue
            norm = normalize_llm_term(raw_item, entity_type, negated=negated)  # type: ignore[arg-type]
            norm.temporal_status = temporal_status  # type: ignore[assignment]
            if model_score is not None:
                norm.confidence = round(float(model_score), 4)

            canon_lower = norm.canonical_term.lower()
            # Never overwrite deterministic negation or historical/resolved temporal status
            if not negated and canon_lower in negated_or_past_terms:
                if not span_only_model:
                    model_disagreement = True
                continue

            opp_key = (canon_lower, norm.entity_type, not norm.negated)
            if opp_key in existing_keys:
                if not span_only_model:
                    model_disagreement = True
                continue

            key = (canon_lower, norm.entity_type, norm.negated)
            if not negated and entity_type == "SYMPTOM" and key in existing_keys:
                # Keep the source wording already established for this concept.
                continue
            if not negated and entity_type == "SYMPTOM" and not re.search(
                rf"(?<!\w){re.escape(raw_item.strip().casefold())}(?!\w)", current_narrative
            ):
                model_disagreement = True
                continue
            if norm.canonical_term not in result:
                result.append(norm.canonical_term)
            if key not in existing_keys:
                existing_keys.add(key)
                merged_entities.append(norm)
        return result

    llm_data = llm_data or {}
    merged_symptoms = _merge_list(baseline.symptoms, llm_data.get("symptoms", []), "SYMPTOM", temporal_status="current")
    merged_negated = _merge_list(baseline.negated_symptoms, llm_data.get("negated_symptoms", []), "SYMPTOM", negated=True)
    merged_history = _merge_list(
        baseline.medical_history,
        llm_data.get("medical_history", []),
        "CONDITION",
        temporal_status="historical",
    )
    merged_meds = _merge_list(baseline.medications, llm_data.get("medications", []), "MEDICATION")
    merged_allergies = _merge_list(baseline.allergies, llm_data.get("allergies", []), "ALLERGY")
    merged_locations = _merge_list(baseline.anatomical_locations, llm_data.get("anatomical_locations", []), "ANATOMY")
    merged_tests: list[str] = []

    for b_ent in bert_entities:
        grp = str(b_ent.get("entity_group", "")).upper()
        word = str(b_ent.get("word", "")).strip()
        score = float(b_ent.get("score", 0.7))
        if not word:
            continue
        if "TREAT" in grp or "DRUG" in grp:
            merged_meds = _merge_list(merged_meds, [word], "MEDICATION", model_score=score, span_only_model=True)
        elif "TEST" in grp:
            if word not in merged_tests:
                merged_tests.append(word)
        else:
            merged_symptoms = _merge_list(
                merged_symptoms, [word], "SYMPTOM", model_score=score, span_only_model=True
            )

    uncertainty_markers = list(
        dict.fromkeys(baseline.uncertainty_markers + llm_data.get("uncertainty_markers", []))
    )
    confidence, requires_review, review_reasons = _compute_confidence_and_review(
        entities=merged_entities,
        uncertainty_markers=uncertainty_markers,
        has_text=bool(combined_text),
        model_disagreement=model_disagreement,
    )

    method = "bioclinicalbert_hybrid_ner" if bert_entities else "hybrid_llm_ner_plus_terminology"

    return NLPExtractionOutput(
        symptoms=merged_symptoms,
        negated_symptoms=merged_negated,
        resolved_symptoms=baseline.resolved_symptoms,
        recurrent_symptoms=baseline.recurrent_symptoms,
        anatomical_locations=merged_locations,
        medical_history=merged_history,
        medications=merged_meds,
        allergies=merged_allergies,
        tests=merged_tests,
        symptom_onset=baseline.symptom_onset,
        symptom_duration=baseline.symptom_duration or llm_data.get("symptom_duration"),
        warning_signs=baseline.warning_signs,
        missing_information=baseline.missing_information,
        uncertainty_markers=uncertainty_markers,
        normalized_entities=merged_entities,
        terminology_codes=summarize_terminology_codes(merged_entities),
        confidence=confidence,
        requires_human_review=requires_review,
        review_reasons=review_reasons,
        model_status=bert_status,
        extraction_method=method,
    )


@tool("medical_nlp_extractor", args_schema=MedicalNLPInput)
async def medical_nlp_extractor_tool(
    patient_description: Optional[str] = None,
    clinical_notes: Optional[str] = None,
    medical_history: Optional[str] = None,
) -> dict:
    """Extract structured symptoms, negations, temporal status, medications, allergies, confidence flags, and SNOMED-CT/ICD-10/RxNorm codes."""
    result = await run_medical_nlp_extractor(
        MedicalNLPInput(
            patient_description=patient_description,
            clinical_notes=clinical_notes,
            medical_history=medical_history,
        )
    )
    return result.model_dump()
