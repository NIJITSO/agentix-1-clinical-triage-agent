"""TOOL_01: Medical NLP Extractor with Clinical NER & Terminology Normalization."""

import re
from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import NLPExtractionOutput, NormalizedClinicalEntity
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

    symptoms = list(
        dict.fromkeys(
            e.canonical_term for e in entities if e.entity_type == "SYMPTOM" and not e.negated
        )
    )
    negated = list(
        dict.fromkeys(
            e.canonical_term for e in entities if e.entity_type == "SYMPTOM" and e.negated
        )
    )
    locations = list(
        dict.fromkeys(e.canonical_term for e in entities if e.entity_type == "ANATOMY")
    )
    history_items = list(
        dict.fromkeys(
            e.canonical_term for e in entities if e.entity_type == "CONDITION" and not e.negated
        )
    )
    medications = list(
        dict.fromkeys(e.canonical_term for e in entities if e.entity_type == "MEDICATION")
    )
    allergies = list(
        dict.fromkeys(e.canonical_term for e in entities if e.entity_type == "ALLERGY")
    )
    warning_signs = list(dict.fromkeys(s for s in symptoms if s in warning_signs_set))

    # Duration extraction (EN + FR)
    duration_match = re.search(
        r"\b(?:for|since|past|depuis|pendant)\s+\d+\s+(?:minute|minutes|hour|hours|heure|heures|day|days|jour|jours|week|weeks|semaine|semaines)\b"
        r"|\bstarted\s+\d+\s+(?:minute|minutes|hour|hours|day|days)\s+ago\b"
        r"|\b(?:since|depuis)\s+(?:this morning|yesterday|last night|ce matin|hier|cette nuit)\b",
        combined_lower,
    )
    symptom_duration = duration_match.group(0) if duration_match else None

    # Fallback free-text medication / allergy list extraction for unmapped items
    med_match = re.search(r"(?:takes|medications?:|on|prend|traitement:?)\s+([a-z0-9,\s-]+?)(?:\.|$)", full_text.lower())
    if med_match:
        for item in med_match.group(1).split(","):
            cleaned = item.strip()
            if cleaned and len(cleaned) < 40 and cleaned not in medications:
                medications.append(cleaned)
                entities.append(normalize_llm_term(cleaned, "MEDICATION"))

    allergy_match = re.search(r"allerg(?:y|ies|ic to|ique [àa]):?\s+([a-z0-9,\s-]+?)(?:\.|$)", full_text.lower())
    if allergy_match:
        for item in allergy_match.group(1).split(","):
            cleaned = item.strip()
            if cleaned and len(cleaned) < 40 and cleaned not in allergies:
                allergies.append(cleaned)
                entities.append(normalize_llm_term(cleaned, "ALLERGY"))

    uncertainty_markers = [
        marker
        for marker in (
            "possible",
            "unsure",
            "uncertain",
            "maybe",
            "intermittent",
            "unclear",
            "peut-être",
            "probable",
        )
        if re.search(rf"\b{re.escape(marker)}\b", combined_lower)
    ]

    missing_info: list[str] = []
    if not symptom_duration and symptoms:
        missing_info.append("Symptom onset / duration")
    if not allergies:
        missing_info.append("Allergy status")
    if not medications:
        missing_info.append("Current medications")
    if not history_items and not history_text:
        missing_info.append("Past medical history")

    terminology_codes = summarize_terminology_codes(entities)
    confidence = 0.9 if symptoms else (0.5 if combined else 0.0)

    return NLPExtractionOutput(
        symptoms=symptoms,
        negated_symptoms=negated,
        anatomical_locations=locations,
        medical_history=history_items,
        medications=medications,
        allergies=allergies,
        symptom_duration=symptom_duration,
        warning_signs=warning_signs,
        missing_information=missing_info,
        uncertainty_markers=uncertainty_markers,
        normalized_entities=entities,
        terminology_codes=terminology_codes,
        confidence=confidence,
        extraction_method="clinical_ner_terminology_v1",
    )


async def run_medical_nlp_extractor(input_data: MedicalNLPInput) -> NLPExtractionOutput:
    """Execute TOOL_01 combining bilingual Clinical NER + terminology normalization with optional LLM NER."""
    baseline = _extract_rule_based(
        patient_description=input_data.patient_description,
        clinical_notes=input_data.clinical_notes,
        medical_history=input_data.medical_history,
    )

    llm_data = await llm_service.extract_clinical_entities(
        patient_description=input_data.patient_description,
        clinical_notes=input_data.clinical_notes,
        medical_history=input_data.medical_history,
    )
    if not llm_data:
        return baseline

    merged_entities: list[NormalizedClinicalEntity] = list(baseline.normalized_entities)
    existing_keys = {(e.canonical_term.lower(), e.entity_type, e.negated) for e in merged_entities}

    def _merge_list(
        base_items: list[str],
        llm_items: list[str],
        entity_type: str,
        negated: bool = False,
    ) -> list[str]:
        result = list(base_items)
        for raw_item in llm_items:
            if not isinstance(raw_item, str) or not raw_item.strip():
                continue
            norm = normalize_llm_term(raw_item, entity_type, negated=negated)  # type: ignore[arg-type]
            if norm.canonical_term not in result:
                result.append(norm.canonical_term)
            key = (norm.canonical_term.lower(), norm.entity_type, norm.negated)
            if key not in existing_keys:
                existing_keys.add(key)
                merged_entities.append(norm)
        return result

    merged_symptoms = _merge_list(baseline.symptoms, llm_data.get("symptoms", []), "SYMPTOM")
    merged_negated = _merge_list(baseline.negated_symptoms, llm_data.get("negated_symptoms", []), "SYMPTOM", negated=True)
    merged_history = _merge_list(baseline.medical_history, llm_data.get("medical_history", []), "CONDITION")
    merged_meds = _merge_list(baseline.medications, llm_data.get("medications", []), "MEDICATION")
    merged_allergies = _merge_list(baseline.allergies, llm_data.get("allergies", []), "ALLERGY")
    merged_locations = _merge_list(baseline.anatomical_locations, llm_data.get("anatomical_locations", []), "ANATOMY")

    return NLPExtractionOutput(
        symptoms=merged_symptoms,
        negated_symptoms=merged_negated,
        anatomical_locations=merged_locations,
        medical_history=merged_history,
        medications=merged_meds,
        allergies=merged_allergies,
        symptom_duration=baseline.symptom_duration or llm_data.get("symptom_duration"),
        warning_signs=baseline.warning_signs,
        missing_information=baseline.missing_information,
        uncertainty_markers=list(
            dict.fromkeys(baseline.uncertainty_markers + llm_data.get("uncertainty_markers", []))
        ),
        normalized_entities=merged_entities,
        terminology_codes=summarize_terminology_codes(merged_entities),
        confidence=0.94 if merged_symptoms else baseline.confidence,
        extraction_method="hybrid_llm_ner_plus_terminology",
    )


@tool("medical_nlp_extractor", args_schema=MedicalNLPInput)
async def medical_nlp_extractor_tool(
    patient_description: Optional[str] = None,
    clinical_notes: Optional[str] = None,
    medical_history: Optional[str] = None,
) -> dict:
    """Extract structured symptoms, negations, history, medications, allergies, and standard SNOMED-CT/ICD-10/RxNorm codes."""
    result = await run_medical_nlp_extractor(
        MedicalNLPInput(
            patient_description=patient_description,
            clinical_notes=clinical_notes,
            medical_history=medical_history,
        )
    )
    return result.model_dump()
