"""TOOL_01: Medical NLP Extractor."""

import re
from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import NLPExtractionOutput
from app.services.llm_service import llm_service


class MedicalNLPInput(BaseModel):
    patient_description: Optional[str] = Field(default=None, description="Patient narrative symptoms")
    clinical_notes: Optional[str] = Field(default=None, description="Triage nurse or clinician notes")
    medical_history: Optional[str] = Field(default=None, description="Stated past medical history")


# Curated clinical terminology dictionaries for deterministic baseline extraction
SYMPTOM_PATTERNS: list[tuple[str, str]] = [
    (r"\bchest pain\b|\bchest discomfort\b|\bchest tightness\b", "Chest pain"),
    (r"\bdifficulty breathing\b|\bshortness of breath\b|\bdyspnea\b|\bbreathless(?:ness)?\b", "Difficulty breathing"),
    (r"\bfever\b|\bchills\b|\bpyrexia\b", "Fever"),
    (r"\bcough\b", "Cough"),
    (r"\bdizziness\b|\blightheaded(?:ness)?\b|\bsyncope\b|\bfainting\b", "Dizziness"),
    (r"\bnausea\b|\bvomiting\b", "Nausea / Vomiting"),
    (r"\babdominal pain\b|\bstomach pain\b", "Abdominal pain"),
    (r"\bheadache\b", "Headache"),
    (r"\bconfusion\b|\baltered mental status\b", "Altered mental status"),
    (r"\bslurred speech\b", "Slurred speech"),
    (r"\bfacial droop\b", "Facial droop"),
    (r"\bsudden weakness\b|\bweakness\b", "Weakness"),
    (r"\bpalpitations\b", "Palpitations"),
    (r"\bsweating\b|\bdiaphoresis\b", "Diaphoresis"),
]

WARNING_SIGN_TERMS = {
    "Chest pain",
    "Difficulty breathing",
    "Altered mental status",
    "Slurred speech",
    "Facial droop",
    "Diaphoresis",
}

ANATOMY_KEYWORDS = [
    "chest",
    "thorax",
    "abdomen",
    "head",
    "left arm",
    "right arm",
    "neck",
    "jaw",
    "back",
    "lungs",
    "leg",
]

HISTORY_KEYWORDS = [
    "hypertension",
    "diabetes",
    "asthma",
    "copd",
    "coronary artery disease",
    "heart failure",
    "atrial fibrillation",
    "stroke",
    "kidney disease",
    "cancer",
]

NEGATION_PREFIXES = (r"no ", r"denies ", r"without ", r"negative for ", r"absent ")


def _is_negated(text_lower: str, match_start: int) -> bool:
    window = text_lower[max(0, match_start - 28) : match_start]
    return any(re.search(prefix + r"$", window) or prefix.strip() in window.split(",")[-1] for prefix in NEGATION_PREFIXES)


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
    full_lower = f"{combined} {history_text}".lower()

    symptoms: list[str] = []
    negated: list[str] = []
    warning_signs: list[str] = []

    combined_lower = combined.lower()
    for pattern, canonical in SYMPTOM_PATTERNS:
        for m in re.finditer(pattern, combined_lower):
            if _is_negated(combined_lower, m.start()):
                if canonical not in negated:
                    negated.append(canonical)
            else:
                if canonical not in symptoms:
                    symptoms.append(canonical)
                if canonical in WARNING_SIGN_TERMS and canonical not in warning_signs:
                    warning_signs.append(canonical)

    locations = [loc for loc in ANATOMY_KEYWORDS if re.search(rf"\b{re.escape(loc)}\b", full_lower)]
    history_items = [h.title() for h in HISTORY_KEYWORDS if re.search(rf"\b{re.escape(h)}\b", full_lower)]

    # Duration extraction (e.g., "for 2 hours", "since yesterday", "started 30 minutes ago")
    duration_match = re.search(
        r"\b(?:for|since|past)\s+\d+\s+(?:minute|minutes|hour|hours|day|days|week|weeks)\b"
        r"|\bstarted\s+\d+\s+(?:minute|minutes|hour|hours|day|days)\s+ago\b"
        r"|\bsince\s+(?:this morning|yesterday|last night)\b",
        combined_lower,
    )
    symptom_duration = duration_match.group(0) if duration_match else None

    # Medications and allergies simple pattern extraction
    medications: list[str] = []
    med_match = re.search(r"(?:takes|medications?:|on)\s+([a-z0-9,\s-]+?)(?:\.|$)", full_lower)
    if med_match:
        medications = [m.strip() for m in med_match.group(1).split(",") if m.strip() and len(m.strip()) < 40]

    allergies: list[str] = []
    allergy_match = re.search(r"allerg(?:y|ies|ic to):?\s+([a-z0-9,\s-]+?)(?:\.|$)", full_lower)
    if allergy_match:
        allergies = [a.strip() for a in allergy_match.group(1).split(",") if a.strip() and len(a.strip()) < 40]

    uncertainty_markers = [
        marker
        for marker in ("possible", "unsure", "uncertain", "maybe", "intermittent", "unclear")
        if re.search(rf"\b{marker}\b", combined_lower)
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

    confidence = 0.88 if symptoms else (0.5 if combined else 0.0)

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
        confidence=confidence,
        extraction_method="deterministic_clinical_nlp",
    )


async def run_medical_nlp_extractor(input_data: MedicalNLPInput) -> NLPExtractionOutput:
    """Execute TOOL_01 combining deterministic clinical patterns with optional LLM enrichment."""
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

    # Merge strictly validated LLM extractions without dropping deterministic findings
    merged_symptoms = list(dict.fromkeys(baseline.symptoms + llm_data.get("symptoms", [])))
    merged_negated = list(dict.fromkeys(baseline.negated_symptoms + llm_data.get("negated_symptoms", [])))
    merged_history = list(dict.fromkeys(baseline.medical_history + llm_data.get("medical_history", [])))
    merged_meds = list(dict.fromkeys(baseline.medications + llm_data.get("medications", [])))
    merged_allergies = list(dict.fromkeys(baseline.allergies + llm_data.get("allergies", [])))
    merged_locations = list(dict.fromkeys(baseline.anatomical_locations + llm_data.get("anatomical_locations", [])))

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
        confidence=0.92 if merged_symptoms else baseline.confidence,
        extraction_method="hybrid_llm_plus_rules",
    )


@tool("medical_nlp_extractor", args_schema=MedicalNLPInput)
async def medical_nlp_extractor_tool(
    patient_description: Optional[str] = None,
    clinical_notes: Optional[str] = None,
    medical_history: Optional[str] = None,
) -> dict:
    """Extract structured symptoms, negations, history, medications, allergies, and warning signs from clinical text."""
    result = await run_medical_nlp_extractor(
        MedicalNLPInput(
            patient_description=patient_description,
            clinical_notes=clinical_notes,
            medical_history=medical_history,
        )
    )
    return result.model_dump()
