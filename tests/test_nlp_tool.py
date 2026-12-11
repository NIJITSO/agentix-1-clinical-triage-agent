"""Unit tests for TOOL_01: Medical NLP Extractor (Clinical NER & Terminology Normalization)."""

import pytest

from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor


@pytest.mark.asyncio
async def test_nlp_extracts_symptoms_duration_history_negations_and_codes():
    result = await run_medical_nlp_extractor(
        MedicalNLPInput(
            patient_description=(
                "58-year-old with chest pain and shortness of breath for 2 hours. "
                "Denies fever, no abdominal pain."
            ),
            clinical_notes="Patient takes aspirin, lisinopril. Allergy: penicillin.",
            medical_history="History of hypertension and diabetes.",
        )
    )

    assert "Chest pain" in result.symptoms
    assert "Difficulty breathing" in result.symptoms
    assert "Fever" in result.negated_symptoms
    assert "Abdominal pain" in result.negated_symptoms
    assert result.symptom_duration == "for 2 hours"
    assert "Hypertension" in result.medical_history
    assert "Diabetes" in result.medical_history
    assert "aspirin" in result.medications
    assert "penicillin" in result.allergies
    assert "Chest pain" in result.warning_signs

    # Clinical NER + standard terminology normalization
    assert "29857009 (Chest pain)" in result.terminology_codes.get("SNOMED-CT", [])
    assert "267036007 (Difficulty breathing)" in result.terminology_codes.get("SNOMED-CT", [])
    assert "I10 (Hypertension)" in result.terminology_codes.get("ICD-10-CM", [])
    assert "E11 (Diabetes)" in result.terminology_codes.get("ICD-10-CM", [])
    assert "1191 (aspirin)" in result.terminology_codes.get("RxNorm", [])
    assert "70618 (penicillin)" in result.terminology_codes.get("RxNorm", [])

    # Negated symptoms must be marked negated=True and excluded from positive terminology_codes
    fever_entities = [e for e in result.normalized_entities if e.canonical_term == "Fever"]
    assert len(fever_entities) == 1
    assert fever_entities[0].negated is True
    assert "386661006 (Fever)" not in result.terminology_codes.get("SNOMED-CT", [])


@pytest.mark.asyncio
async def test_nlp_supports_french_clinical_ner_and_negations():
    result = await run_medical_nlp_extractor(
        MedicalNLPInput(
            patient_description="J'ai du mal à respirer et une douleur thoracique depuis 2 heures. Pas de fièvre.",
            medical_history="Antécédents d'hypertension et diabète.",
        )
    )

    assert "Difficulty breathing" in result.symptoms
    assert "Chest pain" in result.symptoms
    assert "Fever" in result.negated_symptoms
    assert result.symptom_duration == "depuis 2 heures"
    assert "Hypertension" in result.medical_history
    assert "267036007 (Difficulty breathing)" in result.terminology_codes.get("SNOMED-CT", [])
    assert "29857009 (Chest pain)" in result.terminology_codes.get("SNOMED-CT", [])


@pytest.mark.asyncio
async def test_nlp_flags_missing_information():
    result = await run_medical_nlp_extractor(
        MedicalNLPInput(patient_description="Mild headache today.")
    )
    assert "Headache" in result.symptoms
    assert "Allergy status" in result.missing_information
    assert "Past medical history" in result.missing_information
    headache = next(e for e in result.normalized_entities if e.canonical_term == "Headache")
    assert headache.severity == "mild"
    assert headache.concept_code == "25064002"
