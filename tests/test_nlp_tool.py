"""Unit tests for TOOL_01: Medical NLP Extractor (Clinical NER, Negation, Temporal, SNOMED/ICD-10/RxNorm, Confidence)."""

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

    assert "29857009 (Chest pain)" in result.terminology_codes.get("SNOMED-CT", [])
    assert "267036007 (Difficulty breathing)" in result.terminology_codes.get("SNOMED-CT", [])
    assert "I10 (Hypertension)" in result.terminology_codes.get("ICD-10-CM", [])
    assert "E11 (Diabetes)" in result.terminology_codes.get("ICD-10-CM", [])
    assert "1191 (aspirin)" in result.terminology_codes.get("RxNorm", [])
    assert "70618 (penicillin)" in result.terminology_codes.get("RxNorm", [])

    fever_entities = [e for e in result.normalized_entities if e.canonical_term == "Fever"]
    assert len(fever_entities) == 1
    assert fever_entities[0].negated is True
    assert "386661006 (Fever)" not in result.terminology_codes.get("SNOMED-CT", [])


@pytest.mark.asyncio
async def test_nlp_distinguishes_contraction_negation_and_coordination_scope():
    positive = await run_medical_nlp_extractor(
        MedicalNLPInput(patient_description="I have chest pain.")
    )
    negative = await run_medical_nlp_extractor(
        MedicalNLPInput(patient_description="I don't have chest pain, but I have fever.")
    )

    assert "Chest pain" in positive.symptoms
    assert "Chest pain" in negative.negated_symptoms
    assert "Chest pain" not in negative.symptoms
    assert "Fever" in negative.symptoms


@pytest.mark.asyncio
async def test_nlp_temporal_distinction_current_vs_historical():
    result = await run_medical_nlp_extractor(
        MedicalNLPInput(
            patient_description="History of asthma in childhood; currently has chest pain for 2 hours."
        )
    )

    assert "Chest pain" in result.symptoms
    assert "Asthma" in result.medical_history
    asthma = next(e for e in result.normalized_entities if e.canonical_term == "Asthma")
    chest_pain = next(e for e in result.normalized_entities if e.canonical_term == "Chest pain")
    assert asthma.temporal_status == "historical"
    assert chest_pain.temporal_status == "current"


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


@pytest.mark.asyncio
async def test_nlp_confidence_and_human_review_on_uncertain_extraction():
    result = await run_medical_nlp_extractor(
        MedicalNLPInput(patient_description="Possible chest pain, uncertain onset.")
    )

    assert result.requires_human_review is True
    assert len(result.review_reasons) >= 1
    assert result.confidence is not None and result.confidence < 0.75
    cp = next(e for e in result.normalized_entities if e.canonical_term == "Chest pain")
    assert cp.uncertain is True
    assert cp.confidence == 0.55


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
