"""Unit tests for TOOL_01: Medical NLP Extractor."""

import pytest

from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor


@pytest.mark.asyncio
async def test_nlp_extracts_symptoms_duration_history_and_negations():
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


@pytest.mark.asyncio
async def test_nlp_flags_missing_information():
    result = await run_medical_nlp_extractor(
        MedicalNLPInput(patient_description="Mild headache today.")
    )
    assert "Headache" in result.symptoms
    assert "Allergy status" in result.missing_information
    assert "Past medical history" in result.missing_information
