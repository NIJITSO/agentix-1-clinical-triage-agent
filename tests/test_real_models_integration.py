"""Real-model integration tests. They need the optional NLP dependencies."""

import importlib.util

import pytest

from app.agents.triage_agent import EmergencyTriageAgent
from app.config import settings
from app.models.patient import PatientIntakeRequest, VitalSignsInput
from app.models.triage import HumanValidationAction
from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor

requires_clinical_bert = pytest.mark.skipif(
    not settings.enable_local_models
    or importlib.util.find_spec("transformers") is None
    or importlib.util.find_spec("torch") is None,
    reason=(
        "Real-model test: set AGENTIX_ENABLE_LOCAL_MODELS=true and install transformers/torch "
        "(backend/requirements-nlp.txt) to run it against pretrained weights."
    ),
)


@pytest.mark.asyncio
@requires_clinical_bert
async def test_real_clinical_bert_preserves_negation_and_temporal_status(monkeypatch):
    monkeypatch.setattr(settings, "enable_clinical_bert", True)
    monkeypatch.setattr(settings, "enable_imaging_models", False)

    # 1. Negated chest pain must NOT be overwritten into active symptoms by BERT span
    neg_res = await run_medical_nlp_extractor(
        MedicalNLPInput(patient_description="I don't have chest pain, but I have fever.")
    )
    assert neg_res.model_status.model_loaded is True
    assert neg_res.model_status.inference_status == "completed"
    assert "Chest pain" in neg_res.negated_symptoms
    assert "Chest pain" not in neg_res.symptoms
    assert "Fever" in neg_res.symptoms

    # 2. Historical asthma must remain in medical_history and NOT leak into active symptoms
    hist_res = await run_medical_nlp_extractor(
        MedicalNLPInput(
            patient_description="History of asthma during childhood; currently experiencing chest pain for two hours."
        )
    )
    assert "Asthma" in hist_res.medical_history
    assert "Asthma" not in hist_res.symptoms
    assert "Chest pain" in hist_res.symptoms

    # 3. French input must fall back cleanly to deterministic French NER
    fr_res = await run_medical_nlp_extractor(
        MedicalNLPInput(
            patient_description="J'ai du mal à respirer et une douleur thoracique depuis 2 heures. Pas de fièvre."
        )
    )
    assert fr_res.model_status.inference_status == "unavailable"
    assert "Chest pain" in fr_res.symptoms
    assert "Difficulty breathing" in fr_res.symptoms
    assert "Fever" in fr_res.negated_symptoms


@pytest.mark.asyncio
@pytest.mark.parametrize("bert_enabled", [False, True])
async def test_full_langgraph_workflow_with_and_without_clinical_bert(monkeypatch, bert_enabled):
    if bert_enabled and importlib.util.find_spec("transformers") is None:
        pytest.skip("Optional ClinicalBERT dependencies are not installed.")

    monkeypatch.setattr(settings, "enable_clinical_bert", bert_enabled)

    agent = EmergencyTriageAgent()
    intake = PatientIntakeRequest(
        patient_id=f"P_REAL_{int(bert_enabled)}",
        age=34,
        sex="F",
        patient_description="Currently experiencing mild cough for 2 days. Denies fever.",
        vital_signs=VitalSignsInput(
            age=34,
            heart_rate=78,
            oxygen_saturation=98,
            blood_pressure_systolic=118,
            blood_pressure_diastolic=76,
            body_temperature=37.0,
            respiratory_rate=16,
        ),
    )

    paused = await agent.start_triage(intake)
    assert paused["pending_question"] is None
    assert paused["validation_status"] == "pending_human_review"
    assert paused["triage_report"] is not None

    trace_by_id = {rec["tool_id"]: rec for rec in paused["tool_trace"]}
    assert "TOOL_01" in trace_by_id
    assert "TOOL_02" in trace_by_id
    assert "TOOL_04" in trace_by_id
    assert "TOOL_05" in trace_by_id
    assert "TOOL_07" in trace_by_id
    # Imaging is future work and never runs in the agent
    assert "TOOL_03" not in trace_by_id

    final = await agent.submit_human_validation(
        paused["encounter_id"],
        HumanValidationAction(
            action="Approve",
            reviewer_id="DR-PHASE2-QA",
            reviewer_role="emergency_physician",
        ),
    )
    assert final["validation_status"] == "approved"
