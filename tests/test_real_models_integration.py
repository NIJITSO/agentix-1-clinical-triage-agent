"""Phase 2 real-model integration tests across all 4 configuration modes (no mocked models)."""

import numpy as np
import pytest
from PIL import Image

from app.agents.triage_agent import EmergencyTriageAgent
from app.config import settings
from app.models.patient import ImageReference, PatientIntakeRequest, VitalSignsInput
from app.models.triage import HumanValidationAction
from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor


def _make_non_identifiable_cxr(path) -> str:
    yy, xx = np.mgrid[0:256, 0:256]
    lung_l = np.exp(-(((xx - 85) / 35.0) ** 2 + ((yy - 128) / 65.0) ** 2))
    lung_r = np.exp(-(((xx - 171) / 35.0) ** 2 + ((yy - 128) / 65.0) ** 2))
    arr = np.clip(180.0 - 110.0 * (lung_l + lung_r), 15, 240).astype(np.uint8)
    Image.fromarray(arr, mode="L").save(path)
    return str(path)


@pytest.mark.asyncio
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
@pytest.mark.parametrize(
    "bert_enabled,imaging_enabled",
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ],
)
async def test_full_langgraph_workflow_4_model_modes(monkeypatch, tmp_path, bert_enabled, imaging_enabled):
    monkeypatch.setattr(settings, "enable_clinical_bert", bert_enabled)
    monkeypatch.setattr(settings, "enable_imaging_models", imaging_enabled)

    cxr_path = _make_non_identifiable_cxr(tmp_path / "test_cxr.png")
    agent = EmergencyTriageAgent()

    # Non-urgent presentation so TOOL_03 runs alongside TOOL_01, TOOL_02, TOOL_04, TOOL_05, TOOL_07
    intake = PatientIntakeRequest(
        patient_id=f"P_REAL_{int(bert_enabled)}_{int(imaging_enabled)}",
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
        image_references=[
            ImageReference(image_path=cxr_path, image_type="X-ray", clinical_context="Cough")
        ],
    )

    paused = await agent.start_triage(intake)
    assert paused["validation_status"] == "pending_human_review"
    assert paused["triage_report"] is not None

    trace_by_id = {rec["tool_id"]: rec for rec in paused["tool_trace"]}
    assert "TOOL_01" in trace_by_id
    assert "TOOL_02" in trace_by_id
    assert "TOOL_03" in trace_by_id
    assert "TOOL_04" in trace_by_id
    assert "TOOL_05" in trace_by_id
    assert "TOOL_07" in trace_by_id

    img_status = trace_by_id["TOOL_03"]["output_summary"]["model_status"]
    if imaging_enabled:
        assert img_status["model_loaded"] is True
        assert img_status["inference_status"] == "completed"
        assert len(img_status["model_labels"]) == 18
    else:
        assert img_status["inference_status"] == "disabled"

    # Complete HITL approval
    final = await agent.submit_human_validation(
        paused["encounter_id"],
        HumanValidationAction(
            action="Approve",
            reviewer_id="DR-PHASE2-QA",
            reviewer_role="emergency_physician",
        ),
    )
    assert final["validation_status"] == "approved"
