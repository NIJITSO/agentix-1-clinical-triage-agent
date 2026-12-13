"""Tests for conditional tool selection logic in EmergencyTriageAgent."""

from app.agents.agent_observations import build_agent_options, build_triage_observations
from app.agents.workflow import _available_tools_for_state
from app.models.triage import SafetyStatus, ValidationStatus


def _base_state(**overrides):
    state = {
        "patient_id": "P_TEST",
        "encounter_id": "ENC_TEST",
        "raw_patient_description": None,
        "raw_clinical_notes": None,
        "raw_medical_history": None,
        "reported_symptoms": [],
        "raw_vital_signs": {},
        "image_references": [],
        "extracted_nlp": None,
        "vital_signs_analysis": None,
        "image_analysis": None,
        "retrieved_protocols": None,
        "risk_assessment": None,
        "escalation_triggered": False,
        "safety_status": SafetyStatus.ROUTINE,
        "validation_status": ValidationStatus.PENDING_HUMAN_REVIEW,
        "iteration_count": 0,
        "max_iterations": 12,
    }
    state.update(overrides)
    return state


def test_skips_nlp_and_image_when_only_vitals_provided():
    state = _base_state(raw_vital_signs={"heart_rate": 85, "oxygen_saturation": 98})
    tools = _available_tools_for_state(state)
    assert "vital_signs_analyzer" in tools
    assert "medical_nlp_extractor" not in tools
    assert "medical_image_analyzer" not in tools


def test_does_not_offer_imaging_twice():
    state = _base_state(
        reported_symptoms=["Ankle sprain"],
        extracted_nlp={"symptoms": ["Ankle sprain"]},
        vital_signs_analysis={"abnormal_findings": []},
        retrieved_protocols={"protocol_references": []},
        risk_assessment={"critical_alerts": []},
        image_references=[{"image_path": "ankle.png", "image_type": "X-ray"}],
        image_analysis={"candidate_findings": []},
    )
    tools = _available_tools_for_state(state)
    assert "medical_image_analyzer" not in tools


def test_defers_optional_image_analysis_when_urgent_escalation_triggered():
    state = _base_state(
        reported_symptoms=["Chest pain"],
        extracted_nlp={"symptoms": ["Chest pain"]},
        vital_signs_analysis={"abnormal_findings": ["Low oxygen saturation (SpO2=90%)"]},
        retrieved_protocols={"protocol_references": ["PROTO_CARDIO_001"]},
        risk_assessment={"critical_alerts": ["RED_FLAG_HYPOXEMIA"]},
        image_references=[{"image_path": "chest.dcm", "image_type": "X-ray"}],
        escalation_triggered=True,
    )
    tools = _available_tools_for_state(state)
    assert "medical_image_analyzer" not in tools
    assert "triage_report_generator" in tools


def test_imaging_is_offered_when_an_image_is_attached():
    """TOOL_03 is offered on need when an image is attached and nothing is urgent."""
    state = _base_state(
        reported_symptoms=["Ankle sprain"],
        extracted_nlp={"symptoms": ["Ankle sprain"]},
        vital_signs_analysis={"abnormal_findings": []},
        retrieved_protocols={"protocol_references": []},
        risk_assessment={"critical_alerts": []},
        image_references=[{"image_path": "ankle.png", "image_type": "X-ray"}],
        escalation_triggered=False,
    )
    tools = _available_tools_for_state(state)
    assert "medical_image_analyzer" in tools
    actions = build_agent_options(state, build_triage_observations(state))["actions"]
    assert "run_tool" in actions
    assert "generate_report" in actions
