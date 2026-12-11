"""Phase 3 Evaluation & Reliability test suite."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models.patient import VitalSignsInput
from app.safety.data_validation import detect_clinical_contradictions
from app.services.device_integration_service import (
    parse_fhir_observation_bundle_detailed,
    parse_hl7v2_oru_message_detailed,
)
from app.services.medical_imaging_service import preprocess_medical_image
from app.services.pacs_service import PACSClient
from app.tools.medical_image_tool import MedicalImageInput, run_medical_image_analyzer
from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor
from app.tools.vital_signs_tool import run_vital_signs_analyzer
from evaluation.metrics import (
    compute_binary_imaging_metrics,
    compute_micro_macro_f1,
    compute_set_metrics,
)
from evaluation.run_phase3_evaluation import evaluate_news2, evaluate_nlp


def test_evaluation_metrics_calculations():
    m = compute_set_metrics({"chest pain", "fever"}, {"chest pain", "cough"})
    assert m["tp"] == 1
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5

    agg = compute_micro_macro_f1({"symptoms": {"tp": 2, "fp": 0, "fn": 0}, "meds": {"tp": 1, "fp": 1, "fn": 0}})
    assert agg["micro_f1"] == 0.8571
    assert agg["macro_f1"] == 0.8333

    img = compute_binary_imaging_metrics([1, 1, 0, 0], [0.9, 0.4, 0.2, 0.1], threshold=0.5)
    assert img["auroc"] == 1.0
    assert img["auprc"] == 1.0
    assert img["sensitivity"] == 0.5
    assert img["specificity"] == 1.0


def test_phase3_news2_reference_verification():
    res = evaluate_news2(PROJECT_ROOT / "evaluation" / "datasets" / "news2_reference_cases.json")
    assert res["total_cases"] == 5
    assert res["exact_match_rate"] == 1.0


def test_phase3_nlp_en_fr_separate_evaluation():
    res = evaluate_nlp(PROJECT_ROOT / "evaluation" / "datasets" / "nlp_eval_en_fr.json")
    assert "en" in res["results_by_language"]
    assert "fr" in res["results_by_language"]
    assert res["results_by_language"]["en"]["summary"]["micro_f1"] > 0.0
    assert res["results_by_language"]["fr"]["summary"]["micro_f1"] > 0.0


def test_reliability_empty_and_missing_vitals():
    nlp_out = asyncio.run(
        run_medical_nlp_extractor(
            MedicalNLPInput(patient_description="", clinical_notes="", medical_history="")
        )
    )
    assert nlp_out.symptoms == []
    assert nlp_out.confidence == 0.0
    assert len(nlp_out.missing_information) >= 3

    vitals_out = run_vital_signs_analyzer(VitalSignsInput(age=40))
    assert len(vitals_out.missing_measurements) >= 4
    assert vitals_out.validated_measurements == {}


def test_reliability_contradictions_invalid_units_and_out_of_range():
    contradictions = detect_clinical_contradictions(
        reported_symptoms=[],
        negated_symptoms=["Fever"],
        vital_abnormalities=["Hyperthermia (39.5 C)"],
    )
    assert len(contradictions) >= 1

    ambiguous = run_vital_signs_analyzer(
        VitalSignsInput(age=40, body_temperature=98.6, temperature_unit="INVALID")
    )
    assert len(ambiguous.invalid_measurements) >= 1

    implausible = run_vital_signs_analyzer(
        VitalSignsInput(age=40, heart_rate=450.0, oxygen_saturation=150.0)
    )
    assert len(implausible.invalid_measurements) >= 2


def test_reliability_corrupted_image_and_unavailable_ct_mri(tmp_path):
    corrupt_file = tmp_path / "corrupt.png"
    corrupt_file.write_bytes(b"not-an-image")
    bad_out = run_medical_image_analyzer(
        MedicalImageInput(image_path=str(corrupt_file), image_type="X-ray", clinical_context="Cough")
    )
    assert bad_out.analysis_status in {"failed", "error", "unavailable"}

    ct_out = run_medical_image_analyzer(
        MedicalImageInput(image_path="ct_scan.dcm", image_type="CT", clinical_context="Trauma")
    )
    assert ct_out.model_status.inference_status == "unavailable"


def test_reliability_invalid_fhir_hl7v2_and_pacs_unconfigured():
    fhir_bad = parse_fhir_observation_bundle_detailed({"resourceType": "Patient"})
    assert len(fhir_bad.errors) >= 1

    hl7_bad = parse_hl7v2_oru_message_detailed("INVALID|SEGMENT")
    assert len(hl7_bad.errors) >= 1

    pacs = PACSClient(base_url="")
    res = asyncio.run(pacs.query_studies(patient_id="P001"))
    assert res == []
