"""Comprehensive tests for TOOL_01: Clinical NER, Negation Scope, Temporal, Terminology, BioClinicalBERT, Confidence."""

import sys
import types

import pytest

from app.config import settings
from app.services.clinical_bert_service import BioClinicalBERTService
from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,expected_positive,expected_negated",
    [
        ("I have chest pain.", ["Chest pain"], []),
        ("I don't have chest pain.", [], ["Chest pain"]),
        ("I don't have chest pain, but I have fever.", ["Fever"], ["Chest pain"]),
        ("No fever or cough.", [], ["Fever", "Cough"]),
        ("No fever but cough.", ["Cough"], ["Fever"]),
        ("Chest pain cannot be ruled out.", ["Chest pain"], []),
        ("Not only chest pain but also fever.", ["Chest pain", "Fever"], []),
        ("Je n'ai pas de douleur thoracique.", [], ["Chest pain"]),
        ("Je n'ai pas de fièvre mais j'ai une toux.", ["Cough"], ["Fever"]),
        ("Aucun antécédent d'asthme.", [], ["Asthma"]),
    ],
)
async def test_nlp_negation_scope_10_required_cases(text, expected_positive, expected_negated):
    result = await run_medical_nlp_extractor(MedicalNLPInput(patient_description=text))
    for pos in expected_positive:
        assert pos in result.symptoms, f"Expected '{pos}' in positive symptoms for: {text}"
    for neg in expected_negated:
        assert neg in result.negated_symptoms, f"Expected '{neg}' in negated_symptoms for: {text}"
        assert neg not in result.symptoms, f"Negated '{neg}' leaked into symptoms for: {text}"

    if "cannot be ruled out" in text:
        cp = next(e for e in result.normalized_entities if e.canonical_term == "Chest pain")
        assert cp.uncertain is True
        assert result.requires_human_review is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text,expected_positive,expected_negated",
    [
        ("The patient did not have chest pain.", [], ["Chest pain"]),
        ("Patient has not had any fever.", [], ["Fever"]),
        ("Chest pain is absent.", [], ["Chest pain"]),
        ("The patient is not short of breath.", [], ["Difficulty breathing"]),
        ("Je n'ai pas de fièvre et je tousse.", ["Cough"], ["Fever"]),
        ("Chest pain is not severe.", ["Chest pain"], []),
    ],
)
async def test_nlp_negation_regressions(text, expected_positive, expected_negated):
    """Regression cases for the remaining negation bugs (auxiliary, absence, French coordination)."""
    result = await run_medical_nlp_extractor(MedicalNLPInput(patient_description=text))
    for pos in expected_positive:
        assert pos in result.symptoms, f"Expected '{pos}' in positive symptoms for: {text}"
    for neg in expected_negated:
        assert neg in result.negated_symptoms, f"Expected '{neg}' in negated_symptoms for: {text}"
        assert neg not in result.symptoms, f"Negated '{neg}' leaked into symptoms for: {text}"


@pytest.mark.asyncio
async def test_nlp_temporal_classification_all_statuses():
    # 1. Current
    cur = await run_medical_nlp_extractor(
        MedicalNLPInput(patient_description="Currently experiencing chest pain for two hours.")
    )
    cp_cur = next(e for e in cur.normalized_entities if e.canonical_term == "Chest pain")
    assert cp_cur.temporal_status == "current"
    assert "Chest pain" in cur.symptoms

    # 2. Historical
    hist = await run_medical_nlp_extractor(
        MedicalNLPInput(patient_description="History of asthma during childhood.")
    )
    asthma = next(e for e in hist.normalized_entities if e.canonical_term == "Asthma")
    assert asthma.temporal_status == "historical"
    assert "Asthma" in hist.medical_history

    # 3. Resolved
    res = await run_medical_nlp_extractor(
        MedicalNLPInput(patient_description="I had chest pain earlier, but it has stopped.")
    )
    cp_res = next(e for e in res.normalized_entities if e.canonical_term == "Chest pain")
    assert cp_res.temporal_status == "resolved"
    assert "Chest pain" in res.resolved_symptoms
    assert "Chest pain" not in res.symptoms

    # 4. Recurrent
    rec = await run_medical_nlp_extractor(
        MedicalNLPInput(patient_description="I sometimes experience headaches.")
    )
    hd = next(e for e in rec.normalized_entities if e.canonical_term == "Headache")
    assert hd.recurrent is True
    assert "Headache" in rec.recurrent_symptoms

    # 5. Unknown (bare phrase must NOT be forced into current)
    unk = await run_medical_nlp_extractor(MedicalNLPInput(patient_description="Chest pain."))
    cp_unk = next(e for e in unk.normalized_entities if e.canonical_term == "Chest pain")
    assert cp_unk.temporal_status == "unknown"
    assert unk.requires_human_review is True


@pytest.mark.asyncio
async def test_nlp_terminology_mapping_and_allergy_separation():
    result = await run_medical_nlp_extractor(
        MedicalNLPInput(
            patient_description="Currently experiencing chest pain and shortness of breath for 2 hours.",
            clinical_notes="Takes aspirin, obscuremedxyz. Allergy: penicillin.",
            medical_history="History of hypertension.",
        )
    )

    assert "29857009 (Chest pain)" in result.terminology_codes.get("SNOMED-CT", [])
    assert "I10 (Hypertension)" in result.terminology_codes.get("ICD-10-CM", [])
    assert "1191 (aspirin)" in result.terminology_codes.get("RxNorm", [])
    # Penicillin allergy uses SNOMED-CT allergy code, NOT RxNorm medication code
    assert "91936005 (penicillin)" in result.terminology_codes.get("SNOMED-CT", [])

    unmapped = [e for e in result.normalized_entities if e.terminology_system == "UNMAPPED"]
    assert any(e.surface_text == "obscuremedxyz" for e in unmapped)
    assert result.requires_human_review is True


def test_clinical_bert_service_disabled_missing_deps_and_load_failure(monkeypatch):
    # 1. Disabled
    monkeypatch.setattr(settings, "enable_clinical_bert", False)
    svc = BioClinicalBERTService()
    st_disabled = svc.ensure_loaded()
    assert st_disabled.model_configured is False
    assert st_disabled.inference_status == "disabled"

    # 2. Dependencies missing
    monkeypatch.setattr(settings, "enable_clinical_bert", True)
    monkeypatch.setattr(BioClinicalBERTService, "_dependencies_installed", staticmethod(lambda: False))
    st_missing = BioClinicalBERTService().ensure_loaded()
    assert st_missing.model_configured is True
    assert st_missing.dependencies_installed is False
    assert st_missing.inference_status == "unavailable"

    # 3. Loading failure when transformers raises
    monkeypatch.setattr(BioClinicalBERTService, "_dependencies_installed", staticmethod(lambda: True))
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    fake_tf.AutoModelForTokenClassification = types.SimpleNamespace(from_pretrained=lambda *a, **k: None)
    fake_tf.pipeline = lambda *a, **k: None
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    st_fail = BioClinicalBERTService().ensure_loaded()
    assert st_fail.model_loaded is False
    assert st_fail.inference_status == "failed"
    assert "offline" in (st_fail.fallback_reason or "")


def test_clinical_bert_service_successful_inference_and_french_limitation(monkeypatch):
    monkeypatch.setattr(settings, "enable_clinical_bert", True)
    monkeypatch.setattr(BioClinicalBERTService, "_dependencies_installed", staticmethod(lambda: True))

    fake_model = types.SimpleNamespace(config=types.SimpleNamespace(id2label={0: "O", 1: "B-PROBLEM"}))
    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: object())
    fake_tf.AutoModelForTokenClassification = types.SimpleNamespace(from_pretrained=lambda *a, **k: fake_model)
    fake_tf.pipeline = lambda *a, **k: (
        lambda texts: [[{"word": "dyspnea", "entity_group": "PROBLEM", "score": 0.91, "start": 0, "end": 7}] for _ in texts]
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)

    svc = BioClinicalBERTService(model_name="samrawal/bert-base-uncased_clinical-ner")
    ents_en, st_en = svc.extract_entities("Patient has dyspnea.", is_french=False)
    assert st_en.model_loaded is True
    assert st_en.inference_status == "completed"
    assert ents_en[0]["word"] == "dyspnea"

    # English checkpoint must NOT claim French NER support
    ents_fr, st_fr = svc.extract_entities("J'ai une douleur thoracique.", is_french=True)
    assert ents_fr == []
    assert st_fr.inference_status == "unavailable"
    assert "French" in (st_fr.fallback_reason or "")
