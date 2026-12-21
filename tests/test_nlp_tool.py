"""Comprehensive tests for TOOL_01: Clinical NER, Negation Scope, Temporal, Terminology, BioClinicalBERT, Confidence."""

import sys
import types

import pytest

from app.config import settings
from app.services.clinical_bert_service import BioClinicalBERTService
from app.services.llm_service import llm_service
from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor


@pytest.mark.asyncio
async def test_model_cannot_turn_resolved_headache_or_chest_discomfort_into_new_symptoms(monkeypatch):
    async def misleading_extraction(**kwargs):
        return {"symptoms": ["Headache", "Chest pain"]}

    monkeypatch.setattr(llm_service, "extract_clinical_entities", misleading_extraction)
    resolved = await run_medical_nlp_extractor(MedicalNLPInput(
        patient_description="Patient had severe headaches last month, but they disappeared two weeks ago. "
                            "Today she reports mild abdominal discomfort.",
        medical_history="Previous migraine episodes.",
    ))
    discomfort = await run_medical_nlp_extractor(MedicalNLPInput(
        patient_description="The patient reports chest discomfort and fatigue."
    ))
    assert "Headache" in resolved.resolved_symptoms
    assert "Headache" not in resolved.symptoms
    assert "Chest discomfort" in discomfort.symptoms
    assert "Chest pain" not in discomfort.symptoms
    assert "Headache" not in discomfort.symptoms
    assert next(entity for entity in discomfort.normalized_entities if entity.surface_text == "chest discomfort").canonical_term == "Chest pain"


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


def test_clinical_ner_adapter_disabled_missing_deps_and_model_failure(monkeypatch):
    from app.services import model_registry as registry_module

    # 1. Disabled
    monkeypatch.setattr(settings, "enable_local_models", False)
    monkeypatch.setattr(settings, "enable_clinical_bert", False)
    st_disabled = BioClinicalBERTService().ensure_loaded()
    assert st_disabled.model_configured is False
    assert st_disabled.inference_status == "disabled"

    # 2. Dependencies missing
    monkeypatch.setattr(settings, "enable_clinical_bert", True)
    monkeypatch.setattr(BioClinicalBERTService, "_dependencies_installed", staticmethod(lambda: False))
    st_missing = BioClinicalBERTService().ensure_loaded()
    assert st_missing.model_configured is True
    assert st_missing.dependencies_installed is False
    assert st_missing.inference_status == "unavailable"

    # 3. The shared model registry cannot load the weights
    monkeypatch.setattr(BioClinicalBERTService, "_dependencies_installed", staticmethod(lambda: True))

    def broken_ner(text):
        raise registry_module.ModelUnavailable("clinical_ner: weights offline")

    monkeypatch.setattr(registry_module.registry, "ner", broken_ner)
    ents_fail, st_fail = BioClinicalBERTService().extract_entities("Patient has dyspnea.")
    assert ents_fail == []
    assert st_fail.model_loaded is False
    assert st_fail.inference_status == "unavailable"
    assert "offline" in (st_fail.fallback_reason or "")


def test_clinical_ner_adapter_successful_inference_and_french_limitation(monkeypatch):
    from app.services import model_registry as registry_module

    monkeypatch.setattr(settings, "enable_clinical_bert", True)
    monkeypatch.setattr(BioClinicalBERTService, "_dependencies_installed", staticmethod(lambda: True))
    monkeypatch.setattr(
        registry_module.registry,
        "ner",
        lambda text: [
            {"word": "dyspnea", "entity_group": "Sign_Symptom", "score": 0.91, "start": 12, "end": 19}
        ],
    )

    svc = BioClinicalBERTService(model_name="samrawal/bert-base-uncased_clinical-ner")
    ents_en, st_en = svc.extract_entities("Patient has dyspnea.", is_french=False)
    assert st_en.inference_status == "completed"
    assert ents_en[0]["word"] == "dyspnea"

    # English checkpoint must NOT claim French NER support
    ents_fr, st_fr = svc.extract_entities("J'ai une douleur thoracique.", is_french=True)
    assert ents_fr == []
    assert st_fr.inference_status == "unavailable"
    assert "French" in (st_fr.fallback_reason or "")
