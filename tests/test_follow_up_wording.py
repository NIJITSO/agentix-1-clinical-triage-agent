"""Tests for LLM-worded follow-up questions (no model weights needed)."""

import asyncio
import json

from app.services import tool_gateway as gateway_module
from app.services.llm_service import LLMReasoningService

QUESTION = {
    "id": "bp_missing_with_chest_pain",
    "question": "Blood pressure is not recorded. What is the patient's blood pressure?",
    "fields": ["blood_pressure_systolic", "blood_pressure_diastolic"],
    "reason": "Chest pain with an unknown blood pressure cannot be checked for hypotension.",
}
OBSERVATIONS = {
    "symptoms": ["Chest pain", "Difficulty breathing"],
    "abnormal_observations": ["Elevated heart rate (115.0 bpm)", "Low oxygen saturation (SpO2=91.0%)"],
    "missing_measurements": ["Blood pressure"],
}


def _service(provider: str = "hf") -> LLMReasoningService:
    service = LLMReasoningService()
    service.provider = provider
    return service


def test_follow_up_wording_uses_llm_answer_and_adds_context(monkeypatch):
    async def fake_chat(messages, *, max_new_tokens=160):
        return (
            json.dumps(
                {
                    "question": "What is the patient's blood pressure?",
                    "reason": "The missing blood pressure is needed to check the patient safely.",
                }
            ),
            "mcp",
        )

    monkeypatch.setattr(gateway_module.tool_gateway, "chat", fake_chat)
    out = asyncio.run(_service().phrase_follow_up_question(question=QUESTION, observations=OBSERVATIONS))
    assert out["llm_worded"] is True
    assert out["question"] == "What is the patient's blood pressure?"
    assert "Chest pain" in out["reason"]
    assert "Observed:" in out["reason"]
    assert out["fields"] == QUESTION["fields"]


def test_follow_up_wording_rejects_diagnosis_and_keeps_template(monkeypatch):
    async def fake_chat(messages, *, max_new_tokens=160):
        return (
            json.dumps(
                {
                    "question": "What is the patient's blood pressure?",
                    "reason": "The missing measurement is essential for diagnosing hypertension.",
                }
            ),
            "mcp",
        )

    monkeypatch.setattr(gateway_module.tool_gateway, "chat", fake_chat)
    out = asyncio.run(_service().phrase_follow_up_question(question=QUESTION, observations=OBSERVATIONS))
    assert out == QUESTION


def test_follow_up_wording_skips_llm_when_deterministic():
    out = asyncio.run(
        _service("deterministic").phrase_follow_up_question(question=QUESTION, observations=OBSERVATIONS)
    )
    assert out == QUESTION
