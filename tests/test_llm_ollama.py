"""Tests for the local Ollama decision path (no server needed)."""

import asyncio
import json

import pytest

from app.services import llm_service as llm_module
from app.services.llm_service import LLMReasoningService, PlannerUnavailable

OBSERVATIONS = {
    "symptoms": ["Fever"],
    "missing_measurements": ["Temperature"],
    "safety_status": "elevated_attention",
}
OPTIONS = {
    "actions": ["run_tool", "ask_question", "generate_report"],
    "tools": ["medical_knowledge_retrieval"],
    "questions": [
        {
            "id": "temp_missing_with_fever",
            "question": "What is the measured temperature?",
            "reason": "A fever needs a measured temperature.",
        }
    ],
    "can_refine_search": False,
    "default_query": "Emergency triage protocol for Fever",
}


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self._content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        message = {"role": "assistant", "content": self._content}
        return {"message": message, "choices": [{"message": message}]}


class _FakeClient:
    """Records each request and replays scripted model replies."""

    replies: list[str] = []
    calls: list[dict] = []

    def __init__(self, *args, **kwargs) -> None:
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args) -> None:
        return None

    async def post(self, url, json=None, **kwargs):  # noqa: A002 - matches httpx
        type(self).calls.append({"url": url, "body": json, "headers": kwargs.get("headers")})
        content = type(self).replies.pop(0) if type(self).replies else ""
        return _FakeResponse(content)


@pytest.fixture()
def fake_ollama(monkeypatch):
    _FakeClient.calls = []
    monkeypatch.setattr(llm_module.httpx, "AsyncClient", _FakeClient)
    monkeypatch.setattr(llm_module.settings, "ollama_base_url", "http://localhost:11434/v1")
    monkeypatch.setattr(llm_module.settings, "llm_model", "test-model")
    return _FakeClient


def _service() -> LLMReasoningService:
    service = LLMReasoningService()
    service.provider = "ollama"
    return service


def test_ollama_chat_uses_native_api_with_thinking_off(fake_ollama):
    fake_ollama.replies = [json.dumps({"action": "generate_report"})]
    step = asyncio.run(
        _service()._call_ollama_decision(
            system_prompt="sys", observations=OBSERVATIONS, options=OPTIONS
        )
    )
    call = fake_ollama.calls[0]
    assert call["url"] == "http://localhost:11434/api/chat"
    assert call["body"]["think"] is False
    assert call["body"]["format"] == "json"
    assert step["action"] == "generate_report"
    assert step["mode"] == "ollama"


def test_ollama_retries_when_reply_has_no_action(fake_ollama):
    echoed = json.dumps({"symptoms": ["Fever"], "missing_measurements": ["Temperature"]})
    fake_ollama.replies = [
        echoed,
        json.dumps({"action": "ask_question", "question_id": "temp_missing_with_fever"}),
    ]
    step = asyncio.run(
        _service()._call_ollama_decision(
            system_prompt="sys", observations=OBSERVATIONS, options=OPTIONS
        )
    )
    assert len(fake_ollama.calls) == 2
    assert step["action"] == "ask_question"
    assert step["question"]["id"] == "temp_missing_with_fever"


def test_ollama_bad_action_falls_back_to_rule_based(fake_ollama):
    fake_ollama.replies = [
        json.dumps({"action": "order_ct_scan"}),
        json.dumps({"action": "order_ct_scan"}),
    ]
    step = asyncio.run(
        _service().decide_next_step(
            system_prompt="sys", observations=OBSERVATIONS, options=OPTIONS
        )
    )
    assert step["mode"] == "deterministic_agent"
    assert step["action"] in OPTIONS["actions"]


@pytest.mark.parametrize("provider", ["ollama", "openai"])
def test_required_planner_executes_the_exact_model_choice(fake_ollama, monkeypatch, provider):
    monkeypatch.setattr(llm_module.settings, "require_llm_planner", True)
    monkeypatch.setattr(llm_module.settings, "openai_api_key", "test-key")
    service = _service()
    service.provider = provider
    fake_ollama.replies = [json.dumps({
        "choice": "question:temp_missing_with_fever", "query": None, "rationale": "Blood pressure is missing.",
    })]
    step = asyncio.run(service.decide_next_step(system_prompt="sys", observations=OBSERVATIONS, options=OPTIONS))
    assert step["mode"] == provider
    assert step["model"] == "test-model"
    assert step["question"]["id"] == "temp_missing_with_fever"
    assert step["rationale"] == OPTIONS["questions"][0]["reason"]
    call, = fake_ollama.calls
    if provider == "openai":
        assert call["headers"] == {"Authorization": "Bearer test-key"}
        schema = call["body"]["response_format"]["json_schema"]["schema"]
    else:
        assert call["body"]["think"] is False
        schema = call["body"]["format"]
    assert "rationale" not in schema["properties"]
    assert schema["properties"]["choice"]["enum"] == [
        "question:temp_missing_with_fever", "tool:medical_knowledge_retrieval", "generate_report",
    ]


def test_required_planner_rejects_a_choice_outside_its_menu(fake_ollama, monkeypatch):
    monkeypatch.setattr(llm_module.settings, "require_llm_planner", True)
    fake_ollama.replies = [json.dumps({"choice": "tool:order_ct_scan"})]
    with pytest.raises(PlannerUnavailable):
        asyncio.run(_service().decide_next_step(system_prompt="sys", observations=OBSERVATIONS, options=OPTIONS))


def test_required_planner_keeps_valid_choice_but_discards_invented_missing_vital(fake_ollama, monkeypatch):
    monkeypatch.setattr(llm_module.settings, "require_llm_planner", True)
    fake_ollama.replies = [json.dumps({
        "choice": "tool:medical_knowledge_retrieval",
        "query": None,
        "rationale": "The blood pressure and respiratory rate are missing.",
    })]
    observations = {
        "available_measurements": {"Blood pressure (systolic)": 115, "Respiratory rate": 14},
        "missing_measurements": [],
        "vital_analysis_status": "completed",
    }
    step = asyncio.run(_service().decide_next_step(system_prompt="sys", observations=observations, options=OPTIONS))
    assert step["tool"] == "medical_knowledge_retrieval"
    assert step["rationale"] == "Retrieve protocols for the documented findings."
