"""Tests for the MCP gateway, the model registry and the in-process fallback."""

import pytest

from app.config import settings
from app.mcp.client import MCPToolClient, MCPUnavailable
from app.services.model_registry import ModelUnavailable, registry
from app.services.tool_gateway import ToolGateway

ALL_TOOLS = [f"TOOL_0{i}" for i in range(1, 9)]


def test_registry_covers_every_tool_and_reports_honest_state():
    status = registry.status()
    covered = {tool for item in status for tool in item["tool_ids"]}
    for tool in ALL_TOOLS:
        assert tool in covered, f"{tool} has no model binding"

    states = {item["key"]: item for item in status}
    assert states["clinical_ner"]["model_id"] == settings.ner_model
    assert states["biomedical_embeddings"]["model_id"] == settings.embedding_model
    assert states["local_llm"]["model_id"] == settings.hf_llm_model
    # Tests disable local models, so the state must say so.
    assert states["clinical_ner"]["state"] == "disabled"
    # Deterministic safety engines are always ready.
    assert states["vital_rules"]["state"] == "ready"
    assert states["escalation"]["backend"].startswith("deterministic")


def test_tool_model_lookup_returns_the_bound_model():
    binding = registry.tool_model("TOOL_05")
    assert binding is not None
    assert "NEWS2" in binding["model_id"]


@pytest.mark.asyncio
async def test_gateway_falls_back_to_the_in_process_tool():
    gateway = ToolGateway()
    result, transport = await gateway.call(
        "medical_knowledge_retrieval",
        {"clinical_question": "Emergency triage for chest pain", "symptoms": ["chest pain"]},
    )
    assert transport == "direct"
    assert result["protocol_references"]
    assert gateway.last_transport == "direct"


@pytest.mark.asyncio
async def test_gateway_uses_mcp_when_the_client_answers(monkeypatch):
    gateway = ToolGateway()
    monkeypatch.setattr(settings, "enable_mcp_tools", True)

    async def fake_call(tool, payload, timeout=None):
        return {"tool": tool, "protocol_references": ["FAKE:1"]}

    from app.services import tool_gateway as gateway_module

    monkeypatch.setattr(gateway_module.mcp_client, "call", fake_call)
    payload, transport = await gateway.call("medical_knowledge_retrieval", {"clinical_question": "x"})
    assert transport == "mcp"
    assert payload["tool"] == "medical_knowledge_retrieval"


@pytest.mark.asyncio
async def test_gateway_names_the_degraded_path_when_mcp_fails(monkeypatch):
    gateway = ToolGateway()
    monkeypatch.setattr(settings, "enable_mcp_tools", True)

    async def fake_call(tool, payload, timeout=None):
        raise MCPUnavailable("model server not running")

    from app.services import tool_gateway as gateway_module

    monkeypatch.setattr(gateway_module.mcp_client, "call", fake_call)
    result, transport = await gateway.call(
        "medical_knowledge_retrieval", {"clinical_question": "x"}
    )
    assert transport == "in-process-fallback"
    assert gateway.last_transport == "in-process-fallback"
    assert result is not None


@pytest.mark.asyncio
async def test_gateway_chat_raises_when_no_model_is_available(monkeypatch):
    monkeypatch.setattr(settings, "enable_mcp_tools", False)
    with pytest.raises(ModelUnavailable):
        await ToolGateway().chat([{"role": "user", "content": "hello"}])


def test_mcp_client_status_reports_disabled_configuration():
    status = MCPToolClient().status()
    assert status["enabled"] is False
    assert status["connected"] is False
    assert status["failures"] == 0


@pytest.mark.asyncio
async def test_mcp_client_rejects_calls_when_disabled():
    with pytest.raises(MCPUnavailable):
        await MCPToolClient().call("model_status", {})
