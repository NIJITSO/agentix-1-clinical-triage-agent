"""Tool gateway: one async entry point for every tool, over MCP with fallback.

The workflow never imports a tool function directly. It sends a JSON payload to
this gateway. The gateway tries the MCP model server first, then runs the same
tool in-process, so the app still works when the model server is down.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
from typing import Any, Callable
from uuid import uuid4

from app.config import settings
from app.mcp.client import MCPUnavailable, mcp_client
from app.services.model_registry import ModelUnavailable, registry

logger = logging.getLogger("agentix.tool_gateway")


def _specs() -> dict[str, tuple[type, Callable[..., Any]]]:
    from app.tools.escalation_tool import EscalationInput, run_clinical_escalation
    from app.tools.medical_image_tool import MedicalImageInput, run_medical_image_analyzer
    from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor
    from app.tools.medical_rag_tool import MedicalRAGInput, run_medical_knowledge_retrieval
    from app.tools.patient_record_tool import PatientRecordInput, run_patient_record_manager
    from app.tools.report_generator_tool import ReportGeneratorInput, run_report_generator
    from app.tools.risk_assessment_tool import RiskAssessmentInput, run_risk_assessment
    from app.tools.vital_signs_tool import VitalSignsAnalyzerInput, run_vital_signs_analyzer

    return {
        "medical_nlp_extractor": (MedicalNLPInput, run_medical_nlp_extractor),
        "vital_signs_analyzer": (VitalSignsAnalyzerInput, run_vital_signs_analyzer),
        "medical_image_analyzer": (MedicalImageInput, run_medical_image_analyzer),
        "medical_knowledge_retrieval": (MedicalRAGInput, run_medical_knowledge_retrieval),
        "clinical_risk_assessment": (RiskAssessmentInput, run_risk_assessment),
        "patient_record_manager": (PatientRecordInput, run_patient_record_manager),
        "triage_report_generator": (ReportGeneratorInput, run_report_generator),
        "clinical_escalation": (EscalationInput, run_clinical_escalation),
    }


class ToolGateway:
    """Route tool calls through MCP and fall back to in-process execution."""

    def __init__(self) -> None:
        self.last_transport: str = "direct"
        self.mcp_errors: list[str] = []

    async def call(self, tool: str, payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
        # Inside the MCP server process the models are local; never call back out.
        if os.environ.get("AGENTIX_MCP_SERVER") == "1":
            return await self._direct(tool, payload), "in-process server"
        if settings.enable_mcp_tools:
            if tool == "clinical_escalation":
                # A lost MCP response can trigger a direct retry after the alert was committed.
                payload = {"dispatch_id": str(uuid4()), **payload}
            try:
                result = await mcp_client.call(tool, payload)
                self.last_transport = "mcp"
                return result, "mcp"
            except MCPUnavailable as exc:
                message = f"{tool}: {exc}"
                if message not in self.mcp_errors[-5:]:
                    self.mcp_errors.append(message)
                    logger.warning("MCP unavailable for %s, using in-process tool: %s", tool, exc)
                # MCP is enabled but failed. Name the degraded path in the trace.
                self.last_transport = "in-process-fallback"
                return await self._direct(tool, payload), "in-process-fallback"

        self.last_transport = "direct"
        return await self._direct(tool, payload), "direct"

    async def _direct(self, tool: str, payload: dict[str, Any]) -> dict[str, Any]:
        specs = _specs()
        if tool not in specs:
            raise KeyError(f"Unknown tool '{tool}'")
        input_cls, fn = specs[tool]
        obj = input_cls(**payload)
        if inspect.iscoroutinefunction(fn):
            result = await fn(obj)
        else:
            result = await asyncio.to_thread(fn, obj)
        if hasattr(result, "model_dump"):
            return result.model_dump(mode="json")
        return result

    async def chat(self, messages: list[dict[str, str]], *, max_new_tokens: int = 320) -> tuple[str, str]:
        """Run the local LLM through MCP, then in-process, then raise."""
        if os.environ.get("AGENTIX_MCP_SERVER") != "1" and settings.enable_mcp_tools:
            try:
                return await mcp_client.chat(messages, max_new_tokens=max_new_tokens), "mcp"
            except MCPUnavailable as exc:
                logger.warning("MCP LLM unavailable, trying in-process model: %s", exc)
        content = await asyncio.to_thread(
            registry.chat, messages, max_new_tokens=max_new_tokens, json_mode=True
        )
        return content, "direct"

    async def model_status(self) -> tuple[list[dict[str, Any]], str]:
        if os.environ.get("AGENTIX_MCP_SERVER") != "1" and settings.enable_mcp_tools:
            try:
                return await mcp_client.model_status(), "mcp"
            except MCPUnavailable as exc:
                logger.warning("MCP model status unavailable: %s", exc)
        return registry.status(), "direct"

    def status(self) -> dict[str, Any]:
        return {
            "mcp": mcp_client.status(),
            "transport_mode": "mcp" if settings.enable_mcp_tools else "direct",
            "last_transport": self.last_transport,
            "recent_fallback_errors": list(self.mcp_errors[-5:]),
        }


tool_gateway = ToolGateway()

__all__ = ["tool_gateway", "ToolGateway", "ModelUnavailable"]
