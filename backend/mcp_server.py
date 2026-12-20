"""Agentix_1 model server over the Model Context Protocol (stdio).

The FastAPI app calls this server for every TOOL_0x run and for the local
language model. The pretrained weights live in this process only, so the API
process stays small and the models load once.

Run:  python backend/mcp_server.py
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

os.environ.setdefault("AGENTIX_LOG_TO_STDERR", "1")
# Mark this process so the shared LLM service and tool gateway stay local.
os.environ["AGENTIX_MCP_SERVER"] = "1"

from mcp.server.mcpserver import MCPServer  # noqa: E402

from app.config import settings  # noqa: E402
from app.services.model_registry import registry  # noqa: E402

logger = logging.getLogger("agentix.mcp_server")

server = MCPServer(
    name="agentix-models",
    version=settings.app_version,
    instructions=(
        "Clinical triage tools and pretrained models for Agentix_1. "
        "Every call returns structured JSON. Safety rules stay deterministic."
    ),
    log_level="WARNING",
)


def _json(model: Any) -> Any:
    if hasattr(model, "model_dump"):
        return json.loads(model.model_dump_json())
    return model


# ---------------------------------------------------------------- TOOL_01
@server.tool(name="medical_nlp_extractor")
async def medical_nlp_extractor(payload: dict[str, Any]) -> dict[str, Any]:
    """TOOL_01 Medical NLP: biomedical NER + negation + terminology mapping."""
    from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor

    out = await run_medical_nlp_extractor(MedicalNLPInput(**payload))
    return _json(out)


# ---------------------------------------------------------------- TOOL_02
@server.tool(name="vital_signs_analyzer")
def vital_signs_analyzer(payload: dict[str, Any]) -> dict[str, Any]:
    """TOOL_02 Vital signs: validation, NEWS2 and missing-data analysis."""
    from app.tools.vital_signs_tool import VitalSignsAnalyzerInput, run_vital_signs_analyzer

    return _json(run_vital_signs_analyzer(VitalSignsAnalyzerInput(**payload)))


# ---------------------------------------------------------------- TOOL_03
@server.tool(name="medical_image_analyzer")
async def medical_image_analyzer(payload: dict[str, Any]) -> dict[str, Any]:
    """TOOL_03 Medical image: torchxrayvision DenseNet-121 chest X-ray model."""
    from app.tools.medical_image_tool import MedicalImageInput, run_medical_image_analyzer

    out = await asyncio.to_thread(run_medical_image_analyzer, MedicalImageInput(**payload))
    return _json(out)


# ---------------------------------------------------------------- TOOL_04
@server.tool(name="medical_knowledge_retrieval")
def medical_knowledge_retrieval(payload: dict[str, Any]) -> dict[str, Any]:
    """TOOL_04 Protocol retrieval over the approved knowledge base."""
    from app.services.medical_protocol_service import protocol_service
    from app.tools.medical_rag_tool import MedicalRAGInput, run_medical_knowledge_retrieval

    protocol_service.load_protocols(only_if_changed=True)
    return _json(run_medical_knowledge_retrieval(MedicalRAGInput(**payload)))


# ---------------------------------------------------------------- TOOL_05
@server.tool(name="clinical_risk_assessment")
def clinical_risk_assessment(payload: dict[str, Any]) -> dict[str, Any]:
    """TOOL_05 Risk: NEWS2, qSOFA and deterministic guardrails."""
    from app.tools.risk_assessment_tool import RiskAssessmentInput, run_risk_assessment

    return _json(run_risk_assessment(RiskAssessmentInput(**payload)))


# ---------------------------------------------------------------- TOOL_06
@server.tool(name="patient_record_manager")
async def patient_record_manager(payload: dict[str, Any]) -> dict[str, Any]:
    """TOOL_06 Patient record: encounter read and write."""
    from app.tools.patient_record_tool import PatientRecordInput, run_patient_record_manager

    return _json(await run_patient_record_manager(PatientRecordInput(**payload)))


# ---------------------------------------------------------------- TOOL_07
@server.tool(name="triage_report_generator")
async def triage_report_generator(payload: dict[str, Any]) -> dict[str, Any]:
    """TOOL_07 Report: structured triage report with an LLM summary."""
    from app.tools.report_generator_tool import ReportGeneratorInput, run_report_generator

    out = await run_report_generator(ReportGeneratorInput(**payload))
    return _json(out)


# ---------------------------------------------------------------- TOOL_08
@server.tool(name="clinical_escalation")
async def clinical_escalation(payload: dict[str, Any]) -> dict[str, Any]:
    """TOOL_08 Escalation: critical alert dispatch with audit trail."""
    from app.tools.escalation_tool import EscalationInput, run_clinical_escalation

    return _json(await run_clinical_escalation(EscalationInput(**payload)))


# ------------------------------------------------------------- local LLM
@server.tool(name="local_llm_chat")
def local_llm_chat(payload: dict[str, Any]) -> dict[str, Any]:
    """Run the local pretrained language model on a chat transcript."""
    messages = list(payload.get("messages") or [])
    content = registry.chat(
        messages,
        max_new_tokens=int(payload.get("max_new_tokens") or 320),
        json_mode=bool(payload.get("json_mode", True)),
    )
    return {"content": content, "model": settings.hf_llm_model}


@server.tool(name="model_status")
def model_status(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the live state of every pretrained model and deterministic engine."""
    return {"models": registry.status()}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
    logger.info(
        "Agentix model server starting (NER=%s, embeddings=%s, LLM=%s)",
        settings.ner_model,
        settings.embedding_model,
        settings.hf_llm_model,
    )
    registry.preload_in_background()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
