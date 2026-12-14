"""Model stack and MCP status endpoints."""

from fastapi import APIRouter

from app.config import settings
from app.services.llm_service import llm_service
from app.services.tool_gateway import tool_gateway

router = APIRouter(prefix="/api/system", tags=["System"])


@router.get("/models")
async def model_stack() -> dict:
    """Return the live state of every tool model, the MCP link and the LLM mode."""
    models, source = await tool_gateway.model_status()
    return {
        "mcp": tool_gateway.status()["mcp"],
        "transport_mode": "mcp" if settings.enable_mcp_tools else "direct",
        "status_source": source,
        "llm": {
            "provider": settings.llm_provider,
            "active_mode": llm_service.active_mode,
            "hf_model": settings.hf_llm_model,
            "ollama_model": settings.llm_model,
            "timeout_seconds": settings.llm_timeout_seconds,
        },
        "device": settings.model_device,
        "models": models,
        "fallbacks": tool_gateway.status()["recent_fallback_errors"],
    }
