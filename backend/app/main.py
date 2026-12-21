"""FastAPI application entrypoint for Agentix_1."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.api.knowledge_routes import router as knowledge_router
from app.api.patient_routes import router as patient_router
from app.api.report_routes import router as report_router
from app.api.system_routes import router as system_router
from app.api.triage_routes import router as triage_router
from app.agents.triage_agent import triage_agent
from app.config import settings
from app.database.checkpoints import open_checkpoint_store
from app.database.connection import init_db
from app.mcp.client import mcp_client
from app.services.llm_service import llm_service
from app.services.medical_protocol_service import protocol_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    protocol_service.load_protocols()
    async with open_checkpoint_store() as checkpoint_store:
        with triage_agent.use_checkpoint_store(checkpoint_store):
            # The optional pretrained weights live in the MCP process.
            if settings.enable_mcp_tools:
                await mcp_client.start()
            try:
                yield
            finally:
                if settings.enable_mcp_tools:
                    await mcp_client.stop()


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=settings.prototype_disclaimer,
    lifespan=lifespan,
)

allowed_origins = [
    origin.strip()
    for origin in settings.cors_allow_origins.split(",")
    if origin.strip()
]
# The CORS spec forbids a wildcard origin together with credentials.
wildcard_origin = "*" in allowed_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=not wildcard_origin,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

app.include_router(patient_router)
app.include_router(knowledge_router)
app.include_router(triage_router)
app.include_router(report_router)
app.include_router(system_router)


@app.get("/health", tags=["System"])
async def health_check() -> dict:
    """Return prototype runtime health, active reasoning mode, and indexed protocol count."""
    chunk_count = protocol_service.load_protocols()
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "llm_mode": llm_service.active_mode,
        "demo_enabled": settings.demo_enabled,
        "mcp_enabled": settings.enable_mcp_tools,
        "indexed_protocol_chunks": chunk_count,
        "disclaimer": settings.prototype_disclaimer,
    }


if settings.frontend_dist is not None:
    app.mount("/", StaticFiles(directory=settings.frontend_dist, html=True), name="workstation")
