"""FastAPI application entrypoint for Agentix_1."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.patient_routes import router as patient_router
from app.api.report_routes import router as report_router
from app.api.triage_routes import router as triage_router
from app.config import settings
from app.database.connection import init_db
from app.services.llm_service import llm_service
from app.services.medical_protocol_service import protocol_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    protocol_service.load_protocols()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=settings.prototype_disclaimer,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(patient_router)
app.include_router(triage_router)
app.include_router(report_router)


@app.get("/health", tags=["System"])
async def health_check() -> dict:
    """Return prototype runtime health, active reasoning mode, and indexed protocol count."""
    chunk_count = protocol_service.load_protocols()
    return {
        "status": "ok",
        "app_name": settings.app_name,
        "version": settings.app_version,
        "llm_mode": llm_service.active_mode,
        "indexed_protocol_chunks": chunk_count,
        "disclaimer": settings.prototype_disclaimer,
    }
