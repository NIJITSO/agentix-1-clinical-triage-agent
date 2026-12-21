"""Application configuration for Agentix_1."""

import os
from pathlib import Path
from typing import Literal
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(
        env_prefix="AGENTIX_",
        # Absolute path: the MCP model server runs with the backend folder as cwd.
        env_file=os.environ.get("AGENTIX_ENV_FILE", str(PROJECT_ROOT / ".env")),
        extra="ignore",
    )

    app_name: str = "Agentix_1 Emergency Triage Clinical Decision Support"
    app_version: str = "0.1.0-prototype"
    frontend_dist: Path | None = None
    demo_enabled: bool = True
    prototype_disclaimer: str = (
        "CLINICAL DECISION-SUPPORT PROTOTYPE ONLY. "
        "Does not replace qualified clinical judgment or establish an autonomous diagnosis or triage priority."
    )

    # Database (SQLite local dev default; PostgreSQL URL supported for production)
    database_url: str = f"sqlite+aiosqlite:///{(PROJECT_ROOT / 'backend' / 'agentix.db').as_posix()}"

    # LLM configuration
    llm_provider: Literal["auto", "openai", "gemini", "ollama", "hf", "deterministic"] = "ollama"
    llm_model: str = "qwen3:1.7b"
    require_llm_planner: bool = True
    openai_api_key: str | None = None
    openai_base_url: str | None = None
    gemini_api_key: str | None = None
    ollama_base_url: str = "http://localhost:11434/v1"
    # Local models on a CPU or a small GPU need more time than hosted APIs
    llm_timeout_seconds: float = 120.0

    # Knowledge base paths
    knowledge_base_dir: Path = PROJECT_ROOT / "knowledge_base"

    # Orchestrator limits
    max_orchestrator_iterations: int = 12
    # "agent" lets the orchestrator observe and choose; "baseline" is the fixed pipeline fallback
    agent_mode: Literal["agent", "baseline"] = "agent"
    max_follow_up_questions: int = 2
    enable_optional_imaging_tool: bool = True
    enable_imaging_models: bool = True
    imaging_checkpoint: str = "densenet121-res224-all"
    max_upload_bytes: int = 25 * 1024 * 1024
    upload_dir: Path = PROJECT_ROOT / "backend" / "uploads"
    max_images_per_encounter: int = 3
    pacs_dicomweb_url: str | None = None
    pacs_auth_token: str | None = None
    pacs_verify_tls: bool = True
    enable_clinical_bert: bool = False
    clinical_bert_model: str = "samrawal/bert-base-uncased_clinical-ner"

    # Pretrained models served over MCP
    enable_local_models: bool = False
    enable_mcp_tools: bool = True
    mcp_call_timeout_seconds: float = 900.0
    model_device: Literal["auto", "cpu", "cuda"] = "auto"
    ner_model: str = "d4data/biomedical-ner-all"
    embedding_model: str = "pritamdeka/S-PubMedBert-MS-MARCO"
    hf_llm_model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    # Batch size for embedding calls. Keeps peak VRAM bounded on a 4 GB GPU.
    embedding_batch_size: int = 8

    # RBAC / Security
    # A verified bearer token is required for clinician and knowledge-base endpoints.
    require_auth_headers: bool = True
    # Comma-separated `token:actor_id:role` entries. The token is the secret.
    clinician_tokens: str = ""
    # Comma-separated browser origins allowed to call the API.
    # The wildcard "*" is not allowed together with credentials.
    cors_allow_origins: str = "http://localhost:5173,http://127.0.0.1:5173"


settings = Settings()
