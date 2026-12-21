"""Pytest configuration ensuring backend app imports and isolated test DB."""

import asyncio
import os
import sys
from pathlib import Path

import pytest

# Tests must not call a live local model. Force the deterministic planner before
# app.config reads the .env file.
os.environ["AGENTIX_LLM_PROVIDER"] = "deterministic"
os.environ["AGENTIX_REQUIRE_LLM_PLANNER"] = "false"
# Tests run the deterministic engines: no model download and no MCP subprocess.
os.environ["AGENTIX_ENABLE_LOCAL_MODELS"] = "false"
os.environ["AGENTIX_ENABLE_MCP_TOOLS"] = "false"
# Test clinician tokens. Validation endpoints require one of these tokens.
os.environ["AGENTIX_REQUIRE_AUTH_HEADERS"] = "true"
os.environ["AGENTIX_CLINICIAN_TOKENS"] = (
    "test-physician-token:DR-NAFII:emergency_physician,"
    "test-nurse-token:NURSE-02:triage_nurse,"
    "test-guest-token:GUEST-01:unauthorized_user"
)

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database.connection import init_db
from app.services.medical_protocol_service import protocol_service


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    asyncio.run(init_db())
    protocol_service.load_protocols()
