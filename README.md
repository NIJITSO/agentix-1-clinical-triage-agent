# Agentix_1 — Multimodal AI Agent for Emergency Department Triage

**Team:** Mohamed Nafii, Badr Martaj  
**Type:** Single-Orchestrator Agentic AI Clinical Decision-Support Prototype (LangGraph + FastAPI + React/TypeScript)

> **Clinical Safety Notice:** `Agentix_1` (`EmergencyTriageAgent`) is a **clinical decision-support prototype**. It does not independently diagnose patients, prescribe treatments, or finalize real-world triage priorities. All assessments require qualified healthcare professional validation.

---

## Architecture Overview

- **Single Orchestrator (`backend/app/agents/workflow.py`):** Bounded LangGraph workflow coordinating 8 specialized tools (`TOOL_01`–`TOOL_08`) via structured state (`TriageState`).
- **Deterministic Safety Gate (`backend/app/safety/clinical_guardrails.py`):** Evaluates red-flag rules after every analytical step independently of LLM reasoning and dispatches immediate alerts (`TOOL_08`) without waiting for optional tools.
- **Human-in-the-Loop Gate:** Uses LangGraph `interrupt()` so every encounter pauses before documentation until an authorized clinician submits `Approve`, `Modify`, `Reject`, or `Request_additional_information`.
- **LLM Reasoning Abstraction (`backend/app/services/llm_service.py`):** Supports OpenAI-compatible APIs, Google Gemini, Ollama, and a deterministic offline planner fallback (`AGENTIX_LLM_PROVIDER=auto|openai|gemini|ollama|deterministic`).
- **Grounded RAG (`knowledge_base/`):** Indexes synthetic prototype triage protocols and returns versioned citations.

---

## Quick Start

### 1. Run Backend (FastAPI + LangGraph)
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --reload --port 8000
```

### 2. Run Frontend (React + TypeScript)
```powershell
cd frontend
npm run dev
```

### 3. Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
