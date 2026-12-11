# Agentix_1 — Multimodal AI Agent for Emergency Department Triage and Clinical Prioritization

**Team:** Mohamed Nafii, Badr Martaj  
**Category:** Agentic Artificial Intelligence (Healthcare & Emergency Medicine)  
**Architecture:** Single-Orchestrator Tool-Using AI Agent with Human-in-the-Loop Oversight  

> **Clinical Safety & Prototype Notice:**  
> `Agentix_1` (`EmergencyTriageAgent`) is a **clinical decision-support prototype**. It does **not** independently diagnose patients, prescribe treatments, or finalize real-world triage priorities. All protocols in `knowledge_base/` are synthetic/educational prototype references, and every assessment requires explicit validation by an authorized healthcare professional.

> **Known Model & Evaluation Limitations:**  
> Optional `ClinicalBERT` (`samrawal/bert-base-uncased_clinical-ner`) is an **English-only** checkpoint, so **French NLP uses deterministic extraction**. Optional `DenseNet-121` (`densenet121-res224-all`) outputs **raw, uncalibrated scores** (not clinical probabilities), and real-model verification on a **synthetic phantom image** does not establish diagnostic accuracy. **No CT/MRI or nnU-Net diagnostic model is available** (`inference_status="unavailable"`).

> **Phase 3 — Clinical Evaluation & Reliability (`evaluation/`):**  
> Reproducible evaluation pipelines (`evaluation/run_phase3_evaluation.py`, `evaluation/metrics.py`) verify `TOOL_01` on controlled EN/FR vignettes (evaluated separately), `TOOL_02` against independent `RCP-NEWS2-2017` reference cases (`5/5` exact match), and structured failure/uncertainty cases (`tests/test_phase3_evaluation.py`). **External imaging dataset evaluation (e.g., CheXpert/MIMIC-CXR) and clinical validation remain `NOT PERFORMED`.**

> **Full Guides:**  
> - **[Full Project Report (Status, Tests, Requirements & Recommendations)](docs/PROJECT_REPORT.md)** — complete summary of what was built, observed test/verification results, and next steps.  
> - **[Business Intelligence, User Guide & All 8 Use Cases](docs/USER_AND_BUSINESS_GUIDE.md)** — roles, UI walkthrough, and concrete clinical scenarios.  
> - **[Tools Reference (`TOOL_01`–`TOOL_08`)](docs/TOOLS_REFERENCE.md)** — implementation details, trigger logic, and input/output examples for every tool.  
> - **[Production & Real-World Readiness Roadmap](docs/PRODUCTION_ROADMAP.md)** — security, PostgreSQL checkpoints, FHIR/PACS interoperability, ML validation, and regulatory rollout plan.

---

## Table of Contents
1. [Full Project Report (Separate Page)](docs/PROJECT_REPORT.md)
2. [Business Intelligence, User Guide & Use Cases (Separate Page)](docs/USER_AND_BUSINESS_GUIDE.md)
3. [Specialized Tools Reference `TOOL_01`–`TOOL_08` (Separate Page)](docs/TOOLS_REFERENCE.md)
4. [Production & Real-World Readiness Roadmap (Separate Page)](docs/PRODUCTION_ROADMAP.md)
5. [What Problem Does Agentix_1 Solve?](#what-problem-does-agentix_1-solve)
6. [Why an Agentic AI System (Not Just a Chatbot or Classifier)?](#why-an-agentic-ai-system-not-just-a-chatbot-or-classifier)
7. [System Architecture](#system-architecture)
8. [Workflow & Conditional Execution](#workflow--conditional-execution)
9. [The 8 Specialized Tools (`TOOL_01`–`TOOL_08`)](#the-8-specialized-tools-tool_01tool_08)
10. [Walkthrough: Example Scenario `P001`](#walkthrough-example-scenario-p001)
11. [Safety Controls & Clinical Guardrails](#safety-controls--clinical-guardrails)
12. [Human-in-the-Loop (HITL) Validation](#human-in-the-loop-hitl-validation)
13. [Project Structure](#project-structure)
14. [API Endpoints](#api-endpoints)
15. [Getting Started (Local Setup)](#getting-started-local-setup)
16. [Running Tests & Frontend Build](#running-tests--frontend-build)

---

## What Problem Does Agentix_1 Solve?

Emergency departments receive patients with diverse symptoms, medical histories, and levels of clinical urgency. Triage staff must rapidly:
- Combine unstructured patient descriptions, triage notes, and numerical vital signs.
- Catch subtle or critical warning signs without overlooking incomplete measurements.
- Consult approved clinical protocols consistently under time pressure.
- Produce structured, explainable documentation with a full audit trail.

`Agentix_1` acts as an **intelligent workflow orchestrator** that prepares an evidence-based, explainable triage summary and proposed priority assessment while leaving every clinical decision under qualified human supervision.

---

## Why an Agentic AI System (Not Just a Chatbot or Classifier)?

In a traditional ML classifier or single-prompt chatbot, patient inputs go into one prompt or model and a triage label comes out without verification, protocol citations, or safety guarantees.

In `Agentix_1`:
- **The LLM is the bounded reasoning & planning component**, not the diagnostic oracle.
- **Specialized tools** (NLP extraction, deterministic vital sign validation, RAG retrieval over approved protocols, hybrid clinical risk assessment, report generation, record management, and escalation notification) perform the actual clinical data processing.
- **Conditional orchestration** (powered by **LangGraph**) decides *which* tools are needed for a given patient, skips irrelevant ones, detects contradictions, tracks missing measurements without inventing defaults, recovers gracefully from tool failures, and pauses for mandatory clinician approval.

---

## System Architecture

```mermaid
flowchart TB
    UI["User Interface (React + TypeScript)"] -->|"Patient Intake & Validation Actions"| API["FastAPI Backend (/api/triage, /api/patients, /api/reports)"]
    API --> ORCH["Single Orchestrator: EmergencyTriageAgent (LangGraph)"]
    ORCH <-->|"Tool Selection & Bounded Synthesis"| LLM["LLM Reasoning Service (OpenAI / Gemini / Ollama / Deterministic Fallback)"]
    ORCH -->|"Structured Pydantic I/O"| TOOLS["Specialized Tool Layer (TOOL_01 - TOOL_08)"]
    ORCH -->|"After Every Tool"| SAFETY["Deterministic Safety & Validation Layer (clinical_guardrails.py)"]
    SAFETY -->|"Immediate Red-Flag Alert"| ESC["TOOL_08: Escalation & Audit Trail"]
    TOOLS <-->|"Protocol Search"| KB["Clinical Knowledge Base (knowledge_base/)"]
    TOOLS <-->|"Encounter Read / Write"| DB["Database (SQLAlchemy: SQLite dev / PostgreSQL prod)"]
```

### Key Layers
- **Frontend (`frontend/`)**: React + TypeScript application with 4 views:
  - **Patient Intake**: Multimodal form for symptoms, clinical notes, history, and vital signs (includes a one-click **Load Scenario P001** button).
  - **Agent Trace & Alerts**: Displays the orchestrator's step-by-step execution plan, each tool's inputs/outputs/status, and real-time escalation alerts.
  - **Clinical Report & HITL**: Displays the explainable report (symptoms, observations, warning signs, missing information, RAG protocol citations) and clinician review controls.
  - **Dashboard**: Lists recent encounters, active escalation alerts, and backend status.
- **Backend (`backend/app/`)**: FastAPI + LangGraph orchestrator + Pydantic v2 schemas + async SQLAlchemy persistence + audit logging.
- **Knowledge Base (`knowledge_base/`)**: Versioned JSON protocol documents indexed at startup for grounded Retrieval-Augmented Generation (RAG).

---

## Workflow & Conditional Execution

The LangGraph workflow (`backend/app/agents/workflow.py`) executes as a stateful graph over `TriageState`:

```mermaid
flowchart TD
    START(["START"]) --> INTAKE["intake_node (TOOL_06 Read)"]
    INTAKE --> ORCH["orchestrator_node (Select Next Relevant Tool)"]

    ORCH -->|"Unstructured text / symptoms"| NLP["nlp_node (TOOL_01)"]
    ORCH -->|"Vital signs provided"| VITALS["vitals_node (TOOL_02)"]
    ORCH -->|"Clinical context ready"| RAG["rag_node (TOOL_04)"]
    ORCH -->|"Structured findings ready"| RISK["risk_node (TOOL_05)"]
    ORCH -->|"Image present & non-urgent"| IMAGE["image_node (TOOL_03)"]
    ORCH -->|"Analysis complete or max steps"| REPORT["report_node (TOOL_07)"]

    NLP --> SAFETY["safety_gate_node (Deterministic Guardrails)"]
    VITALS --> SAFETY
    RAG --> SAFETY
    RISK --> SAFETY
    IMAGE --> SAFETY

    SAFETY -->|"Critical rule triggered"| ESC["escalation_node (TOOL_08 Immediate Alert)"]
    ESC --> ORCH
    SAFETY -->|"No new critical trigger"| ORCH

    REPORT --> HITL["human_validation_node (LangGraph interrupt)"]
    HITL -->|"Request_additional_information"| ORCH
    HITL -->|"Approve / Modify / Reject"| DOC["documentation_node (TOOL_06 Write)"]
    DOC --> END(["END"])
```

---

## The 8 Specialized Tools (`TOOL_01`–`TOOL_08`)

| ID | Tool Name | File | Purpose & Behavior |
| :--- | :--- | :--- | :--- |
| **TOOL_01** | **Medical NLP Extractor** | `backend/app/tools/medical_nlp_tool.py` | Bilingual (EN/FR) Clinical NER & terminology normalization (`SNOMED-CT`, `ICD-10-CM`, `RxNorm`) with clause/coordination negation scope, temporal classification (`current`, `historical`, `resolved`, `unknown`), heuristic confidence + `requires_human_review`, optional `samrawal/bert-base-uncased_clinical-ner` (`ClinicalBERT`), and optional OpenAI/Gemini/Ollama LLM NER. |
| **TOOL_02** | **Vital Signs Analyzer** | `backend/app/tools/vital_signs_tool.py` | **100% deterministic.** Explicit unit conversion (`F → C`, `kPa → mmHg`), PALS pediatric/adult/pregnancy pathways, official `RCP-NEWS2-2017` (Scale 1/2, supplemental O2, AVPU, `<16y` & missing-age guards), timestamped trend analysis, and HL7 FHIR R4 / HL7v2 ORU ingestion (`POST /api/triage/device-ingest`). |
| **TOOL_03** | **Medical Image Analyzer** | `backend/app/tools/medical_image_tool.py` | **Preprocessing + Optional DenseNet-121.** PNG/JPEG corruption & EXIF/aspect-ratio preprocessing, DICOM (`pydicom`) `MONOCHROME1`/VOI LUT/CT HU windowing/MRI z-score normalization, optional `torchxrayvision` DenseNet-121 (`densenet121-res224-all`), `POST /api/triage/upload-image`, and PACS DICOMweb client (`QIDO-RS`, `WADO-RS`, `STOW-RS`). |
| **TOOL_04** | **Medical Knowledge Retrieval** | `backend/app/tools/medical_rag_tool.py` | Hybrid **Okapi BM25 + Biomedical Concept Embeddings + Reciprocal Rank Fusion (RRF)** (`embedding_service.py` + `medical_protocol_service.py`) over `knowledge_base/`, returning grounded passages, document IDs, versions, and approval status. |
| **TOOL_05** | **Clinical Risk Assessment Engine** | `backend/app/tools/risk_assessment_tool.py` | Standardized **NEWS2** + **qSOFA** clinical scoring + deterministic red-flag rules, with optional externally validated ML model loading (`scripts/train_risk_model.py` + `risk_model_service.py`). Never imputes missing vitals and always returns `assessment="requires_professional_review"`. |
| **TOOL_06** | **Patient Record Manager** | `backend/app/tools/patient_record_tool.py` | Reads prior patient encounter history at intake and writes validated reports, tool traces, and human decisions to SQLAlchemy (`encounters` and `audit_logs` tables). |
| **TOOL_07** | **Triage Report Generator** | `backend/app/tools/report_generator_tool.py` | Uses Jinja2 + Pydantic + bounded LLM/template synthesis to assemble an explainable `ClinicalTriageReport` containing symptoms, observations, warning signs, missing info, contradictions, protocol citations, tool failures, and `validation_status="pending_human_review"`. |
| **TOOL_08** | **Clinical Escalation & Notification** | `backend/app/tools/escalation_tool.py` | Dispatches immediate alerts (`CRITICAL` / `HIGH` / `MODERATE`) with evidence and audit references when deterministic safety rules trigger, surfacing them in the API (`/api/triage/alerts`, `/api/triage/ws/alerts`) and UI Alert Panel. |

---

## Walkthrough: Example Scenario `P001`

Given the built-in `P001` scenario:
- **Patient:** `P001`, Age `58`, Sex `M`
- **Symptoms:** `Chest pain`, `Difficulty breathing`
- **Vital Signs:** `heart_rate = 115`, `oxygen_saturation = 91`, while `blood_pressure`, `body_temperature`, and `respiratory_rate` are `null` (unavailable).

**What `EmergencyTriageAgent` does step-by-step:**
1. **Intake (`TOOL_06`):** Initializes encounter `ENC-...`, logs `ENCOUNTER_INTAKE_STARTED`, and checks prior authorized records.
2. **NLP Extraction (`TOOL_01`):** Extracts `Chest pain` and `Difficulty breathing`, flagging both as warning signs.
3. **Vital Signs Validation (`TOOL_02`):** Validates `HR = 115 bpm` (elevated) and `SpO2 = 91%` (low oxygen saturation / hypoxemia), and explicitly lists `Blood pressure`, `Temperature`, and `Respiratory rate` under `missing_measurements`.
4. **Deterministic Safety Gate (`TOOL_08`):** `clinical_guardrails.py` triggers `RED_FLAG_HYPOXEMIA` (`SpO2 <= 92%`), `RED_FLAG_CHEST_PAIN_DYSPNEA`, and `RED_FLAG_TACHYCARDIA_WITH_CARDIOPULMONARY_SYMPTOMS` immediately—setting `safety_status = "urgent_human_assessment_required"` and dispatching a `CRITICAL` alert without waiting on optional tools or LLM consensus.
5. **Knowledge Retrieval (`TOOL_04`):** Retrieves grounded passages from `PROTO_CARDIO_001` (*Acute Chest Pain and Suspected Acute Coronary Syndrome Triage Protocol*) and `PROTO_RESP_002` (*Acute Respiratory Distress and Hypoxemia Triage Protocol*).
6. **Risk Assessment (`TOOL_05`):** Documents risk factors (`Age >= 50`, chest pain, respiratory distress), critical alerts, advisory risk score, and insufficient-evidence flags for the missing vitals.
7. **Report Generation (`TOOL_07`):** Generates an explainable report marked `validation_status = "pending_human_review"` and `proposed_priority = "requires_professional_assessment"`.
8. **Human Validation Gate:** Execution pauses until a clinician reviews and validates the report.

---

## Safety Controls & Clinical Guardrails

- **Missing Data Is Never Treated as Normal:** Unprovided vital signs stay `None` throughout the pipeline and appear in `missing_information`.
- **Escalation Independent of LLM:** `evaluate_clinical_guardrails()` in `backend/app/safety/clinical_guardrails.py` enforces deterministic thresholds (`SpO2 <= 92%`, `SBP < 90 mmHg`, `HR >= 130` or `<= 40`, chest pain + dyspnea, acute neurological keywords).
- **Contradiction Detection:** `detect_clinical_contradictions()` checks for conflicts (e.g., patient denies fever while measured temperature indicates fever).
- **Zero-Crash Tool Resilience:** Any tool exception is caught, recorded in `tool_trace` (`status="failed"`) and `errors`, and surfaced in `tool_failures` on the final report.
- **Role-Based Validation & Audit Logs:** Only authorized clinical roles (`emergency_physician`, `triage_nurse`, `charge_nurse`, `attending_physician`, `clinician`) can submit HITL validation actions (`403 Forbidden` otherwise), and actions are recorded in `audit_sink` and `audit_logs`.

---

## Human-in-the-Loop (HITL) Validation

At `human_validation_node`, LangGraph's `interrupt()` suspends the encounter thread and awaits a clinician decision via `POST /api/triage/encounters/{encounter_id}/validate`:

- **`Approve`**: Marks the report `approved` and persists the encounter (`TOOL_06`).
- **`Modify`**: Updates `proposed_priority` to the clinician's `modified_priority`, marks `modified`, and persists.
- **`Reject`**: Marks the report `rejected` with clinician notes and persists.
- **`Request_additional_information`**: Merges newly supplied vitals/notes into `TriageState`, resets derived analyses, and **loops back to `orchestrator_node`** to re-run tools and safety guardrails with the updated clinical picture.

---

## Project Structure

```text
Agent/
├── .env.example
├── .gitignore
├── pytest.ini
├── README.md
├── backend/
│   ├── requirements.txt                   # Core lightweight dependencies
│   ├── requirements-nlp.txt               # Optional BioClinicalBERT / Transformers
│   ├── requirements-imaging.txt           # Optional PyTorch / TorchXRayVision / MONAI / decoders
│   ├── requirements-all-ai.txt            # Combined core + optional AI dependencies
│   └── app/
│       ├── main.py                        # FastAPI entrypoint & lifespan initialization
│       ├── config.py                      # Pydantic settings (LLM, DB, RBAC, AI flags, PACS)
│       ├── agents/
│       │   ├── agent_state.py             # Typed LangGraph TriageState
│       │   ├── agent_prompts.py           # Bounded orchestrator system prompt
│       │   ├── workflow.py                # LangGraph nodes, conditional edges & HITL
│       │   └── triage_agent.py            # EmergencyTriageAgent service wrapper
│       ├── tools/                         # TOOL_01 through TOOL_08
│       ├── services/
│       │   ├── llm_service.py             # OpenAI / Gemini / Ollama / deterministic fallback
│       │   ├── clinical_terminology_service.py # EN/FR Clinical NER + SNOMED-CT/ICD-10/RxNorm
│       │   ├── clinical_bert_service.py   # Optional HuggingFace BioClinicalBERT NER
│       │   ├── clinical_scores_service.py # Official RCP-NEWS2-2017 (Scale 1/2) & qSOFA
│       │   ├── device_integration_service.py # HL7 FHIR R4 & HL7v2 ORU parsers
│       │   ├── medical_imaging_service.py # PNG/JPEG/DICOM/CT/MRI preprocessing & DenseNet-121
│       │   ├── pacs_service.py            # PACS DICOMweb client (QIDO-RS, WADO-RS, STOW-RS)
│       │   ├── risk_model_service.py      # External validated risk model loader
│       │   ├── embedding_service.py       # Hybrid Okapi BM25 + Biomedical Embeddings + RRF
│       │   └── medical_protocol_service.py# Knowledge base loader & retriever
│       ├── models/                        # Pydantic request/output/report schemas
│       ├── database/                      # SQLAlchemy async engine, ORM, repository
│       ├── api/                           # FastAPI routers (patients, triage, reports)
│       └── safety/                        # Deterministic guardrails, validation, audit
├── frontend/
│   ├── package.json
│   ├── vite.config.ts                     # Proxies /api, /ws, and /health to :8000
│   └── src/
│       ├── App.tsx
│       ├── types.ts
│       ├── api/client.ts
│       ├── styles/                        # Blueprint design tokens & CSS grid workstation
│       ├── pages/                         # Dashboard, PatientIntake, TriageResults, ClinicalReport, SystemActivity
│       └── components/                    # Sidebar, TopHeader, PatientForm, VitalSignsPanel, AgentExecutionTrace, AlertPanel, ReportViewer, ui/
├── knowledge_base/
│   ├── approved_triage_protocols/         # Synthetic chest pain & respiratory protocols
│   ├── clinical_guidelines/               # Synthetic sepsis screening guideline
│   └── medical_reference_documents/       # Synthetic acute neuro/stroke reference
├── scripts/
│   └── train_risk_model.py                # External de-identified ED dataset calibration/training CLI
└── tests/
    ├── conftest.py
    ├── test_agent_workflow.py             # P001 end-to-end, HITL loop, tool failure, API tests
    ├── test_tool_selection.py             # Conditional routing & urgent imaging deferral
    ├── test_nlp_tool.py                   # 10 negation cases, temporal, terminology, ClinicalBERT
    ├── test_vital_signs.py                # Units, PALS/adult/pregnancy, RCP NEWS2, trends, FHIR/HL7v2
    ├── test_image_tool.py                 # PNG/JPEG/DICOM/CT/MRI, DenseNet-121, upload, PACS
    ├── test_rag.py                        # Hybrid BM25 + biomedical concept retrieval
    ├── test_risk_assessment.py            # NEWS2/qSOFA, guardrails & missing-vitals handling
    ├── test_safety.py                     # Guardrails, contradictions, RBAC
    └── test_real_models_integration.py    # Non-mocked 4-mode workflow tests (ClinicalBERT + DenseNet-121)
```

---

## API Endpoints

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Prototype runtime status, active LLM mode, and indexed protocol passage count. |
| `GET /api/patients/sample/p001` | Returns the synthetic `P001` intake payload for demonstration. |
| `GET /api/patients/{patient_id}/history` | Retrieves prior stored encounters for a patient. |
| `POST /api/triage/run` | Starts `EmergencyTriageAgent` workflow up to the HITL validation pause. |
| `POST /api/triage/device-ingest` | Parses HL7 FHIR R4 Observations or HL7v2 ORU^R01 monitor feeds and runs triage. |
| `POST /api/triage/upload-image` | Uploads PNG/JPEG/DICOM medical images with size/corruption checks and `TOOL_03` preprocessing. |
| `POST /api/triage/encounters/{encounter_id}/validate` | Resumes the encounter with `Approve`, `Modify`, `Reject`, or `Request_additional_information`. |
| `GET /api/triage/encounters` | Lists recent encounters for the monitoring dashboard. |
| `GET /api/triage/encounters/{encounter_id}` | Returns live or persisted state for an encounter. |
| `GET /api/triage/alerts` | Lists recent clinical escalation alerts dispatched by `TOOL_08`. |
| `WS /api/triage/ws/alerts` | WebSocket endpoint streaming escalation alerts. |
| `GET /api/reports/{encounter_id}` | Fetches the generated clinical triage report and trace. |
| `GET /api/reports/{encounter_id}/audit` | Returns the encounter's audit trail events. |

---

## Getting Started (Local Setup)

### Prerequisites
- **Python 3.11+** (verified on Python 3.14.2)
- **Node.js 18+** and **npm** (verified on Node v22.13.0)

### 1. Backend Setup

**Lightweight Core Installation (works offline without downloading large ML weights):**
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

**Optional Heavyweight AI Models (CPU or CUDA):**
- **ClinicalBERT NER (`samrawal/bert-base-uncased_clinical-ner`):**
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r backend\requirements-nlp.txt
  ```
- **Chest X-Ray DenseNet-121 (`densenet121-res224-all`) & DICOM decoders:**
  ```powershell
  .\.venv\Scripts\python.exe -m pip install -r backend\requirements-imaging.txt
  ```
- **All AI dependencies together:** `.\.venv\Scripts\python.exe -m pip install -r backend\requirements-all-ai.txt` *(for CUDA GPU, install the matching PyTorch CUDA wheel from https://pytorch.org/get-started/locally/ first)*.

*(Optional)* Configure `.env` by copying `.env.example`:
```ini
AGENTIX_LLM_PROVIDER=auto
AGENTIX_ENABLE_CLINICAL_BERT=false
AGENTIX_CLINICAL_BERT_MODEL=samrawal/bert-base-uncased_clinical-ner
AGENTIX_ENABLE_IMAGING_MODELS=false
AGENTIX_IMAGING_CHECKPOINT=densenet121-res224-all
# AGENTIX_PACS_DICOMWEB_URL=https://pacs.example.org/dicom-web
```

Start the FastAPI backend:
```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --reload --port 8000
```

### 2. Frontend Setup
```powershell
cd frontend
npm install
npm run dev
```
Open the Vite URL shown in the terminal (default `http://localhost:5173`). Vite automatically proxies `/api` and `/health` requests to `http://127.0.0.1:8000`.

---

## Running Tests & Frontend Build

### Backend Test Suite (`pytest`)
```powershell
.\.venv\Scripts\pytest.exe -v
```
Covers all **46** unit and integration tests across Clinical NER/negation/temporal/ClinicalBERT (`TOOL_01`), explicit units/RCP NEWS2/pediatric/pregnancy/trends/FHIR/HL7v2 (`TOOL_02`), PNG/JPEG/DICOM/CT/MRI/DenseNet-121/PACS (`TOOL_03`), hybrid BM25+biomedical RAG (`TOOL_04`), NEWS2/qSOFA risk scoring (`TOOL_05`), deterministic guardrails, FastAPI endpoints, and 4 real-model integration modes.

### Frontend Type-Check & Production Bundle
```powershell
cd frontend
npm run build
```
