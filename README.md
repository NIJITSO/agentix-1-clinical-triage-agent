# Agentix_1 — One Triage Agent That Observes, Decides, Asks and Checks

**Team:** Mohamed Nafii, Badr Martaj
**Category:** Agentic Artificial Intelligence (Healthcare & Emergency Medicine)
**Architecture:** One orchestrator agent + deterministic safety layer outside the agent + human-in-the-loop approval

> **Clinical Safety & Prototype Notice**
> `Agentix_1` is a **clinical decision-support prototype**. It does not diagnose, prescribe, or set a final triage priority. All protocols in `knowledge_base/` are synthetic and educational. Every encounter needs validation by an authorized clinician.

> **What is not done, and is not claimed:** no hospital system is connected, no device feed is
> live, no CT/MRI model is used, no external ML risk model is loaded, and no clinical
> validation was performed. See [Future Work](docs/FUTURE_WORK.md).

---

## Run as a standalone workstation

Use the [standalone guide](docs/STANDALONE.md) to install the built UI and API together, choose a local or hosted planner, and back up or recover the workstation. The standalone profile starts with an empty queue and disables synthetic scenario loading.

## What the agent does

The agent is not a fixed pipeline. After each step it reads the clinical picture: symptoms,
available measurements, missing measurements, contradictions, warning signs and protocol hits
(no patient name, no patient ID). Then it chooses one of these actions:

1. **Run a tool** — medical NLP, protocol search, or risk assessment.
2. **Skip a tool** — if the findings make it unnecessary.
3. **Repeat the protocol search** with a better clinical query.
4. **Ask one follow-up question** — for example blood pressure when chest pain has no blood
   pressure recorded. It waits for the answer, then reassesses.
5. **Stop and generate the report.**

The decisions are visible in the UI: what the agent knew, what it chose, and why.

See the [three-patient dashboard demo](docs/USER_AND_BUSINESS_GUIDE.md#three-patient-queue-demo) for a browser walkthrough of how new vitals change the queue.

### Safety is outside the agent

These always run, whatever the agent decides:

- **Vital-sign analysis (TOOL_02)** runs in a mandatory safety node before the agent's first choice and after every tool.
- **Red-flag rules** (`backend/app/safety/clinical_guardrails.py`) run in the same node.
- **Escalation (TOOL_08)** fires immediately on a critical rule, before any optional work.
- **Clinician approval** is a LangGraph `interrupt()` that the agent cannot skip.

The agent can never remove, skip or delay these steps.

### The report is checked before a clinician sees it

`backend/app/safety/report_verifier.py` checks every statement in the report against:

1. the patient input,
2. a tool result,
3. a retrieved protocol.

Each symptom, observation, warning sign, missing item and protocol citation must match a source.
The bounded summary must not add a clinical term, a diagnosis or a number that is not in the
evidence. If a statement fails, the report is sent back **once** and regenerated with the
template explanation. The verdict (claims checked, unsupported statements) is shown in the UI.

---

## The negation fix (done first)

Deterministic clinical NER was missing several negation forms. These are now covered and tested
in `tests/test_nlp_tool.py`:

| Text | Before | After |
| :--- | :--- | :--- |
| "The patient did not have chest pain." | symptom | negated |
| "Patient has not had any fever." | symptom | negated |
| "Chest pain is absent." | symptom | negated |
| "The patient is not short of breath." | not detected | negated |
| "Je n'ai pas de fièvre et je tousse." | cough swallowed by French negation | fever negated, cough positive |
| "Chest pain is not severe." | would negate chest pain | chest pain stays positive |

---

## Workflow

```mermaid
flowchart TD
    START([START]) --> INTAKE["intake_node (TOOL_06 read)"]
    INTAKE --> SAFETY["safety_gate_node (MANDATORY: TOOL_02 vitals + red flags + TOOL_08)"]
    SAFETY --> ORCH["orchestrator_node (observations -> choose action)"]

    ORCH -->|"run tool"| NLP["nlp_node (TOOL_01)"]
    ORCH -->|"run tool"| RAG["rag_node (TOOL_04, optional refined query)"]
    ORCH -->|"run tool"| RISK["risk_node (TOOL_05)"]
    ORCH -->|"ask question"| ASK["follow_up_question_node (interrupt + wait)"]
    ORCH -->|"stop"| REPORT["report_node (TOOL_07)"]

    NLP --> SAFETY
    RAG --> SAFETY
    RISK --> SAFETY
    ASK -->|"answer merged -> vitals re-analysed"| SAFETY

    REPORT --> VERIFY["verify_node (input / tool / protocol support)"]
    VERIFY -->|"unsupported, first retry"| REPORT
    VERIFY -->|"supported or second attempt"| HITL["human_validation_node (interrupt)"]
    HITL -->|"Request additional information"| SAFETY
    HITL -->|"Approve / Modify / Reject"| DOC["documentation_node (TOOL_06 write)"]
    DOC --> END([END])
```

---

## Agent vs the fixed pipeline

The offline benchmark compares the adaptive rule planner with `AGENTIX_AGENT_MODE=baseline`.
Both use the same deterministic safety layer. The portfolio and hosted profiles require an LLM
and reject baseline requests.

Reproduce with:

```powershell
.\.venv\Scripts\python.exe evaluation\run_agent_evaluation.py
```

Observed result on the 7 scripted cases (`evaluation/results/agent_vs_pipeline_results.json`):

| Metric | Baseline pipeline | Agent |
| :--- | ---: | ---: |
| Missed urgent cases | 2 | **0** |
| Urgent detection rate | 0.71 | **1.00** |
| Questions asked | 0 | 6 |
| Useful questions | 0 | 5 |
| Tool calls per case | 6.43 | 7.57 |
| Mean response time | 40.9 ms | 57.9 ms |
| Mean vital completeness | 0.57 | **0.71** |
| Reports verified | 7/7 | 7/7 |

The two missed cases are urgent **only because the missing measurement was obtained**. The agent
asked for blood pressure (82/50 mmHg) and respiratory rate (30/min) and then reassessed; the
baseline never asked. These are scripted records, not a clinical trial.

---

## Project structure (core only)

```text
backend/app/
├── main.py                         # FastAPI entrypoint
├── config.py                       # Provider, agent mode, max follow-up questions
├── agents/
│   ├── workflow.py                 # Safety node, orchestrator, question node, verify, HITL
│   ├── agent_observations.py       # What the agent knows + the choices it may take
│   ├── agent_state.py              # TriageState
│   ├── agent_prompts.py            # Bounded orchestrator prompt
│   └── triage_agent.py             # Service wrapper (agent / baseline modes)
├── safety/
│   ├── clinical_guardrails.py      # Deterministic red-flag rules
│   ├── data_validation.py          # Plausibility + contradiction detection
│   ├── report_verifier.py          # Claim verification
│   └── audit.py                    # Audit trail + role check
├── services/
│   ├── llm_service.py              # LLM decision + deterministic rule-based agent
│   ├── clinical_terminology_service.py  # EN/FR NER, negation, terminology
│   ├── clinical_scores_service.py  # RCP-NEWS2-2017, qSOFA
│   ├── medical_protocol_service.py # Protocol index
│   └── embedding_service.py        # Hybrid BM25 + embeddings + RRF
├── tools/                          # TOOL_01, TOOL_02, TOOL_04, TOOL_05, TOOL_06, TOOL_07, TOOL_08
├── models/                         # Pydantic schemas
├── database/                       # Async SQLAlchemy
└── api/                            # patients, triage, reports

frontend/src/
├── components/AgentDecisionTrace.tsx      # What it knew, chose and why + verification
├── components/FollowUpQuestionCard.tsx    # Answer the agent's question
├── pages/TriageResults.tsx                # Question, decision trace, evidence
└── ...
evaluation/
├── run_agent_evaluation.py         # Agent vs baseline
├── run_phase3_evaluation.py        # TOOL_01 and TOOL_02 checks
└── results/
```

---

## API

| Method & path | Description |
| :--- | :--- |
| `GET /health` | Runtime status, reasoning mode, indexed protocol count (open) |
| `GET /api/patients/sample/p001` | Synthetic P001 intake payload (open) |
| `GET /api/patients/scenarios` | Synthetic scenario list (open) |
| `GET /api/patients/{id}/history` | Prior stored encounters. Needs `Authorization: Bearer <clinician token>` |
| `POST /api/triage/run?mode=agent\|baseline` | Run until a follow-up question or the clinician checkpoint. Needs token |
| `POST /api/triage/run/stream` | Same run, streamed as newline-delimited JSON progress events. Needs token |
| `POST /api/triage/upload-image` | Store one intake image. Needs token |
| `POST /api/triage/encounters/{id}/answer` | Answer the open follow-up question; the agent reassesses. Needs token |
| `POST /api/triage/encounters/{id}/answer/stream` | Same reassessment, streamed as progress events. Needs token |
| `POST /api/triage/encounters/{id}/validate` | `Approve`, `Modify`, `Reject`, `Request_additional_information`. Needs `Authorization: Bearer <clinician token>` |
| `POST /api/triage/encounters/{id}/validate/stream` | Same decision, streamed as progress events. Same token required |
| `GET /api/triage/encounters` | Up to 50 active encounters ordered by safety status, then earliest arrival. Needs token |
| `GET /api/triage/encounters/{id}` | Live or persisted encounter. Needs token |
| `POST /api/triage/encounters/{id}/complete` | Complete a reviewed encounter and remove it from the active queue. Needs a clinician token |
| `GET /api/triage/alerts` | Escalation alerts. Needs token |
| `POST /api/triage/alerts/{audit_reference}/claim` | Claim an unassigned alert as the signed-in clinician. Needs token |
| `POST /api/triage/alerts/{audit_reference}/acknowledge` | Record acknowledgment by the clinician who claimed the alert. Needs token |
| `WS /api/triage/ws/alerts` | Sends an alert snapshot on connection and after each client message. Needs `?token=<clinician token>` |
| `GET /api/reports/{id}` | Report and trace. Needs token |
| `GET /api/reports/{id}/audit` | Audit events. Needs token |
| `POST /api/knowledge/documents` | Ingest a PDF, DOCX or TXT as `pending_review` RAG chunks. Needs token |
| `GET /api/knowledge/documents` | List knowledge-base documents and approval status. Needs token |
| `POST /api/knowledge/documents/{id}/approve` | Clinician review: flip `pending_review` to `approved_protocol`. Needs token |

`GET /health`, the synthetic sample/scenario routes and `GET /api/system/models` stay open so the app can load. Every route that starts, changes, reads or validates an encounter needs a clinician token.

---

## Run the portfolio demo

Use Python 3.12 or newer, Node.js 22, and [Ollama](https://ollama.com/download). The demo uses synthetic patients, a local Qwen planner, and MCP tools. Download the model once. The app then runs without an API key. See [Local LLM Setup](docs/LOCAL_LLM_SETUP.md).

From the repository root, start the API in a PowerShell terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
ollama pull qwen3:1.7b
$env:AGENTIX_LLM_PROVIDER = 'ollama'
$env:AGENTIX_LLM_MODEL = 'qwen3:1.7b'
$env:AGENTIX_REQUIRE_LLM_PLANNER = 'true'
$env:AGENTIX_ENABLE_LOCAL_MODELS = 'false'
$env:AGENTIX_ENABLE_IMAGING_MODELS = 'false'
$env:AGENTIX_ENABLE_MCP_TOOLS = 'true'
$env:AGENTIX_REQUIRE_AUTH_HEADERS = 'true'
$env:AGENTIX_CLINICIAN_TOKENS = 'portfolio-demo-token:DEMO-CLINICIAN:emergency_physician'
.\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

From the repository root, start the frontend in a second terminal.

```powershell
cd frontend
npm ci
npm run dev
```

Open [the local app](http://localhost:5173), enter `portfolio-demo-token` in **Clinician token**, and press Enter. Follow the [three-patient walkthrough](docs/USER_AND_BUSINESS_GUIDE.md#three-patient-queue-demo) to see the queue change after reassessment.

### Clinician sign-in (prototype tokens)

Every route that touches an encounter needs a verified bearer token: run, upload,
answer, validate, read, list, reports, audit, patient history and alerts.
The server reads the token map from `AGENTIX_CLINICIAN_TOKENS` as comma-separated
`token:actor_id:role` entries:

```
AGENTIX_REQUIRE_AUTH_HEADERS=true
AGENTIX_CLINICIAN_TOKENS=demo-physician-token:DR-DEMO-01:emergency_physician,demo-nurse-token:NURSE-DEMO-01:triage_nurse
```

In the app, type the token in the **Clinician token** field in the top bar (or in
**Clinician Access Token** on the report page). The server sets the reviewer ID and role
from the token and ignores those fields in the request body.
CORS allows only `AGENTIX_CORS_ALLOW_ORIGINS` (default `http://localhost:5173,http://127.0.0.1:5173`).

These tokens are static strings set by the server operator. They have no expiry, no
revocation and no audit of who holds them. To change a token, edit the setting and
restart the server. This is a demo access gate, not hospital SSO and not real
authentication. The sample data routes stay open on purpose.

### Knowledge-base document ingestion

The **Model Stack** page has a small **Knowledge Base Documents (RAG)** panel. Upload a PDF,
DOCX or TXT file with a title and category, plus the clinician token. Text extraction and
chunking run on the CPU (PDF via `pypdf`, DOCX via `python-docx`, TXT passthrough). Chunks
follow sentence boundaries, are about 250 words with about 15% overlap, and keep their page
number as `[Page N]` in the passage.

New documents always enter the same RAG index as `pending_review` and are written to
`knowledge_base/pending_review/`. They do not count as protocol evidence for the report
until a clinician clicks **Approve**. A citation to a pending document is flagged as an
**unreviewed source** by the report verifier. Embedding runs through the existing
`model_registry.embed()` path in batches of 8 (`AGENTIX_EMBEDDING_BATCH_SIZE`). If the
embedding model is unavailable, BM25 + concept vectors still index and retrieve the
document. Scanned PDF pages with no text layer are skipped with an explicit `not extracted`
note; no OCR model is loaded.

### How the LLM planner runs

The agent submits the case observations and currently available choices to Ollama. The model
returns a concrete tool, follow-up question, search refinement, or report decision. The app
validates the choice and shows the provider, model, checked observations, and the purpose of the selected action in **Agent Decision Trace**.
An unavailable model or invalid choice pauses the encounter. Use **Retry LLM planner** once the
model is available. Safety checks and clinician review still run independently.

For a hosted deployment, set `AGENTIX_LLM_PROVIDER=openai`, `AGENTIX_LLM_MODEL=gpt-4.1-mini-2025-04-14`,
and inject `AGENTIX_OPENAI_API_KEY` into the backend. Keep `AGENTIX_REQUIRE_LLM_PLANNER=true`.
See [local and hosted setup](docs/LOCAL_LLM_SETUP.md).

### Demo path (the best one)

1. **Patient Intake** → **Load Scenario P001** → **Run Triage Assessment**.
2. The safety layer escalates `RED_FLAG_HYPOXEMIA` before the agent asks anything.
3. The agent asks for **blood pressure** because chest pain has no blood pressure.
4. Answer `96/64` → the agent re-runs vitals and red flags, then protocol search, risk and report.
5. **Triage Results** shows the decision trace and the verification verdict.

### Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

The automated suite uses test doubles and deterministic fixtures. One optional real-model test requires additional weights.
GitHub Actions (`.github/workflows/ci.yml`) runs the tests and the frontend build on each push and pull request.

### Local LLM decision evaluation

The agent-vs-baseline comparison uses the deterministic planner for both arms. The historical
Hugging Face Qwen2.5-0.5B benchmark is reproducible with:

```powershell
.\.venv\Scripts\python.exe evaluation\run_llm_decision_eval.py
```

It sends 12 ground-truth decision points through the real observation and option builders
and scores the model's raw choices. A rule-planner fallback is counted as not answered by
the model. Results go to `evaluation/results/llm_decision_eval.json` (`2026-12-15`: 11 of 12
answered by the model; 10 of 11 model-answered decisions correct; 10 of 12 exact overall;
tool selection 2/4; question choice 5/5).

The strict portfolio planner uses a different model and response format. Its model selection and
verification results are described in [Local LLM Setup](docs/LOCAL_LLM_SETUP.md).

---

## Known limits

- The protocol knowledge base is synthetic.
- The local LLM is small (0.5B). It chose about half of the agent steps by itself; the rule
  planner finished the others after the option guard rejected a pick.
- The agent-vs-baseline comparison (`evaluation/results/agent_vs_pipeline_results.json`)
  used the deterministic planner for both arms. It measures the graph design only.
- The local LLM decision evaluation (`evaluation/results/llm_decision_eval.json`, 12 synthetic
  decision points) shows 10 of 11 model-answered decisions correct (10 of 12 overall): it
  answered 11 points, fell back to the rule planner once, and skipped NLP before asking for
  blood pressure once. Tool selection was 2/4 and question choice 5/5. Tool selection is the
  weak point; the 12-point sample is small and synthetic, so do not quote it as a rate.
  Both misses were absorbed by the deterministic guard and the rule-planner fallback, so a
  model error degrades to the fallback planner and not to a bad clinical action.
- Prototype tokens are static: no expiry, no revocation, no holder audit. They gate encounter
  routes only. This is not hospital SSO.
- Red-flag matching uses EN/FR synonym lists plus denial skipping. That is better recall,
  not complete recall. The list is finite; test it on new ED note phrasings (for example a
  synthetic or public dataset) and add missed phrases. This is the component that must never
  depend on LLM judgment.
- Paused checkpoints and clinician review events are stored in the encounter database.
  Some other API audit events still live in process memory.
- Ingested documents start as `pending_review` and need clinician approval. There is no
  rejection or delete flow yet, and OCR is not enabled for scanned PDF pages.
- The evaluation uses 8 synthetic patients (9 runs) and 113 verified report claims. It shows
  agent behaviour, not clinical accuracy.
- Missing data stays missing. The agent asks; it never fills a value itself.
- Chest X-ray support (`TOOL_03`) runs real `torchxrayvision` weights. The measured numbers
  come from the CPU build; the model is not loaded on the GPU by default. PACS, device feeds,
  CT/MRI models and an external ML risk model are not connected.

## Pretrained models over MCP

Every tool is served by one local model server (`backend/mcp_server.py`) over the
Model Context Protocol. The API is the MCP client. The models:

| Tool | Model |
| :--- | :--- |
| TOOL_01 | `d4data/biomedical-ner-all` clinical NER |
| TOOL_03 | `densenet121-res224-all` chest X-ray |
| TOOL_04 | `pritamdeka/S-PubMedBert-MS-MARCO` biomedical embeddings |
| TOOL_07 + orchestrator | Local Qwen through Ollama or a hosted OpenAI model |
| TOOL_02, TOOL_05, TOOL_06, TOOL_08 | deterministic clinical engines (guideline rules, no weights) |

The safety layer stays deterministic and always runs before the agent chooses.
If a model cannot load, the tool falls back to its rule-based path and the
**Model Stack** page shows the reason. See
[Model Stack and MCP Link](docs/MODEL_AND_MCP_ARCHITECTURE.md).

The models use the GPU when the CUDA build of PyTorch is installed:

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu130 `
  "torch==2.14.1+cu130" "torchvision==0.29.1+cu130"
```

With CUDA the local LLM loads in about 3 s (not 139 s), and a full P001 run to
the clinician gate takes about 35 s (not 80 s).

## Full guides

- [Model Stack and MCP Link](docs/MODEL_AND_MCP_ARCHITECTURE.md)
- [Acceptance and Performance Report](docs/ACCEPTANCE_AND_PERFORMANCE_REPORT.md)
- [Full Project Report](docs/PROJECT_REPORT.md)
- [Business Intelligence & User Guide](docs/USER_AND_BUSINESS_GUIDE.md)
- [Tools Reference (`TOOL_01`–`TOOL_08`)](docs/TOOLS_REFERENCE.md)
- [Local LLM Setup](docs/LOCAL_LLM_SETUP.md)
- [Production Roadmap](docs/PRODUCTION_ROADMAP.md)
- [Future Work — set aside from the core](docs/FUTURE_WORK.md)
