# Agentix_1 — Full Project Report (Architecture, Results, Tests, Requirements & Recommendations)

> **Scope note (current):** the agent path is TOOL_01 to TOOL_08, plus the mandatory safety layer, follow-up questions and report verification. Every tool is served over one MCP server. The neural models run on CUDA: biomedical NER `d4data/biomedical-ner-all`, embeddings `pritamdeka/S-PubMedBert-MS-MARCO`, and the local LLM `Qwen/Qwen2.5-0.5B-Instruct`. TOOL_03 runs real `torchxrayvision` chest X-ray weights when an image is attached. PACS, HL7/FHIR device ingestion, CT/MRI models and the external ML risk model are **set aside as future work** and are not connected. See [Future Work](FUTURE_WORK.md).
>
> **Not validated, not production ready:** there is no real authentication, no durable checkpoint store and no encrypted storage, the knowledge base holds 4 synthetic protocols, and no hospital system is connected. This document reports engineering results only.

[← Back to Main README](../README.md) | [User & Business Guide](USER_AND_BUSINESS_GUIDE.md) | [Tools Reference](TOOLS_REFERENCE.md) | [Production Roadmap](PRODUCTION_ROADMAP.md)

**Project:** `Agentix_1` — Multimodal AI Agent for Emergency Department Triage and Clinical Prioritization  
**Team:** Mohamed Nafii, Badr Martaj  
**Repository:** https://github.com/NIJITSO/agentix-1-clinical-triage-agent  
**Status:** Working Prototype MVP Completed, Tested, Verified Live & Pushed to GitHub (`main`)

---

## 1. Executive Summary of What Was Accomplished

We designed, implemented, tested, verified live in a browser, documented, and pushed to GitHub a complete **single-orchestrator agentic AI prototype** (`EmergencyTriageAgent`) built with **LangGraph**, **FastAPI**, **Pydantic**, **SQLAlchemy**, and **React + TypeScript**.

Unlike a single-prompt chatbot or standalone classifier, `Agentix_1` separates **bounded LLM/planner orchestration** from **deterministic clinical safety guardrails**, **specialized tools (`TOOL_01`–`TOOL_08`)**, **grounded RAG over protocols**, **database persistence**, and a **mandatory Human-in-the-Loop (HITL) validation checkpoint**.

---

## 2. Complete Inventory of What Was Built

### A. Backend Architecture (`backend/app/`)
- **LangGraph Orchestrator (`agents/`):**
  - `agent_state.py`: Typed `TriageState` with provenance, missing-data tracking (never imputing `None`), additive reducers for `tool_trace`, `warning_signs`, `conflicting_findings`, `escalation_records`, `errors`, and HITL state.
  - `agent_prompts.py`: Bounded clinical orchestrator prompt enforcing non-fabrication and clinician oversight.
  - `workflow.py`: Stateful graph with `intake_node`, `orchestrator_node`, tool nodes (`nlp_node`, `vitals_node`, `image_node`, `rag_node`, `risk_node`), `safety_gate_node`, `escalation_node`, `report_node`, `human_validation_node` (LangGraph `interrupt()`), and `documentation_node`.
  - `triage_agent.py`: `EmergencyTriageAgent` wrapper managing `MemorySaver` checkpoints, `start_triage()`, and `submit_human_validation()` (`Command(resume=...)`).
- **Specialized Tools (`tools/` — All 8 Implemented):**
  - `TOOL_01` `medical_nlp_tool.py`: Bilingual (EN/FR) Clinical NER + `SNOMED-CT` / `ICD-10-CM` / `RxNorm` terminology normalization (`clinical_terminology_service.py`) + neural NER `d4data/biomedical-ner-all` on CUDA through the MCP model stack (`clinical_bert_service.py`) + optional LLM NER.
  - `TOOL_02` `vital_signs_tool.py`: Explicit unit conversions (`°F` → `°C`, `kPa` → `mmHg`), plausibility validation, PALS pediatric/adult/pregnancy pathways, official `RCP-NEWS2-2017` (`Scale 1`/`Scale 2`), timestamped trends, and FHIR R4 / HL7v2 ORU ingestion (`device_integration_service.py`).
  - `TOOL_03` `medical_image_tool.py`: PNG/JPEG/DICOM/CT/MRI preprocessing (`medical_imaging_service.py`), multipart upload (`POST /api/triage/upload-image`), and optional real `torchxrayvision` `densenet121-res224-all` inference; automatically deferred when urgent escalation triggers. A PACS DICOMweb client exists in `pacs_service.py`, but no route is exposed and no PACS server is connected.
  - `TOOL_04` `medical_rag_tool.py`: Hybrid Okapi BM25 + Biomedical Concept Embeddings + RRF retrieval over `knowledge_base/` returning grounded passages, document IDs, versions, and approval status.
  - `TOOL_05` `risk_assessment_tool.py`: Standardized `NEWS2` + `qSOFA` scoring + deterministic red-flag rules, with external validated ML dataset training/calibration pipeline (`scripts/train_risk_model.py` + `risk_model_service.py`).
  - `TOOL_06` `patient_record_tool.py`: Async SQLAlchemy reads at intake and writes post-HITL validation with audit entries.
  - `TOOL_07` `report_generator_tool.py`: Jinja2 + Pydantic + bounded synthesis producing `ClinicalTriageReport` marked `pending_human_review`.
  - `TOOL_08` `escalation_tool.py`: Deterministic escalation alerts (`ACTIVE_ALERTS` + audit log) triggered by `safety_gate_node` independently of LLM reasoning.
- **Safety, Services, Persistence & API:**
  - `safety/`: `clinical_guardrails.py`, `data_validation.py` (plausibility & contradiction checks), `audit.py` (RBAC role verification + audit sink).
  - `services/`: `llm_service.py` (OpenAI-compatible, Gemini, Ollama, deterministic fallback), `clinical_terminology_service.py`, `clinical_scores_service.py`, `risk_model_service.py`, `embedding_service.py` (Hybrid BM25 + Biomedical Embeddings), `medical_protocol_service.py`.
  - `database/`: `connection.py`, `repositories.py` (SQLite dev default; PostgreSQL async URL supported).
  - `api/`: `patient_routes.py`, `triage_routes.py` (including `/ws/alerts`), `report_routes.py`, and `main.py`.

### B. Clinical Knowledge Base (`knowledge_base/`)
4 synthetic prototype JSON documents indexed at startup:
- `approved_triage_protocols/chest_pain_protocol.json` (`PROTO_CARDIO_001`)
- `approved_triage_protocols/respiratory_distress_protocol.json` (`PROTO_RESP_002`)
- `clinical_guidelines/sepsis_screening_guideline.json` (`PROTO_SEPSIS_003`)
- `medical_reference_documents/neuro_stroke_reference.json` (`REF_NEURO_004`)

### C. Frontend Dashboard (`frontend/src/`)
React 18 + TypeScript + Vite **Blueprint Clinical Command Center** workstation with persistent sidebar, compact header, 5 pages (`Dashboard.tsx`, `PatientIntake.tsx`, `TriageResults.tsx`, `ClinicalReport.tsx`, `SystemActivity.tsx`), and reusable clinical components (`Sidebar.tsx`, `TopHeader.tsx`, `StatusBadge.tsx`, `FeedbackStates.tsx`, `PatientForm.tsx`, `VitalSignsPanel.tsx`, `AgentExecutionTrace.tsx`, `AlertPanel.tsx`, `ReportViewer.tsx`).

### D. Documentation & GitHub Pages (`docs/`)
- `README.md` — Main project overview, setup, and navigation hub
- `docs/USER_AND_BUSINESS_GUIDE.md` — Business intelligence, RBAC roles, UI walkthrough, and 8 use cases
- `docs/TOOLS_REFERENCE.md` — Implementation details and JSON I/O examples for `TOOL_01`–`TOOL_08`
- `docs/PRODUCTION_ROADMAP.md` — Real-world clinical, security, interoperability, and regulatory roadmap
- `docs/LOCAL_LLM_SETUP.md` — Free offline model setup, model choice by hardware, and measured timings
- `docs/FUTURE_WORK.md` — What is set aside, and why
- `docs/PROJECT_REPORT.md` — This full status report

---

## 3. Observed Test & Verification Results

| Verification Check | Command / Target | Outcome | Scope & Notes |
| :--- | :--- | :--- | :--- |
| **Backend Automated Test Suite** | `.\.venv\Scripts\pytest.exe -q` | **87 passed, 1 skipped** (recorded `2026-12-16`, exit code `0`) | Covers `test_agent_workflow.py`, `test_tool_selection.py`, `test_nlp_tool.py` (negation, temporal statuses, neural NER), `test_vital_signs.py` (units, RCP NEWS2 Scale 1/2, pediatric/pregnancy, trends, FHIR/HL7v2 parsers), `test_image_tool.py`, `test_rag.py`, `test_risk_assessment.py`, `test_safety.py`, `test_llm_ollama.py`, `test_mcp_gateway.py` (MCP client, gateway fallback, model registry), `test_phase3_evaluation.py`, and `test_real_models_integration.py`, which skips unless the downloaded weights and the local model stack are enabled. |
| **Frontend Type-Check & Build** | `cd frontend; npm run build` (`tsc -b && vite build`) | **Passed** (exit code `0`) | `1598` modules transformed cleanly into `dist/` after the token field change. |
| **Live Browser End-to-End Check** | `http://localhost:5173/` (proxying `/api` and `/health` to `http://127.0.0.1:8000`) | **Passed** (HTTP 200, 0 console/page errors; host-verified origin) | Ran Scenario `P001` (`ENC-3F4FEABDA8`). Confirmed `urgent_human_assessment_required`, `ALT-71F3A4C6F3` (`RED_FLAG_HYPOXEMIA`), 7 `success` tool traces (`TOOL_06`, `TOOL_01`, `TOOL_08`, `TOOL_02`, `TOOL_04`, `TOOL_05` with `risk_score: 0.8237`, `TOOL_07` `RPT-CAD57307D9`), and `pending_human_review` gate. |

### Phase 2 — Real Model Execution and Verification
- **Biomedical NER (`d4data/biomedical-ner-all`):** Runs on **CUDA** (`5.2 s` cold load). Maps problem, treatment and test entities into Agentix clinical findings without overwriting deterministic negation or temporal status. The older `samrawal/bert-base-uncased_clinical-ner` path stays available as an option on CPU. **Limitation:** English-only checkpoint; French clinical text uses deterministic extraction.
- **DenseNet-121 (`torchxrayvision` `densenet121-res224-all`):** Downloaded and executed on **CPU** against a synthetic phantom chest X-ray, returning raw uncalibrated scores across 18 supported pathologies. **Limitations:** Scores are uncalibrated (not clinical probabilities), synthetic phantom inference does not establish diagnostic accuracy, `Grad-CAM` is `False`, and CT/MRI/nnU-Net models report `inference_status="unavailable"`.
- **Four Integration Configurations Verified (`test_real_models_integration.py`):** (1) Models disabled (lightweight fallback), (2) neural NER enabled, (3) DenseNet-121 enabled, and (4) Both models enabled — all passing within the **87-test** suite run on `2026-12-16`.
- **Evidence & Maturity Separation:**
  - **Implemented:** `TOOL_01`–`TOOL_08`, LangGraph HITL workflow, Blueprint UI, optional ClinicalBERT & DenseNet-121 pipelines.
  - **Tested:** 87 automated pytest tests (1 skipped without the local model stack), frontend `tsc -b && vite build`, live browser Scenario `P001`, and a 9-run acceptance pass over 8 synthetic patients (see [Acceptance and Performance Report](ACCEPTANCE_AND_PERFORMANCE_REPORT.md)).
  - **Document ingestion pipeline (`services/document_ingestion_service.py`, `api/knowledge_routes.py`):** PDF (pypdf), DOCX (python-docx) and TXT files become sentence-boundary chunks (about 250 words, 15% overlap, page provenance) in the existing knowledge-base JSON schema with `approval_status="pending_review"`. Auth-protected upload, list and approve routes write to `knowledge_base/pending_review/` and reindex without a restart. Pending citations are flagged by `report_verifier.py` as unreviewed sources and do not count toward `evidence_ready`. Measured on `2026-12-16`: a 20-page PDF gave 40 chunks in `1.48 s` total; peak VRAM `3259 MiB` of `4096 MiB` with NER, embeddings and the 0.5B LLM resident, no OOM. See [MODEL_AND_MCP_ARCHITECTURE.md](MODEL_AND_MCP_ARCHITECTURE.md).
  - **Local LLM decision evaluation (`evaluation/run_llm_decision_eval.py`, `evaluation/results/llm_decision_eval.json`, CUDA, `2026-12-15`):** 12 synthetic ground-truth decision points went through the production observation and option builders to the local `Qwen/Qwen2.5-0.5B-Instruct`. The model answered 11 points and fell back to the rule planner once. In this 12-point scripted set, 10 of 11 model-answered decisions were correct (10 of 12 overall). Tool selection was 2/4, question choice 5 of 5, other actions 3/3; mean call latency was 8,986 ms. Tool selection is the weak point to keep measuring; do not merge it into one overall rate. The key finding is what happens on a miss: the model is unreliable alone, but its two misses were absorbed by deterministic layers (the NLP-first workflow guard, and the option guard that falls back to the rule planner). A model error degrades to the fallback planner, not to a bad clinical action. The agent-vs-baseline comparison still uses the deterministic planner for both arms.
  - **Real-model inference demonstrated:** CUDA inference for `d4data/biomedical-ner-all` over MCP, and CPU inference for `densenet121-res224-all` (synthetic phantom X-ray).
  - **Dataset-based evaluation:** **Not yet performed** (no benchmark on MIMIC-IV-ED, CheXpert, or institutional ED cohorts).
  - **Clinical validation:** **Not yet performed** (requires prospective/retrospective clinical study, radiologist/clinician review, and regulatory assessment).

### Phase 3 — Clinical Evaluation & Reliability
- **Evaluation Infrastructure:** Added `evaluation/metrics.py` (Precision, Recall, F1, micro/macro F1, AUROC, AUPRC, sensitivity, specificity, confusion matrix), `evaluation/run_phase3_evaluation.py` (`SEED=42`, CPU hardware/environment logging, machine-readable `evaluation/results/phase3_evaluation_results.json`), and `tests/test_phase3_evaluation.py`.
- **Dataset Provenance & Licensing:**
  - `evaluation/datasets/nlp_eval_en_fr.json` (`v1.0.0`, `CC-BY-4.0`, synthetic controlled EN/FR clinical vignettes, zero PHI).
  - `evaluation/datasets/news2_reference_cases.json` (`v1.0.0`, `CC-BY-4.0`, independent `RCP-NEWS2-2017` reference cases).
- **Actual Calculated Results:**
  - **`TOOL_01` (NLP):** English (`3` cases): `micro_f1 = 0.96`, `macro_f1 = 0.96` (`micro_precision = 0.9231`, `micro_recall = 1.0`). French (`2` cases, deterministic): `micro_f1 = 0.875`, `macro_f1 = 0.60` (`micro_precision = 0.875`, `micro_recall = 0.875`).
  - **`TOOL_02` (NEWS2):** `5 / 5` (`exact_match_rate = 1.0`) across baseline normal, critical high (`19`), Scale 2 hypercapnic (`0`), pediatric `< 16` (`not_applicable`), and missing age (`not_applicable`).
  - **Reliability & Failure Cases (`tests/test_phase3_evaluation.py`):** `7 / 7` passed (empty records, missing vitals, contradictions, invalid units, out-of-range values, corrupted images, unavailable CT/MRI, invalid FHIR R4/HL7v2 ORU, unconfigured PACS).
- **Evaluations NOT PERFORMED:**
  - **`TOOL_03` External Dataset Evaluation:** `NOT PERFORMED` (no external labelled chest X-ray dataset such as CheXpert or MIMIC-CXR is bundled).
  - **Clinical Validation:** `NOT PERFORMED` (requires IRB/ethics approval, prospective/retrospective clinical study, and regulatory review).

### Phase 4 — Real Imaging Indicators and Free Local Model
- **`TOOL_03` runtime (`evaluation/results/imaging_results.json`, CPU, `2026-12-13`):** model load `237.58 ms` with weights cached on disk; preprocess mean `41.42 ms`; inference mean `224.44 ms`, p50 `216.78 ms`, p95 `293.97 ms` over 20 runs; repeat maximum score delta `0.0`; reference-image score delta `4e-05`. The agent chose `TOOL_03` on its own in the full workflow, the tool returned `success`, and the report verification was `supported` with 13 claims checked. End to end `671.57 ms`. These are engineering indicators on public test images. They are **not** a measure of diagnostic accuracy, and scores stay raw and uncalibrated.
- **Local LLM over MCP (`docs/MODEL_AND_MCP_ARCHITECTURE.md`):** the default brain is `Qwen/Qwen2.5-0.5B-Instruct` (fp16), served by the MCP server and run on **CUDA**. No API key is needed, and no patient text leaves the machine. The model picks the next step from a closed list of options. A pick outside the list is retried once, then the rule-based planner takes over and the trace records the mode. Ollama with `qwen2.5:7b-instruct` remains an optional alternative ([Local LLM Setup](LOCAL_LLM_SETUP.md)).
- **Safety guard for small models:** `orchestrator_node` forces `medical_nlp_extractor` when the clinical narrative is not yet structured, and `build_agent_options` does not offer `generate_report` in that case. In an early run the model skipped NLP, which hid a chest-pain red flag. The guard closes that gap.
- **Measured on the test PC (i5-12400F, 32 GB DDR4-3200, GTX 1650 Super 4 GB), CUDA build (`2026-12-14`):** the local LLM loads in `2.9 s`. A P001 run reaches its first question in `3.5 s` and the clinician gate in `38.7 s`. The 9-run acceptance pass takes `32.3 s` on average (median `30.6 s`, slowest `39.4 s`). On the earlier CPU build the same P001 run took `79.8 s`. The rule-based fallback stays available, so a rejected model step does not block triage.

---

## 4. Requirements & Recommendations for Real-World Clinical Deployment

To move from this **prototype MVP** to live Emergency Department operation, the following gaps must be addressed (detailed in [PRODUCTION_ROADMAP.md](PRODUCTION_ROADMAP.md)):

### Priority 1 — Security, Reliability & Persistence Blockers
1. **Real Authentication & Server-Side RBAC:** Encounter routes (run, upload, answer, read, list, reports, audit, patient history, alerts) require a prototype bearer token from `AGENTIX_CLINICIAN_TOKENS`. The server sets the reviewer identity from the token, and CORS uses an origin allowlist. Tokens are static: no expiry, no revocation, no holder audit. Next: Hospital SSO (OIDC / SAML / SMART on FHIR), signed JWTs on every route, secret rotation, and HTTPS/TLS.
2. **Durable LangGraph Checkpointing:** Replace `MemorySaver()` with `langgraph-checkpoint-postgres` so paused HITL encounters survive server restarts and work across multiple worker replicas.
3. **Production Database & PHI Encryption:** Move from local SQLite (`agentix.db`) to encrypted PostgreSQL with Alembic migrations, automated backups, and tamper-evident WORM/SIEM audit forwarding.
4. **Distributed Alerting & SLAs:** Replace in-process `ACTIVE_ALERTS` with Redis Pub/Sub / Kafka / RabbitMQ, true server-push WebSockets/SSE, hospital pager/nurse-call integration, and unacknowledged-alert timeout escalation.

### Priority 2 — Clinical Intelligence & Model Upgrades
5. **Hospital-Approved Knowledge Base & Vector Store:** Replace the 4 synthetic JSON protocols with institution-signed protocols (ESI/CTAS/MTS + local pathways) and back the existing hybrid BM25 + biomedical embeddings with a persistent vector store (`pgvector`/`Qdrant`) + cross-encoder reranking.
6. **Compliant LLM Hosting & Security:** Add prompt-injection sanitization on clinical notes and HIPAA BAA-covered or on-prem VPC LLM hosting (`vLLM`/`Ollama`).
7. **Clinical Dataset Evaluation:** Train and externally validate risk models on real de-identified ED datasets (e.g., MIMIC-IV-ED) with subgroup fairness and calibration audits. CUDA inference is already verified on this machine; dataset evaluation is not.
8. **Production Medical Imaging (`TOOL_03`):** Connect a live hospital PACS/DICOMweb server with PHI metadata scrubbing, cleared/validated models, and radiologist review workflows.

### Priority 3 — Interoperability, Compliance & Rollout
9. **Live Hospital EHR & Monitor Feeds:** Connect the existing FHIR R4 / HL7v2 parsers to live hospital EHR endpoints and bedside monitor streams.
10. **Regulatory & Human Factors:** Address FDA CDS/SaMD, EU MDR, and EU AI Act requirements (ISO 14971 risk management, HIPAA/GDPR DPIA, ED clinician usability testing against alert fatigue/automation bias).
11. **Phased Clinical Rollout:** Execute **(1)** Retrospective 1,000+ case benchmark → **(2)** Silent Shadow Mode alongside live ED triage → **(3)** Controlled single-zone pilot with mandatory HITL → **(4)** Monitored production with OpenTelemetry/Prometheus drift and override tracking.

---

## 5. Immediate Next-Step Recommendations
1. **Raise the local model's share of decisions.** In the acceptance run the 0.5B model chose 20 of 39 steps; the guard rejected the others. Test a larger model in 4-bit, or split models across GPU and CPU, and compare step choice and latency with the planner on the same scripted cases.
2. **Implement Durable Persistence & Auth First:** Swap `MemorySaver` for PostgreSQL checkpointing and add JWT auth middleware before any clinical pilot.
3. **Expand Evaluation Benchmarks:** Add a multi-case synthetic/de-identified benchmark script in `tests/` to measure tool selection accuracy, red-flag sensitivity, false-negative rate, and p95 latency across diverse ED presentations.
