# Agentix_1 — Production & Real-World Readiness Roadmap

> **Status:** this is a roadmap, not a report of completed work. Nothing in this project is production ready, no hospital system is connected, and no interoperability or production-readiness claim is made. Implemented today: one agent, deterministic safety outside the agent, follow-up questions, report verification, clinician approval and audit logging.

[← Back to Main README](../README.md) | [Full Project Report](PROJECT_REPORT.md) | [User & Business Guide](USER_AND_BUSINESS_GUIDE.md) | [Tools Reference](TOOLS_REFERENCE.md)

> **Current Status:** `Agentix_1` (`EmergencyTriageAgent`) is a **working prototype MVP** suitable for architectural demonstrations, synthetic testing, and academic/engineering evaluation. It is **not yet certified or hardened for live clinical care**. This document details every technical, clinical, interoperability, and regulatory requirement to reach real-world Emergency Department deployment.

---

## 1. Critical Infrastructure & Security Blockers (Priority 1)

| Area | Current Prototype State | Required for Real-World Deployment |
| :--- | :--- | :--- |
| **Authentication & RBAC** | Prototype bearer tokens (`safety/auth.py`): encounter, answer, read, report, audit, history and alert routes need `Authorization: Bearer <token>` (alert WebSocket needs `?token=`); `AGENTIX_CLINICIAN_TOKENS` maps tokens to `actor_id:role`, and the server overwrites the body reviewer fields. CORS uses the `AGENTIX_CORS_ALLOW_ORIGINS` allowlist. Tokens are static: no expiry, no revocation, no holder audit; to change one, edit the setting and restart. Health, model status and synthetic sample/scenario routes stay open. | Integrate Hospital SSO (**OIDC / SAML / SMART on FHIR**), enforce signed JWT validation on all routes, derive `actor_id` and `actor_role` server-side from verified tokens, rotate secrets, and enforce TLS/HTTPS everywhere. |
| **Durable Workflow Checkpoints** | `triage_agent.py` uses LangGraph's in-memory `MemorySaver()`, so paused HITL encounters are lost on server restart and cannot scale across multiple workers. | Replace `MemorySaver` with **`langgraph-checkpoint-postgres`** backed by PostgreSQL so paused encounters survive restarts and work across horizontal replicas. |
| **Database & PHI Encryption** | Defaults to local unencrypted SQLite (`agentix.db`) storing raw JSON payloads (`connection.py`). | Deploy **PostgreSQL** with TLS in transit, disk + field/column-level encryption for PHI, Alembic migrations, automated backups, and retention/purge policies. |
| **Distributed Alerts & Immutable Audit** | The shared database stores escalation, claim, acknowledgment, and patient-record audit events. Clinicians can claim and acknowledge alerts in the workstation. Other API audit events use an in-memory buffer. The alert WebSocket sends a snapshot on connection and in response to client requests. | Back `TOOL_08` alerts with **Redis Pub/Sub, Kafka, or RabbitMQ** for server push, add timeout escalation for unacknowledged alerts, and stream audit logs to tamper-evident / WORM SIEM storage. |

---

## 2. Clinical & AI Engine Upgrades (Priority 2)

| Component | Current Prototype State | Real-World Upgrade Recommendation |
| :--- | :--- | :--- |
| **Safety Guardrails & Grounding (`clinical_guardrails.py`, `llm_service.py`)** | Red flags match concept synonym lists (EN/FR) and skip denials. The list is finite, so recall is improved, not complete. LLM summary grounding uses a fixed phrase list plus a number check. | Map red flags to maintained SNOMED-CT/ontology concepts from `TOOL_01`. Periodically run real ED note phrasings (synthetic or public data) through the list and add missed terms. Replace phrase-list grounding with an entailment (NLI) model checked against the evidence. |
| **Knowledge Base (`knowledge_base/`)** | 4 synthetic prototype JSON documents (`v1.0-synthetic`). | Replace with **institution-approved, clinician-signed triage protocols** (e.g., ESI / CTAS / MTS + hospital sepsis, ACS, stroke, trauma, and pediatric pathways) with strict version control and review expiration dates. |
| **RAG Engine (`embedding_service.py`)** | Hybrid Okapi BM25 + Biomedical Concept Embeddings + RRF over local JSON protocols. | Scale to **dense biomedical vector DB** (`SapBERT`/`PubMedBERT` on `pgvector`/`Qdrant`) + cross-encoder reranking over full hospital protocol repositories. |
| **Medical NLP (`TOOL_01`, `medical_nlp_tool.py`)** | EN/FR Clinical NER, negation/temporal scope, `SNOMED-CT`/`ICD-10-CM`/`RxNorm` subset, neural NER `d4data/biomedical-ner-all` on CUDA + optional LLM NER. | Connect full licensed **UMLS / SNOMED-CT** terminology server, multilingual clinical transformer models (for French/other languages), and enterprise prompt-injection guardrails. |
| **LLM Hosting (`llm_service.py`)** | Default brain is the free local `Qwen/Qwen2.5-0.5B-Instruct` served over MCP on CUDA (`2.9 s` load; one acceptance run takes about `32 s`). OpenAI, Gemini and Ollama are optional providers. About half of the steps were chosen by the model; the rest by the rule planner after a guard rejection. The decision-level evaluation (`run_llm_decision_eval.py`) scored 10 of 11 model-answered decisions correct in a 12-point scripted set (10 of 12 overall; tool selection 2/4, question choice 5/5). Tool selection is the weak point to keep measuring. Both misses fell back to deterministic layers, not to a bad clinical action. | Use **zero-data-retention / HIPAA BAA-covered endpoints** (Azure OpenAI / Vertex AI under BAA) or **on-premises VPC inference** (`vLLM` / `Ollama`), with timeouts, circuit breakers, and strict schema validation. |
| **Vital Signs (`TOOL_02`, `vital_signs_tool.py`)** | Explicit unit conversion (`F`/`C`, `kPa`/`mmHg`), PALS pediatric/adult/pregnancy pathways, official `RCP-NEWS2-2017`, timestamped trends, FHIR R4 / HL7v2 ORU parsers. | Connect to live hospital **HL7 MLLP / bedside monitor streams**, implement institutional obstetric **MEOWS** scoring, and complete clinical validation of trend rules. |
| **Risk Model (`TOOL_05`, `risk_assessment_tool.py`)** | Standardized `NEWS2` + `qSOFA` + red-flag rules + external dataset training/calibration CLI (`scripts/train_risk_model.py`); no external dataset artifact loaded yet. | Train, calibrate, and externally validate ML models on large, IRB-approved de-identified ED datasets (e.g., MIMIC-IV-ED or local EHR archives). Evaluate **AUROC, calibration curves, false-negative rate, and subgroup fairness**. |
| **Medical Imaging (`TOOL_03`, `medical_image_tool.py`)** | PNG/JPEG/DICOM/CT/MRI preprocessing, upload API, and verified `densenet121-res224-all` inference (measured on the CPU build). A PACS DICOMweb client exists, but no route is exposed and no PACS server is connected. CT/MRI/nnU-Net are marked `unavailable`. | Connect live hospital **PACS/DICOMweb** with TLS/SSO, GPU serving (Triton), clinically validated/cleared chest X-ray/CT/MRI/nnU-Net models, and independently validated Grad-CAM localization. |

---

## 3. Hospital Interoperability (EHR & Bedside Devices)

- **HL7 FHIR R4 Integration (`TOOL_06`):** Connect `patient_record_tool.py` to hospital EHR APIs (`Patient`, `Encounter`, `Observation`, `Condition`, `AllergyIntolerance`, `MedicationStatement`) and **HL7v2 ADT/ORU** feeds from bedside monitors.
- **Structured Write-Back:** Write validated triage assessments back to the EHR as `DocumentReference` / `Observation` resources clearly tagged `"AI-assisted, clinician-validated"`.

---

## 4. Regulatory, Governance & Human Factors Compliance

- **Regulatory Framework:** Evaluate under **FDA CDS / SaMD** guidance, **EU MDR (Class IIa+)**, and **EU AI Act (High-Risk AI System)**—requiring risk management (ISO 14971), quality management (ISO 13485), human oversight guarantees, and post-market surveillance.
- **Privacy & Security:** Complete **HIPAA / GDPR DPIA**, Business Associate Agreements (BAAs), independent penetration testing, and minimum-necessary PHI scoping.
- **Human Factors Testing:** Conduct usability studies with real ED triage nurses and physicians to measure and mitigate **alert fatigue** and **automation bias**.

---

## 5. Observability, SRE & Recommended 4-Stage Rollout

### Production Observability & Deployment
- Containerize with **Docker / Kubernetes** behind TLS reverse proxy / Ingress.
- Instrument **OpenTelemetry** tracing and **Prometheus/Grafana** dashboards (p95 latency, tool failure rate, red-flag escalation rate, clinician override rate).
- Maintain automated CI/CD evaluation benchmarks tracking tool selection accuracy, red-flag sensitivity, false-negative rate, and fallback behavior when LLM APIs are unreachable.

### Recommended Rollout Stages
1. **Stage 1 — Retrospective Benchmark Validation:** Evaluate against 1,000+ historical de-identified ED encounters (measuring sensitivity, specificity, calibration, protocol compliance, and latency).
2. **Stage 2 — Silent "Shadow Mode":** Run `Agentix_1` passively alongside live ED triage without displaying outputs to clinicians; compare AI recommendations against real clinical decisions and outcomes.
3. **Stage 3 — Controlled Pilot (Single ED Zone, Mandatory HITL):** Enable the UI for trained pilot staff while logging `Approve` / `Modify` / `Reject` rates and performing daily clinical safety reviews.
4. **Stage 4 — Full Production & Continuous Monitoring:** Track model/data drift, alert acknowledgment SLAs, override patterns, and scheduled clinical protocol updates.
