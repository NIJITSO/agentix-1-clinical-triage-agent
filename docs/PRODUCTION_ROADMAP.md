# Agentix_1 — Production & Real-World Readiness Roadmap

[← Back to Main README](../README.md) | [Full Project Report](PROJECT_REPORT.md) | [User & Business Guide](USER_AND_BUSINESS_GUIDE.md) | [Tools Reference](TOOLS_REFERENCE.md)

> **Current Status:** `Agentix_1` (`EmergencyTriageAgent`) is a **working prototype MVP** suitable for architectural demonstrations, synthetic testing, and academic/engineering evaluation. It is **not yet certified or hardened for live clinical care**. This document details every technical, clinical, interoperability, and regulatory requirement to reach real-world Emergency Department deployment.

---

## 1. Critical Infrastructure & Security Blockers (Priority 1)

| Area | Current Prototype State | Required for Real-World Deployment |
| :--- | :--- | :--- |
| **Authentication & RBAC** | `config.py` has `require_auth_headers = False`; `reviewer_role` is supplied in the JSON payload (`triage_routes.py`); CORS allows `["*"]` (`main.py`). | Integrate Hospital SSO (**OIDC / SAML / SMART on FHIR**), enforce signed JWT validation on all routes, derive `actor_id` and `actor_role` server-side from verified tokens, restrict CORS origins, and enforce TLS/HTTPS everywhere. |
| **Durable Workflow Checkpoints** | `triage_agent.py` uses LangGraph's in-memory `MemorySaver()`, so paused HITL encounters are lost on server restart and cannot scale across multiple workers. | Replace `MemorySaver` with **`langgraph-checkpoint-postgres`** backed by PostgreSQL so paused encounters survive restarts and work across horizontal replicas. |
| **Database & PHI Encryption** | Defaults to local unencrypted SQLite (`agentix.db`) storing raw JSON payloads (`connection.py`). | Deploy **PostgreSQL** with TLS in transit, disk + field/column-level encryption for PHI, Alembic migrations, automated backups, and retention/purge policies. |
| **Distributed Alerts & Immutable Audit** | `audit_sink` (`audit.py`) and `ACTIVE_ALERTS` (`escalation_tool.py`) live in process memory; WebSocket `/api/triage/ws/alerts` does not broadcast push events across workers. | Back `TOOL_08` alerts with **Redis Pub/Sub, Kafka, or RabbitMQ** for true server-push WebSockets/SSE, add **alert acknowledgment + timeout SLA escalation** (e.g., auto-page charge nurse if unacknowledged in 60s), and stream audit logs to tamper-evident / WORM SIEM storage. |

---

## 2. Clinical & AI Engine Upgrades (Priority 2)

| Component | Current Prototype State | Real-World Upgrade Recommendation |
| :--- | :--- | :--- |
| **Knowledge Base (`knowledge_base/`)** | 4 synthetic prototype JSON documents (`v1.0-synthetic`). | Replace with **institution-approved, clinician-signed triage protocols** (e.g., ESI / CTAS / MTS + hospital sepsis, ACS, stroke, trauma, and pediatric pathways) with strict version control and review expiration dates. |
| **RAG Engine (`embedding_service.py`)** | Local TF-IDF lexical cosine similarity; does not capture clinical synonyms well. | Upgrade to **hybrid retrieval** (BM25 + dense biomedical embeddings such as `SapBERT`/`PubMedBERT` on `pgvector`/`Qdrant`) + reranking + strict citation grounding verification. |
| **Medical NLP (`TOOL_01`, `medical_nlp_tool.py`)** | Curated regex patterns + optional single-pass LLM extraction. | Add **clinical NER & terminology normalization** (**SNOMED-CT / ICD-10 / RxNorm**), multilingual support, stronger negation/temporality parsing (e.g., MedSpaCy / clinical transformers), and **prompt-injection sanitization** on free-text clinical notes. |
| **LLM Hosting (`llm_service.py`)** | Uses deterministic offline planner by default when no API key is configured. | Use **zero-data-retention / HIPAA BAA-covered endpoints** (Azure OpenAI / Vertex AI under BAA) or **on-premises VPC inference** (`vLLM` / `Ollama`), with timeouts, circuit breakers, and strict schema validation. |
| **Vital Signs (`TOOL_02`, `vital_signs_tool.py`)** | Assumes Celsius, basic age HR/RR ranges, no unit conversion or standardized ED scores. | Add **unit conversion** (°F ↔ °C, kg/lb), full pediatric BP/SpO2 brackets, pregnancy/geriatric adjustments, and validated clinical scoring (**NEWS2**, **qSOFA**, **HEART**, **ESI** criteria). |
| **Risk Model (`TOOL_05`, `risk_assessment_tool.py`)** | `LogisticRegression` fitted on **8 synthetic feature rows**. | Train, calibrate, and externally validate ML models (XGBoost / LightGBM / calibrated logistic models) on large, IRB-approved de-identified ED datasets (e.g., MIMIC-IV-ED or local EHR archives). Evaluate **AUROC, calibration curves, false-negative rate, and subgroup fairness** (age, sex, race/ethnicity). |
| **Medical Imaging (`TOOL_03`, `medical_image_tool.py`)** | MVP format/existence validator only; no CV inference attached. | Integrate **DICOMweb / PACS** (`pydicom`), PHI header scrubbing, validated/cleared **MONAI / PyTorch** models served asynchronously (e.g., Triton), never delaying initial triage escalation. |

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
