# Agentix_1 — Business Intelligence, User Guide & Use Cases

> **Portfolio scope:** Qwen3 1.7B selects steps through local Ollama, and each choice is visible in the app. Experimental chest X-ray inference uses optional weights. PACS, device ingestion, CT/MRI models, and an external ML risk model remain future work. See [Local LLM Setup](LOCAL_LLM_SETUP.md) and [Future Work](FUTURE_WORK.md). This is a clinical decision-support prototype.

[← Back to Main README](../README.md) | [Tools Reference (`TOOL_01`–`TOOL_08`)](TOOLS_REFERENCE.md) | [Production Roadmap →](PRODUCTION_ROADMAP.md)

> **Clinical Safety & Prototype Notice:**  
> `Agentix_1` (`EmergencyTriageAgent`) is a **clinical decision-support prototype** developed by **Mohamed Nafii** and **Badr Martaj**. It supports emergency department workflows under mandatory clinician oversight and never replaces qualified medical judgment.

---

## Table of Contents
1. [Business & Clinical Intelligence Behind Agentix_1](#1-business--clinical-intelligence-behind-agentix_1)
2. [All Users, Roles & Permissions (RBAC)](#2-all-users-roles--permissions-rbac)
3. [How to Use the Application (Complete UI Walkthrough)](#3-how-to-use-the-application-complete-ui-walkthrough)
4. [All 8 Use Cases with Concrete Examples](#4-all-8-use-cases-with-concrete-examples)
5. [Quick Reference: Clinical Thresholds & Rules](#5-quick-reference-clinical-thresholds--rules)

---

## 1. Business & Clinical Intelligence Behind Agentix_1

Emergency Departments (EDs) face simultaneous operational and clinical pressures: high patient volume, incomplete initial measurements, fragmented information across narratives and monitors, and strict medicolegal accountability. **Agentix_1** addresses these through four core intelligence pillars:

### 1.1 Decision Intelligence Over Black-Box Prediction
- **Why not a simple ML classifier or single LLM prompt?** A standalone prediction model or chatbot cannot explain *why* an assessment was made, handle missing vitals without distorting predictions, cite hospital protocols, or guarantee deterministic escalation.
- **Orchestrator Advantage:** One bounded **LangGraph orchestrator** (`backend/app/agents/workflow.py`) separates **reasoning & planning** (`llm_service.py`) from **measurement, rules, and retrieval** (`TOOL_01`–`TOOL_08`). Every claim in the final report maps to a timestamped tool output or retrieved protocol passage.

### 1.2 Safety-First Risk Economics
- **Deterministic Safety Gate (`backend/app/safety/clinical_guardrails.py`):** Runs after every analytical tool execution. Critical physiological or symptom red flags fire **independently of LLM reasoning** and **without waiting for optional tools** such as medical imaging.
- **Missing Data ≠ Normal Data:** When blood pressure or temperature has not yet been measured, `Agentix_1` preserves `null`, excludes incomplete features from statistical risk scoring (`TOOL_05`), and surfaces them prominently under **Missing Information**.

### 1.3 Operational Efficiency & Cognitive Load Reduction
- **Dynamic Tool Selection:** The orchestrator runs only the tools relevant to the available inputs—skipping NLP when no text exists and deferring optional imaging when urgent escalation is triggered.
- **Structured Triage Synthesis (`TOOL_07` & `TOOL_06`):** Automatically compiles symptoms, abnormal vitals, contradictions, missing measurements, and RAG protocol citations into a uniform report ready for rapid clinician sign-off.

### 1.4 Governance, Traceability & Audit Compliance
- **Mandatory Human-in-the-Loop (HITL) Gate:** LangGraph `interrupt()` pauses execution before documentation until an authorized clinician submits `Approve`, `Modify`, `Reject`, or `Request_additional_information`.
- **Measurable KPIs Supported:**
  - *Agentic KPIs:* tool selection appropriateness, tool execution success rate, graceful error recovery rate.
  - *Clinical Support KPIs:* critical red-flag sensitivity, protocol citation grounding, contradiction detection.
  - *Operational KPIs:* end-to-end audit traceability (`tool_trace` + `audit_logs`) and review readiness.

---

## 2. All Users, Roles & Permissions (RBAC)

Role enforcement is implemented in `backend/app/safety/audit.py` (`ALLOWED_VALIDATION_ROLES`) and `backend/app/api/triage_routes.py`:

| Role Identifier | Clinical Persona | Responsibilities in Agentix_1 | System Permissions |
| :--- | :--- | :--- | :--- |
| **`triage_nurse`** | Frontline ED Intake Nurse | Submits patient demographics, symptoms, narrative notes, and initial vital signs; checks missing-measurement alerts; provides follow-up vitals via `Request_additional_information`. | Submit intake + Authorized HITL validation |
| **`emergency_physician`** | ED Physician on Duty | Reviews urgent escalation alerts (`RED_FLAG_*`), verifies tool traces and protocol citations, and validates, modifies, or rejects proposed priority. | Full HITL validation (`Approve`, `Modify`, `Reject`, `Request_additional_information`) |
| **`charge_nurse`** | Shift Supervisor / Flow Lead | Monitors **Dashboard** for `urgent_human_assessment_required` encounters and active `TOOL_08` escalation alerts. | Monitoring + Authorized HITL validation |
| **`attending_physician`** / **`clinician`** | Supervising / Attending Physician | Reviews escalated, conflicting, or overridden cases and audits AI reasoning against approved protocols. | Full HITL validation + Audit inspection |
| **Any Unlisted Role** (e.g., `unverified_guest`) | Unauthorized User / Non-Clinical Account | Cannot finalize or validate clinical triage reports. | Blocked with **`403 Forbidden`** on validation endpoint |

---

## 3. How to Use the Application (Complete UI Walkthrough)

Start the backend (`http://127.0.0.1:8000`) and frontend (`http://localhost:5173/`), then navigate through the 4 tabs:

### Step 1 — **Patient Intake** (`frontend/src/pages/PatientIntake.tsx`)
1. Enter **Patient ID**, **Age**, and **Sex**.
2. Enter **Reported Symptoms** (comma-separated) and **Patient Symptom Narrative** (for `TOOL_01` Medical NLP Extractor).
3. Optionally add **Triage Nurse / Clinical Notes** and **Medical History / Medications / Allergies**.
4. Enter available **Vital Signs** (`Heart Rate`, `Oxygen Saturation`, `Systolic BP`, `Diastolic BP`, `Temperature`, `Respiratory Rate`). Leave unmeasured fields blank.
   - *Tip:* Click **"Load Scenario P001"** to pre-fill the built-in emergency demonstration case.
5. Click **"Run Agentic Triage Workflow"**.

### Step 2 — **Agent Trace & Alerts** (`frontend/src/pages/TriageResults.tsx`)
1. Inspect **Safety & Escalation Status**:
   - Badge shows `routine`, `elevated_attention`, or `urgent_human_assessment_required`.
   - Any `CRITICAL` alert from `TOOL_08` displays its Alert ID, triggered evidence, recipient role, and Audit Reference.
   - Any tool errors are explicitly listed if a tool failed.
   - Select **Claim alert** to take ownership, then **Acknowledge** to record that you saw it. The alert shows the owner and acknowledgment time. Clinical report sign-off remains a separate action.
2. Inspect **EmergencyTriageAgent Execution Trace**:
   - View the ordered **Orchestrator Planning Steps** and every **Tool Invocation** card (`success`, `failed`, or `skipped`) with its structured JSON output.
3. Click **"Review Clinical Report & Validate"** to move to Step 3.

### Step 3 — **Clinical Report & HITL** (`frontend/src/pages/ClinicalReport.tsx`)
1. Review the structured **Explainable Triage Report**:
   - Clinical Summary, Extracted Symptoms, Abnormal Observations, Warning Signs, Missing Information, Supporting Approved Protocols (RAG citations), Proposed Priority, and Explanation.
2. Complete **Human-in-the-Loop Clinical Validation**:
   - Enter your **Clinician Access Token** (from the server's `AGENTIX_CLINICIAN_TOKENS` setting) in the top bar (`Clinician token`) before you run an encounter, or in the report page. The server reads your clinician ID and role from the token; the page cannot choose them. Then choose an action:
     - **Approve**: Confirms the proposed assessment and persists the validated encounter.
     - **Modify Priority**: Records your **Modified Priority** (e.g., `ESI-1 Immediate`) and persists.
     - **Request Info**: Sends new notes and measurements back through safety reassessment, refreshes the evidence and proposed priority, and returns the encounter for review.
     - **Reject**: Rejects the proposed assessment with justification notes and logs to the audit trail.

### Step 4 — **Dashboard** (`frontend/src/pages/Dashboard.tsx`)
- The triage queue shows urgent encounters first, then elevated attention, then routine. Within each level, earlier arrivals come first. The queue shows up to 50 encounters and updates after a reassessment from this workstation. Use **Refresh** to check for changes made elsewhere.
- Select **Inspect** to open an encounter's trace and report. Its system-assessed safety status determines queue position. Report validation and alert acknowledgment are shown separately.
- After recording a review decision, use **Complete Triage** on the report to remove the handled encounter from the active queue. Use **Patient History** in Overview to find the encounter again by patient ID and reopen its report. The completion records the clinician and time. Alert acknowledgment remains available separately.

#### Three-patient queue demo

Create these synthetic patients in A, B, C order. Use age 34, the note `Mild cough.`, blood pressure 120/78, respiratory rate 16, and temperature 37 °C for all three. Leave the other intake fields blank.

| Patient | Initial SpO₂ | Heart rate | Starting rank |
| --- | ---: | ---: | ---: |
| QUEUE-A | 98% | 78 bpm | 3, routine |
| QUEUE-B | 90% | 78 bpm | 1, urgent |
| QUEUE-C | 98% | 110 bpm | 2, elevated |

In **Overview**, inspect QUEUE-A and select **Review Report & Validate**. Enter 88 in the additional SpO₂ field, submit **Request Additional Info**, and wait for reassessment. Open **Overview** again. QUEUE-A now ranks first because it is urgent and arrived before QUEUE-B. [Before reassessment](assets/triage-queue-before.png) · [After reassessment](assets/triage-queue-after.png)

Run the API regression with `python -m pytest -q tests/test_mcp_end_to_end.py -k triage_queue_promotes` from the project's Python environment. It uses an isolated database and a real MCP subprocess with deterministic evaluation.

---

## 4. All 8 Use Cases with Concrete Examples

### Use Case 1: Critical Cardiopulmonary Emergency with Missing Vitals (`P001`)
- **Input:**
  - `patient_id`: `"P001"`, `age`: `58`, `sex`: `"M"`
  - `reported_symptoms`: `["Chest pain", "Difficulty breathing"]`
  - `vital_signs`: `heart_rate = 115`, `oxygen_saturation = 91`, `blood_pressure = null`, `body_temperature = null`, `respiratory_rate = null`
- **Workflow Execution:**
  1. `TOOL_06` checks patient history; `TOOL_01` extracts `Chest pain` and `Difficulty breathing` as warning signs.
  2. Deterministic Safety Gate immediately triggers `TOOL_08` (`RED_FLAG_HYPOXEMIA`, `RED_FLAG_CHEST_PAIN_DYSPNEA`, `RED_FLAG_TACHYCARDIA_WITH_CARDIOPULMONARY_SYMPTOMS`).
  3. `TOOL_02` flags `Elevated heart rate (115.0 bpm)`, `Low oxygen saturation (SpO2=91.0%)`, and lists `Blood pressure`, `Temperature`, `Respiratory rate` as missing.
  4. `TOOL_04` retrieves `PROTO_CARDIO_001` and `PROTO_RESP_002`.
  5. `TOOL_05` outputs `risk_score = 0.8237` and `proposed_acuity_band = "immediate_urgent_review_proposed"`.
  6. `TOOL_07` compiles the report (`validation_status = "pending_human_review"`).
- **Result:** Urgent staff escalation fires immediately without waiting on missing vitals or imaging; physician reviews and approves.

---

### Use Case 2: Iterative HITL Re-Evaluation (`Request_additional_information`)
- **Initial Input (`P002`):**
  - `age`: `35`, `patient_description`: `"Mild cough since yesterday."`
  - `vital_signs`: `heart_rate = 84`, `oxygen_saturation = null`
- **Initial Output:** `safety_status = "routine"`, `missing_information` lists `"Oxygen saturation"`.
- **Clinician Follow-Up:** Nurse measures SpO2 and submits `Request_additional_information` with `additional_vital_signs: {"oxygen_saturation": 88}` and note `"Measured SpO2 88% on room air."`
- **Updated Output:** LangGraph resumes, merges `oxygen_saturation = 88`, re-runs `TOOL_02` and `safety_gate_node`, and **immediately escalates** to `urgent_human_assessment_required` (`RED_FLAG_HYPOXEMIA`).

---

### Use Case 3: Pediatric vs. Adult Age-Adjusted Vital Thresholds
- **Infant (`age = 0`, `heart_rate = 125`):** `TOOL_02` applies infant range (`100–160 bpm`) -> `abnormal_findings = []`.
- **Adult (`age = 40`, `heart_rate = 125`):** `TOOL_02` applies adult range (`60–100 bpm`) -> `abnormal_findings = ["Elevated heart rate (125.0 bpm)"]` and `safety_status = "elevated_attention"`.

---

### Use Case 4: Implausible Vitals & Clinical Contradiction Detection
- **Example A (Implausible / Inverted BP):**
  - Input: `heart_rate = 500`, `blood_pressure_systolic = 90`, `blood_pressure_diastolic = 110`.
  - Output (`TOOL_02`): Rejects both in `invalid_measurements` (`heart_rate` outside `20–260 bpm`; `diastolic >= systolic`).
- **Example B (Symptom vs. Objective Measurement Conflict):**
  - Input: Narrative says `"Denies fever"` while measured `body_temperature = 39.1 C`.
  - Output (`data_validation.py` -> `conflicting_findings`): Flags `"Conflict: Patient denied fever, but measured body temperature indicates fever."`

---

### Use Case 5: Neurological Emergency, Hypotension, or Sepsis Screen
- **Stroke / Neuro Warning:** Narrative containing `"facial droop"`, `"slurred speech"`, `"sudden weakness"`, `"seizure"`, `"unresponsive"`, or `"altered mental status"` triggers `RED_FLAG_NEUROLOGICAL_EMERGENCY` and retrieves `REF_NEURO_004`.
- **Hypotension / Sepsis:** `body_temperature = 39.0 C`, `heart_rate = 118`, `blood_pressure_systolic = 82` triggers `RED_FLAG_HYPOTENSION` (`SBP < 90 mmHg`) and retrieves `PROTO_SEPSIS_003`.

---

### Use Case 6: Non-Urgent Optional Medical Imaging (`TOOL_03`)
- **Non-Urgent Case:** `reported_symptoms = ["Ankle sprain"]`, normal vitals, `image_references = [{"image_path": "ankle.png", "image_type": "X-ray"}]`. `TOOL_03` runs PNG/JPEG/DICOM preprocessing (orientation correction, aspect-ratio-preserved resize, intensity normalization) and optional `DenseNet-121` (`densenet121-res224-all`) when enabled, while always requiring radiologist review.
- **Urgent Case:** Same image attached to a hypoxemic chest-pain patient (`SpO2 = 90%`). Because `escalation_triggered` is `True`, the orchestrator **defers `TOOL_03`** so urgent escalation is never delayed.

---

### Use Case 7: Graceful Tool Failure Recovery
- **Scenario:** If a tool fails at runtime (e.g., `TOOL_04` RAG service exception), the workflow catches the error, logs `status="failed"` in `tool_trace`, appends the error to `errors`, continues remaining tools, and surfaces `tool_failures` inside the generated triage report.

---

### Use Case 8: Role-Based Access Control (RBAC) & Audit Trail
- **Missing Token:** Every route that starts, changes, reads or validates an encounter (run, upload, answer, validate, list, read, reports, audit, patient history, alerts) returns **`401 Unauthorized`** without `Authorization: Bearer <token>`. A role field in the body does not change this. Health, model status and synthetic sample/scenario routes stay open.
- **Unauthorized Role:** A valid token for a role outside the allowed clinical roles returns **`403 Forbidden`**. An unknown token also returns **`403`**.
- **Authorized Validation:** A valid physician token returns **`200 OK`**, sets the reviewer ID and role from the token (the body values are ignored), updates persistence (`TOOL_06`), and records events queryable at `GET /api/reports/{encounter_id}/audit`. Audit events live in process memory only; a restart clears them.
- **Token limits:** Tokens are static demo strings with no expiry, no revocation and no record of who holds them. Changing a token needs a server restart. This is not hospital SSO.

---

## 5. Quick Reference: Clinical Thresholds & Rules

| Check Type | Parameter / Condition | Threshold / Rule | Source File |
| :--- | :--- | :--- | :--- |
| **Critical Escalation** | Oxygen Saturation (`SpO2`) | `<= 92%` (`RED_FLAG_HYPOXEMIA`) | `backend/app/safety/clinical_guardrails.py` |
| **Critical Escalation** | Cardiopulmonary Symptoms | Chest pain + dyspnea, or chest pain with `age >= 50` | `backend/app/safety/clinical_guardrails.py` |
| **Critical Escalation** | Heart Rate (`HR`) | `>= 130` or `<= 40` bpm, or `> 100` with chest pain/dyspnea | `backend/app/safety/clinical_guardrails.py` |
| **Critical Escalation** | Systolic BP (`SBP`) | `< 90 mmHg` (`RED_FLAG_HYPOTENSION`) | `backend/app/safety/clinical_guardrails.py` |
| **Critical Escalation** | Respiratory Rate (`RR`) | `>= 28` or `<= 8` breaths/min | `backend/app/safety/clinical_guardrails.py` |
| **Critical Escalation** | Neurological Keywords | `facial droop`, `slurred speech`, `unresponsive`, `seizure`, `sudden weakness`, `altered mental status` | `backend/app/safety/clinical_guardrails.py` |
| **Plausibility Bounds** | HR / SBP / DBP / SpO2 / Temp / RR | `20–260` / `40–280` / `20–180` / `40–100` / `25–45 C` / `2–70` | `backend/app/safety/data_validation.py` |
