# Agentix_1 — Specialized Tools Reference (`TOOL_01`–`TOOL_08`)

> **Scope note (current):** TOOL_01 to TOOL_08 all run in the agent. TOOL_02 runs in the mandatory safety node and is never chosen by the agent. TOOL_03 runs only when the case has an image, the settings allow imaging, and no urgent escalation fired. TOOL_03 uses real `torchxrayvision` chest X-ray weights. PACS, HL7/FHIR ingestion, CT/MRI models and the external ML risk model are **future work**. See [Future Work](FUTURE_WORK.md).

[← Back to Main README](../README.md) | [User & Business Guide](USER_AND_BUSINESS_GUIDE.md) | [Production Roadmap →](PRODUCTION_ROADMAP.md)

---

## Implementation Summary

**All 8 tools (`TOOL_01`–`TOOL_08`) are implemented** in `backend/app/tools/`, wired into the single-orchestrator LangGraph workflow (`backend/app/agents/workflow.py`), and exposed with typed Pydantic input/output schemas and LangChain `@tool` wrappers.

> **Implementation Scope & Verified Real Models:**  
> - **Core & Optional AI (`TOOL_01`–`TOOL_08`):** `TOOL_01` runs bilingual EN/FR Clinical NER + `SNOMED-CT`/`ICD-10-CM`/`RxNorm` normalization with the neural NER model `d4data/biomedical-ner-all` (5.2 s CUDA load); `TOOL_02` runs explicit unit conversion, PALS pediatric/adult/pregnancy pathways, official `RCP-NEWS2-2017`, timestamped trends, and FHIR R4/HL7v2 ORU parsers (no device route is exposed); `TOOL_03` runs PNG/JPEG/DICOM/CT/MRI preprocessing, upload API, and optional real `torchxrayvision` `densenet121-res224-all` (`requirements-imaging.txt`). A PACS client exists but is not wired; `TOOL_04` runs Hybrid BM25 + Biomedical Concept Embeddings + RRF; `TOOL_05` runs `NEWS2` + `qSOFA` + deterministic red-flag rules (with external dataset training pipeline `scripts/train_risk_model.py`).  
> - **Honest Model Statuses:** CT, MRI, and nnU-Net models report `inference_status="unavailable"` until trained weights are supplied; Grad-CAM heatmaps remain `False`.

| ID | Tool Name | Priority | Status | Source File |
| :--- | :--- | :--- | :--- | :--- |
| `TOOL_01` | Medical NLP Extractor | Core | Implemented (EN/FR NER + SNOMED/ICD-10/RxNorm + Real ClinicalBERT) | `backend/app/tools/medical_nlp_tool.py` |
| `TOOL_02` | Vital Signs Analyzer | Core | Implemented (Explicit Units + PALS + RCP NEWS2 + Trends + FHIR/HL7v2) | `backend/app/tools/vital_signs_tool.py` |
| `TOOL_03` | Medical Image Analyzer | Optional | Implemented (DICOM/CT/MRI preprocessing + real DenseNet-121). PACS client not wired. | `backend/app/tools/medical_image_tool.py` |
| `TOOL_04` | Medical Knowledge Retrieval | Core | Implemented (Hybrid BM25 + Biomedical Embeddings + RRF) | `backend/app/tools/medical_rag_tool.py` |
| `TOOL_05` | Clinical Risk Assessment Engine | Core | Implemented (NEWS2 + qSOFA + Guardrails + External ML Loader) | `backend/app/tools/risk_assessment_tool.py` |
| `TOOL_06` | Patient Record Manager | Persistence | Implemented (Async SQLAlchemy + Audit) | `backend/app/tools/patient_record_tool.py` |
| `TOOL_07` | Triage Report Generator | Core | Implemented (Jinja2 + Pydantic + Synthesis) | `backend/app/tools/report_generator_tool.py` |
| `TOOL_08` | Clinical Escalation & Notification | Core (Safety) | Implemented (Deterministic Guardrail Trigger) | `backend/app/tools/escalation_tool.py` |

---

## Detailed Tool Breakdown & Examples

### `TOOL_01` — Medical NLP Extractor
- **File:** `backend/app/tools/medical_nlp_tool.py` (backed by `clinical_terminology_service.py`, `clinical_bert_service.py`, `llm_service.py`)
- **When the Agent Invokes It:** `orchestrator_node` routes to `nlp_node` when `raw_patient_description`, `raw_clinical_notes`, `raw_medical_history`, or `reported_symptoms` is non-empty and `extracted_nlp` is `None`. Skipped automatically when only numerical vital signs are provided.
- **Operations:**
  - **Bilingual EN/FR Deterministic Extraction:** Extracts symptoms, diseases/conditions, anatomy, medications, allergies, medical history, symptom severity, duration, onset, uncertainty markers, and negated findings.
  - **Neural NER Through the Model Stack:** When local models are enabled, `TOOL_01` uses `d4data/biomedical-ner-all` through the MCP server (CUDA, `5.2 s` cold load). Entities are mapped into clinical findings, medications/treatments, and a `tests` list without overwriting deterministic negation or temporal status. The checkpoint is configurable with `AGENTIX_NER_MODEL`. **English-only limitation:** French clinical text uses the deterministic French extraction pipeline without inventing neural entities.
  - **Negation & Temporal Extraction:** Clause- and coordination-aware negation scope (`don't have`, `no history of`, `ruled out`, `ne présente pas`, `aucun antécédent de`, contrastive `but`/`mais`) and explicit temporal status (`current`, `historical`, `resolved`, `unknown`). Model outputs never overwrite deterministic negation or temporal status.
  - **Terminology Normalization & Review Flags:** Maps entities to `SNOMED-CT`, `ICD-10-CM`, and `RxNorm` (returning `UNMAPPED` when no authoritative match exists) and sets `requires_human_review` + `review_reasons` on low-confidence, ambiguous, or unmapped entities.
- **Example Input (`MedicalNLPInput`):**
  ```json
  {
    "patient_description": "58-year-old with chest pain and shortness of breath for 2 hours. Denies fever, no abdominal pain.",
    "clinical_notes": "Patient takes aspirin, lisinopril. Allergy: penicillin. Troponin test ordered.",
    "medical_history": "History of hypertension and diabetes."
  }
  ```
- **Example Output (`NLPExtractionOutput`):**
  ```json
  {
    "symptoms": ["Chest pain", "Difficulty breathing"],
    "negated_symptoms": ["Fever", "Abdominal pain"],
    "anatomical_locations": ["chest"],
    "medical_history": ["Hypertension", "Diabetes"],
    "medications": ["aspirin", "lisinopril"],
    "allergies": ["penicillin"],
    "tests": ["Troponin test"],
    "symptom_duration": "for 2 hours",
    "warning_signs": ["Chest pain", "Difficulty breathing"],
    "missing_information": [],
    "uncertainty_markers": [],
    "normalized_entities": [
      {
        "original_text": "chest pain",
        "normalized_term": "Chest pain",
        "terminology_system": "SNOMED-CT",
        "terminology_code": "29857009",
        "negated": false,
        "temporal_status": "current",
        "mapping_status": "MAPPED"
      }
    ],
    "confidence": 0.88,
    "requires_human_review": false,
    "review_reasons": [],
    "extraction_method": "hybrid_deterministic_clinical_bert",
    "model_metadata": {
      "model_id": "d4data/biomedical-ner-all",
      "model_loaded": true,
      "device": "cuda",
      "inference_status": "completed"
    }
  }
  ```

---

### `TOOL_02` — Vital Signs Analyzer
- **File:** `backend/app/tools/vital_signs_tool.py` (backed by `clinical_scores_service.py`, `device_integration_service.py`)
- **When the Agent Invokes It:** `orchestrator_node` routes to `vitals_node` whenever `raw_vital_signs` is non-empty and `vital_signs_analysis` is `None`. `vitals_node` also cross-checks NLP negations against vital abnormalities via `detect_clinical_contradictions()`.
- **Operations:**
  - **Explicit Unit Conversion & Plausibility:** Converts explicit `°F` → `°C` and `kPa` → `mmHg` (recorded in `unit_conversions`; ambiguous units are rejected rather than guessed). Validates `PLAUSIBLE_VITAL_BOUNDS`, inverted blood pressure (`diastolic >= systolic`), and preserves `null` fields under `missing_measurements`.
  - **Age-Specific & Pregnancy Pathways:** Applies PALS pediatric age subdivisions (neonate, infant, toddler, preschool, school-age, adolescent), adult reference ranges, and separate pregnancy/gestational-age flagging for obstetric review.
  - **Complete RCP NEWS2 (`RCP-NEWS2-2017`):** Scores respiratory rate, SpO2 Scale 1 & Scale 2, supplemental oxygen, systolic BP, pulse, temperature, and consciousness/new confusion. Marks NEWS2 as `not_applicable` for patients `< 16` years and never assumes adult eligibility when age is unspecified.
  - **Timestamped Trends & Device Parsers:** Evaluates baseline-to-latest trends over timestamped readings (handling out-of-order or duplicate observations). The FHIR R4 `Observation`/Bundle and HL7v2 ORU `OBX` parsers exist in `device_integration_service.py`, but **no device route is exposed** (`POST /api/triage/device-ingest` was removed) and **no hospital feed is connected**. They are parsers only, not an integration.
- **Example Input (`VitalSignsAnalyzerInput` — Scenario `P001`):**
  ```json
  {
    "age": 58,
    "heart_rate": 115,
    "oxygen_saturation": 91,
    "blood_pressure_systolic": null,
    "blood_pressure_diastolic": null,
    "body_temperature": null,
    "respiratory_rate": null,
    "temperature_unit": "C",
    "pressure_unit": "mmHg"
  }
  ```
- **Example Output (`VitalSignsAnalysisOutput`):**
  ```json
  {
    "validated_measurements": {"heart_rate": 115.0, "oxygen_saturation": 91.0},
    "unit_conversions": [],
    "missing_measurements": ["Blood pressure", "Temperature", "Respiratory rate"],
    "invalid_measurements": [],
    "abnormal_findings": [
      "Elevated heart rate (115.0 bpm)",
      "Low oxygen saturation (SpO2=91.0%)"
    ],
    "safety_alerts": ["Critical hypoxemia detected (SpO2=91.0% <= 92%)"],
    "news2_result": {
      "applicable": true,
      "total_score": 5,
      "risk_band": "medium",
      "spec_version": "RCP-NEWS2-2017"
    },
    "trend_findings": [],
    "analysis_status": "completed"
  }
  ```

---

### `TOOL_03` — Medical Image Analyzer (Optional)
- **File:** `backend/app/tools/medical_image_tool.py` (backed by `medical_imaging_service.py`; upload route in `triage_routes.py`. `pacs_service.py` is prototype code and is not wired to a route.)
- **When the Agent Invokes It:** `orchestrator_node` routes to `image_node` **only when** `image_references` is non-empty, `image_analysis` is `None`, `settings.enable_optional_imaging_tool` is `True`, and **`escalation_triggered` is `False`**. When urgent escalation triggers, `TOOL_03` is deferred so critical care is never delayed.
- **Operations:**
  - **Preprocessing & Upload:** Supports PNG/JPEG (EXIF orientation, corruption detection, aspect-ratio preservation, normalization), DICOM (`pydicom` metadata, rescale slope/intercept, `MONOCHROME1`/`2`, VOI LUT), CT (Hounsfield Units & windowing), MRI (sequence metadata & normalization), and multipart upload (`POST /api/triage/upload-image`). A PACS DICOMweb client (`QIDO-RS`, `WADO-RS`, `STOW-RS`) exists in `pacs_service.py`, but **no PACS route is exposed and no PACS server is connected**. It is prototype code only.
  - **Optional Real `DenseNet-121` Inference:** When `AGENTIX_ENABLE_DENSENET=true` and `requirements-imaging.txt` dependencies are installed, runs `torchxrayvision` `densenet121-res224-all` on chest X-rays, returning raw uncalibrated scores across all 18 supported pathologies (`Atelectasis`, `Consolidation`, `Infiltration`, `Pneumothorax`, `Edema`, `Emphysema`, `Fibrosis`, `Effusion`, `Pneumonia`, `Pleural_Thickening`, `Cardiomegaly`, `Nodule`, `Mass`, `Hernia`, `Lung Lesion`, `Fracture`, `Lung Opacity`, `Enlarged Cardiomediastinum`).
  - **Measured Runtime (`evaluation/results/imaging_results.json`, CPU build):** model load `237.58 ms` with weights cached on disk, preprocess mean `41.42 ms`, inference mean `224.44 ms` (p50 `216.78 ms`, p95 `293.97 ms`) over 20 runs. Repeat runs give the same scores (delta `0.0`). The agent chose `TOOL_03` on its own in an end-to-end run; the tool returned `success` and the report verification was `supported` with 13 claims checked.
  - **Honest Limitations:** Model scores are **raw and uncalibrated** (not calibrated clinical probabilities), runtime was measured on public torchxrayvision test images and **not** on a labelled clinical dataset, `Grad-CAM` localization is `False`, and CT/MRI/nnU-Net diagnostic models report `inference_status="unavailable"` until trained weights are supplied.
- **Example Input (`MedicalImageInput`):**
  ```json
  {
    "image_path": "chest_xray_phantom.png",
    "image_type": "X-ray",
    "clinical_context": "Chest pain and dyspnea"
  }
  ```
- **Example Output (`MedicalImageAnalysisOutput`):**
  ```json
  {
    "image_type": "X-ray",
    "preprocessing_status": "completed",
    "model_configured": true,
    "dependencies_installed": true,
    "weights_available": true,
    "model_loaded": true,
    "inference_status": "completed",
    "clinical_validation_status": "unvalidated_prototype",
    "model_id": "densenet121-res224-all",
    "device": "cuda",
    "candidate_findings": [
      {"pathology": "Lung Opacity", "raw_score": 0.5621, "calibrated": false},
      {"pathology": "Effusion", "raw_score": 0.4812, "calibrated": false}
    ],
    "grad_cam_available": false,
    "limitations": [
      "Scores are raw uncalibrated model outputs, not clinical probabilities.",
      "Radiology interpretation by a qualified clinician is required."
    ],
    "analysis_status": "completed",
    "preliminary_notice": "Image findings are preliminary and must be interpreted by qualified medical professionals."
  }
  ```

---

### `TOOL_04` — Medical Knowledge Retrieval (RAG)
- **File:** `backend/app/tools/medical_rag_tool.py` (backed by `embedding_service.py` and `medical_protocol_service.py`)
- **When the Agent Invokes It:** `orchestrator_node` routes to `rag_node` once clinical context (`extracted_nlp`, `vital_signs_analysis`, or `reported_symptoms`) is available and `retrieved_protocols` is `None`.
- **Operations:** Searches indexed JSON documents in `knowledge_base/` using Hybrid **Okapi BM25 + Biomedical Concept Embeddings + Reciprocal Rank Fusion (RRF)** (`hybrid_bm25_biomedical_embeddings`) and returns matching passages with document IDs, versions, and approval status (`approved_protocol` vs `reference_guideline`).
- **Example Input (`MedicalRAGInput` — Scenario `P001`):**
  ```json
  {
    "clinical_question": "Emergency triage protocol for Chest pain, Difficulty breathing",
    "symptoms": ["Chest pain", "Difficulty breathing"],
    "observations": ["Elevated heart rate (115.0 bpm)", "Low oxygen saturation (SpO2=91.0%)"],
    "protocol_category": "Emergency triage"
  }
  ```
- **Example Output (`KnowledgeRetrievalOutput`):**
  ```json
  {
    "protocol_references": [
      "PROTO_CARDIO_001: Acute Chest Pain and Suspected Acute Coronary Syndrome Triage Protocol (Prototype Reference) (v1.0-synthetic)",
      "PROTO_RESP_002: Acute Respiratory Distress and Hypoxemia Triage Protocol (Prototype Reference) (v1.0-synthetic)"
    ],
    "retrieval_confidence": 0.3327
  }
  ```

---

### `TOOL_05` — Clinical Risk Assessment Engine
- **File:** `backend/app/tools/risk_assessment_tool.py` (backed by `clinical_scores_service.py`, `risk_model_service.py`, and `scripts/train_risk_model.py`)
- **When the Agent Invokes It:** `orchestrator_node` routes to `risk_node` when clinical context exists and `risk_assessment` is `None`.
- **Operations:** Computes standardized **NEWS2** and **qSOFA** scores over documented vitals without imputing missing values, evaluates deterministic red-flag rules (`evaluate_clinical_guardrails`), optionally runs an externally validated ML model artifact if present (`validated_risk_model.joblib`), flags insufficient evidence when parameters are missing, and always sets `assessment="requires_professional_review"`.
- **Example Input (`RiskAssessmentInput` — Scenario `P001`):**
  ```json
  {
    "symptoms": ["Chest pain", "Difficulty breathing"],
    "vital_signs": {"heart_rate": 115, "oxygen_saturation": 91},
    "patient_context": {"age": 58, "warning_signs": ["Chest pain", "Difficulty breathing"]}
  }
  ```
- **Example Output (`RiskAssessmentOutput`):**
  ```json
  {
    "identified_risk_factors": [
      "Age >= 50 (58 years)",
      "Reported chest pain / discomfort",
      "Reported respiratory distress / dyspnea"
    ],
    "critical_alerts": [
      "RED_FLAG_HYPOXEMIA",
      "RED_FLAG_CHEST_PAIN_DYSPNEA",
      "RED_FLAG_TACHYCARDIA_WITH_CARDIOPULMONARY_SYMPTOMS"
    ],
    "insufficient_evidence_flags": [
      "NEWS2 incomplete (missing: respiratory_rate, blood_pressure_systolic, body_temperature)",
      "Missing vital measurements: Blood pressure, Temperature, Respiratory rate"
    ],
    "proposed_acuity_band": "immediate_urgent_review_proposed",
    "news2_score": 5,
    "news2_risk_band": "medium",
    "qsofa_score": null,
    "risk_score": null,
    "model_status": "clinical_rules_and_news2_only",
    "assessment": "requires_professional_review",
    "model_version": "news2-qsofa-guardrails-v1",
    "rule_set_version": "ed-redflags-v1.0"
  }
  ```

---

### `TOOL_06` — Patient Record Manager
- **File:** `backend/app/tools/patient_record_tool.py` (backed by `backend/app/database/repositories.py`)
- **When the Agent Invokes It:**
  1. **`operation="read"`** in `intake_node` at encounter initialization to retrieve prior encounters for `patient_id` and record a `PATIENT_RECORD_READ` audit entry.
  2. **`operation="write"`** in `documentation_node` **after** clinician HITL validation (`Approve`, `Modify`, or `Reject`), persisting the final report, `tool_trace`, `human_decision`, and `PATIENT_RECORD_WRITE` audit log.
- **Example Input (`PatientRecordInput` — Read):**
  ```json
  {
    "patient_id": "P001",
    "encounter_id": "ENC-3F4FEABDA8",
    "operation": "read"
  }
  ```
- **Example Output:**
  ```json
  {
    "patient_record": {"patient_id": "P001", "prior_encounters": []},
    "encounter_information": {},
    "operation_status": "completed",
    "audit_id": "AUD-91A2B3C4D5E6"
  }
  ```

---

### `TOOL_07` — Triage Report Generator
- **File:** `backend/app/tools/report_generator_tool.py`
- **When the Agent Invokes It:** `orchestrator_node` routes to `report_node` once all relevant tools have completed (or `iteration_count >= max_iterations`).
- **Operations:** Combines extracted symptoms, abnormal observations, warning signs, missing measurements, contradictions, retrieved protocol citations, risk assessment, and any `tool_failures` into a Jinja2 summary + bounded explanation, always marking `validation_status="pending_human_review"`.
- **Example Output (`ClinicalTriageReport` — Scenario `P001`):**
  ```json
  {
    "report_id": "RPT-CAD57307D9",
    "patient_id": "P001",
    "encounter_id": "ENC-3F4FEABDA8",
    "symptoms": ["Chest pain", "Difficulty breathing"],
    "clinical_observations": [
      "Elevated heart rate (115.0 bpm)",
      "Low oxygen saturation (SpO2=91.0%)"
    ],
    "missing_information": ["Blood pressure", "Temperature", "Respiratory rate"],
    "supporting_protocols": [
      "PROTO_CARDIO_001: Acute Chest Pain and Suspected Acute Coronary Syndrome Triage Protocol (Prototype Reference) (v1.0-synthetic)",
      "PROTO_RESP_002: Acute Respiratory Distress and Hypoxemia Triage Protocol (Prototype Reference) (v1.0-synthetic)"
    ],
    "safety_status": "urgent_human_assessment_required",
    "proposed_priority": "requires_professional_assessment",
    "validation_status": "pending_human_review"
  }
  ```

---

### `TOOL_08` — Clinical Escalation and Notification Tool
- **File:** `backend/app/tools/escalation_tool.py`
- **When the Agent Invokes It:** Immediately after **every** analytical tool (`nlp_node`, `vitals_node`, `image_node`, `rag_node`, `risk_node`), the graph enters `safety_gate_node`, which runs `evaluate_clinical_guardrails()`. Whenever any critical rule fires and `escalation_triggered` is `False`, the workflow immediately routes to `escalation_node` (`TOOL_08`) without waiting for optional tools or LLM consensus.
- **Example Input (`EscalationInput` — Scenario `P001`):**
  ```json
  {
    "patient_id": "P001",
    "encounter_id": "ENC-3F4FEABDA8",
    "alert_type": "RED_FLAG_HYPOXEMIA",
    "severity": "CRITICAL",
    "evidence": [
      "Low oxygen saturation (SpO2=91.0% <= 92%)",
      "Concurrent chest pain and difficulty breathing reported",
      "Elevated heart rate (HR=115.0 bpm) with cardiopulmonary symptoms"
    ],
    "recipient_role": "authorized_clinical_staff"
  }
  ```
- **Example Output (`EscalationOutput`):**
  ```json
  {
    "alert_id": "ALT-71F3A4C6F3",
    "alert_type": "RED_FLAG_HYPOXEMIA",
    "severity": "CRITICAL",
    "notification_status": "dispatched",
    "audit_reference": "AUD-067564E379EE"
  }
  ```

---

## Phase 3 Evaluation Coverage & Reliability Limitations
- **`TOOL_01`:** Evaluated separately on controlled English (`micro_f1=0.96`, `macro_f1=0.96`) and French (`micro_f1=0.875`, `macro_f1=0.60`) vignettes in `evaluation/datasets/nlp_eval_en_fr.json`.
- **`TOOL_02`:** Verified `5/5` (`100%`) against independent `RCP-NEWS2-2017` reference cases (`evaluation/datasets/news2_reference_cases.json`), including Scale 1, Scale 2, `< 16` exclusion, and missing-age exclusion.
- **`TOOL_03`:** Corrupted-image and unavailable CT/MRI failure paths verified. Real `densenet121-res224-all` CPU inference ran on four public test images: load `237.58 ms`, preprocess mean `41.42 ms`, inference mean/p50/p95 `224.44`/`216.78`/`293.97 ms`, repeat score delta `0.0`. Separate radiologist-labeled benchmarks report findings, misses, and false alarms. See [Observed Test & Verification Results](PROJECT_REPORT.md#3-observed-test--verification-results).
- **Reliability Suite:** Structured failure cases (empty records, missing vitals, contradictions, invalid units, out-of-range values, corrupted images, invalid FHIR/HL7v2, unconfigured PACS) verified in `tests/test_phase3_evaluation.py`.
