# Agentix_1 full-app test report

Tested on 20 December 2026 from the local `main` working tree at base commit `0210716`, including the current uncommitted changes. The acceptance runs used synthetic patients, an isolated SQLite database and knowledge base, a real MCP subprocess, and Qwen3 1.7B through Ollama. The imaging run explicitly enabled the optional DenseNet model. All outcomes below describe software behavior on these inputs. Clinical validation remains open.

## Summary

The core workflow was usable end to end. **All nine shipped scenario variants reached clinician review**, with **48 recorded Ollama decisions** and **69 successful MCP tool calls**. The frontend build passed. The backend suite had **105 passes and one skip** for an optional pretrained NLP test. The live checks exposed defects in report accuracy, original intake retention, and restart recovery.

## Remediation verification

The findings below record the original acceptance run. Subsequent work on local `main` addressed the four functional defects and reran the cases that exposed them.

| Area | Follow-up result |
| --- | --- |
| Intake retention | P006 approval preserved the original narrative and medical history in the saved intake. New measurements and notes update the working record while the original submission remains available. |
| Report accuracy | Live P004 kept its resolved headache out of current symptoms. Live P006 retained “chest discomfort” as the symptom label while keeping the safety alert. Ollama still selected the steps, and the report assembled its prose from checked structured fields. |
| Restart recovery | A fresh backend reopened pending P004 with all five Ollama decisions. Browser approval and completion succeeded. The same backend could also read the reviewer audit event recorded earlier for P006. |
| Image eligibility | The same synthetic gradient produced zero candidate findings in a live rerun. The eligibility check rejects obvious format, metadata, and image-structure problems. It does not establish diagnostic reliability or identify every unrelated image. |

The follow-up backend suite passed **107 tests**, with one optional pretrained-model test skipped. The restart check used SQLite. Hosted-provider, PostgreSQL deployment, multi-user load, and clinical validation remain separate checks. Records overwritten by earlier builds and checkpoints that existed only in memory do not get reconstructed by this update.

## Working and verified

| Feature | Evidence |
| --- | --- |
| Intake and LLM orchestration | The browser loaded a scenario, accepted a 16-bit image, and streamed progress. The live scenario batch exercised tool choice, follow-up questions, protocol lookup, search refinement, and report generation. The portfolio profile rejected baseline-only requests. |
| Vital signs and reassessment | P001 and P007 paused for missing measurements and resumed after synthetic answers. Adding notes and an SpO₂ reading of 88 to the existing P002 baseline encounter triggered a hypoxemia alert and moved it up the urgency queue. The new reading and addendum remained in history after sign-off. |
| Alert handoff and audit | A clinician claimed and acknowledged an alert in the browser. The API rejected acknowledgment before claim and acknowledgment by a different clinician. The browser received alert snapshots over WebSocket and displayed the audit trail. |
| Review, completion, and history | Browser approval and **Complete Triage** removed the encounter from the active queue. Patient History reopened the saved report. The API rejected early completion and returned the same result on duplicate completion. Completion, the archived report, and alert handoff audit events survived opening the database in a fresh process. Original intake preservation had a separate failure described below. |
| Document approval and retrieval | Browser and API upload moved a synthetic TXT document from pending review to approved. The real MCP integration suite verified approved-document retrieval. The automated suite also exercised document ingestion and failure paths. |
| Authorization | Protected endpoints rejected missing and invalid clinician tokens. The automated suite also covered unauthorized roles and alert ownership. |
| Experimental X-ray path | The browser uploaded a synthetic 16-bit PNG. Ollama selected the image tool, and DenseNet-121 ran through MCP on CUDA in **329 ms** of inference time. The separate CPU tool check also completed. The upload API rejected a TXT file with HTTP 415. |
| Planner failure handling | Automated tests verified the pause and retry path while safety checks and escalation stayed active. The hosted OpenAI request and schema were tested with mocks. |

## Live synthetic scenarios

Active processing time includes all model and tool work through the clinician-review checkpoint. It excludes time spent entering follow-up answers. Each row is one run and these timings are not a load test.

| Scenario | Safety status | Follow-ups | LLM decisions | Active time | Observation |
| --- | --- | ---: | ---: | ---: | --- |
| P001 | Urgent | 2 | 7 | 32.93 s | Raised the hypoxemia alert and asked for blood pressure and respiratory rate. |
| P002 baseline | Routine | 0 | 5 | 23.35 s | Preserved negated difficulty breathing. The generated explanation denied protocol references even though the structured report listed them. |
| P002 deterioration | Urgent | 0 | 5 | 25.63 s | Raised the hypoxemia alert on the supplied lower oxygen reading. |
| P003 | Elevated | 0 | 5 | 25.56 s | Recorded the contradiction between denied fever and measured temperature. |
| P004 | Routine | 0 | 5 | 24.10 s | Incorrectly listed a resolved historical headache as a current symptom. The explanation also denied available protocol references. |
| P005 | Routine | 0 | 5 | 25.07 s | Preserved the explicit negations. The explanation misstated missing information. |
| P006 | Urgent | 0 | 5 | 24.02 s | Added explicit chest pain to the reported chest discomfort. The risk tool and alert agreed on the resulting red flag. |
| P007 | Elevated | 1 | 6 | 39.48 s | Asked for SpO₂ and retained the other gaps. The generated explanation omitted the newly recorded SpO₂ when describing available vitals. |
| P008 | Routine | 0 | 5 | 23.71 s | All six vitals were present and NEWS2 was 0. The decision trace kept the vitals correct. The report explanation still incorrectly said protocol references were unavailable. |

## Confirmed gaps

1. **Report verification misses contradictions.** All nine reports passed the current verifier. P002 baseline, P004, and P008 still denied protocol references that their structured reports listed. P005 denied missing details that appeared on its missing-information list. P007's explanation said no vital signs besides heart rate were provided even after SpO₂ was recorded. The checks also accepted P004's resolved headache as current and P006's extra chest-pain label because those labels had already entered structured tool output.
2. **Signing off can overwrite original intake fields.** After the P002 reassessment, approval, and completion, its exported history contained the updated vitals, the clinician addendum, and the report. The original `patient_description` and `medical_history` fields were absent. A separate P006 approval reproduced the loss with both fields populated before approval. Some records also switch from `vital_signs` to `raw_vital_signs` after sign-off.
3. **Paused encounters cannot resume in a fresh process.** A fresh backend using a copy of the same database could load the pending P008 report. Its five decision-trace entries were absent and approving the encounter returned HTTP 404. The human approval event for completed P002 was also absent from the fresh-process audit endpoint. Its completion and alert acknowledgment events persisted.
4. **The image path will score an arbitrary valid image.** The synthetic grayscale gradient received five displayed candidate findings. That verifies inference and the 16-bit pipeline. It also exposes missing input-quality and modality rejection. The earlier radiologist-labeled pneumothorax test remains the relevant evidence for measured misses. [Imaging benchmark](../evaluation/results/pneumothorax_pretrained_comparison.json)
5. **Hosted operation and deployment remain unverified.** No live paid-provider request, multi-user load test, hospital integration, or clinical validation ran in this review. The current WebSocket supplies snapshots, and the configured clinician tokens are prototype credentials.

## What to add next

1. **Preserve the original encounter and amendments.** Keep original narrative and medical history across approval. Store clinician addenda and new vitals without replacing the original intake, and add a regression that compares history before and after approval, completion, and a fresh-process read.
2. **Verify source facts all the way into the report.** Keep a symptom's original phrase and temporal status alongside its normalized term. Add P004 and P006 regressions. Compare report prose against authoritative vitals, missing-data lists, and protocol references. Use the structured report template when the prose conflicts with those fields. Keep the LLM as the workflow planner.
3. **Persist checkpoints, decision traces, and reviewer audit events.** Test resuming pending questions and report approval in a fresh backend process. Verify the clinician, timestamp, and action survive for approval as well as for completion and alerts.
4. **Add an image eligibility check before inference.** Verify the expected X-ray input and decline unusable or unrelated images. Keep candidate findings experimental while model and threshold validation remain open.
5. **Add release and deployment checks.** Run a small real-model smoke suite for each release, and add a hosted synthetic-case check when credentials are available. For a shared deployment, verify simultaneous-workstation behavior and alert delivery, then address identity, storage, and audit controls.
