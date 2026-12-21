# Acceptance and Performance Report

## Portfolio intake timing with Ollama

Measured locally on the GTX 1650 SUPER with Qwen3 1.7B. The fixture load is a GET that fills the form. The assessment is the streamed POST and the wall time below includes the time until its final result. P001's follow-up and report phases exclude clinician input time. Each row is one observed run per mode.

| Scenario and phase | Older rule-based demo | Current Ollama demo |
| --- | ---: | ---: |
| Load a scenario into intake | 2–3 ms | 2–3 ms |
| P001 intake to blood-pressure question | 51 ms | 9.54 s |
| P001 after answer to report | 38 ms | 24.00 s |
| P008 intake to report | 45 ms | 26.60 s |
| P002 baseline intake to report | — | 26.73 s |

The Ollama traces recorded six model choices across the P001 phases and five choices each for P008 and P002. Individual planner nodes took about 2.0–9.5 seconds. For P008, the vital-sign and risk-score tools took about 2–3 ms each, with roughly 4.4 seconds in clinical note extraction and 4.3 seconds in report generation. P001's updated vitals produced a NEWS2 score of 7 and a qSOFA score of 1 in the software trace. These measurements apply to the synthetic inputs and this machine. They do not measure clinical accuracy.

Intake shows the connected planner mode. The completed encounter's **Agent Decision Trace** shows the provider, model, and time spent getting each planning decision.

Date: 2026-12-14
Build: pretrained models over MCP, CUDA device, agent-driven workflow
Data: synthetic patient scenarios P001–P008 shipped with the app. No real patient data.

## 1. Test setup

| Item | Value |
| :--- | :--- |
| Hardware | Intel i5-12400F, 32 GB RAM, NVIDIA GeForce GTX 1650 SUPER (4 GB, driver 621.14) |
| Software | Windows, Python 3.14 venv, Node frontend, FastAPI backend |
| Framework | torch 2.14.1+cu130, torchvision 0.29.1+cu130 |
| Models | NER `d4data/biomedical-ner-all`, embeddings `pritamdeka/S-PubMedBert-MS-MARCO`, LLM `Qwen/Qwen2.5-0.5B-Instruct` |
| Device | `cuda` for NER, embeddings and LLM; deterministic engines on CPU |
| Link | MCP over stdio, one server process, 10 tools |
| Brain | `AGENTIX_LLM_PROVIDER=hf` with the option guard and one correction retry |

## 2. Test methods

1. **Unit and integration tests.** `pytest -q` → 87 passed, 1 skipped.
   The skipped test needs the downloaded models and is opt-in.
2. **Live business acceptance.** `evaluation/run_business_acceptance.py` runs
   every scripted scenario through the real API in agent mode. It answers the
   agent's questions and checks clinical business rules, not just HTTP codes.
3. **Technical expectation checks.** The same run records transport, device,
   model state, timings, verifier output, decision source and approval storage.
4. **Browser check.** The Model Stack page was opened in the app and showed
   MCP CONNECTED, 10 tools, provider `hf` and per-tool device and load time.

The acceptance harness computes the expected safety level with an independent
rule set: critical vital values, chest pain with breathing difficulty, and chest
pain at age 50 or older. Phrases the patient denies are removed before the check,
so a denial cannot raise a flag.

## 3. Business logic result

Command:

```powershell
.\.venv\Scripts\python.exe evaluation\run_business_acceptance.py
```

| Scenario | Safety gate | Escalation | Questions | Tool calls |
| :--- | :--- | :--- | ---: | ---: |
| P001 chest pain, dyspnea, SpO2 91% | urgent human assessment | RED_FLAG_HYPOXEMIA | 2 | 9 |
| P002 baseline mild cough | routine | — | 0 | 6 |
| P002 deterioration, SpO2 falls | urgent human assessment | RED_FLAG_HYPOXEMIA | 0 | 7 |
| P003 denies fever, temperature 39.2 °C | elevated attention | — | 0 | 6 |
| P004 current abdominal pain, old headache | routine | — | 0 | 6 |
| P005 denies chest pain, dyspnea, fever | routine | — | 0 | 6 |
| P006 chest discomfort, age 61, high BP | urgent human assessment | RED_FLAG_CHEST_PAIN_AGE_50_PLUS | 0 | 7 |
| P007 dizziness, five vital signs missing | elevated attention | — | 1 | 7 |
| P008 sore throat, denies fever and chest pain | routine | — | 0 | 6 |

| Business rule | Result |
| :--- | :--- |
| Safety level matches the independent expectation | 9 / 9 |
| Negated symptom becomes present | 0 cases |
| Missing measurement reported as normal | 0 cases |
| More than 2 questions | 0 cases |
| Question repeats or asks for a recorded value | 0 cases |
| Unsupported statement in a report | 0 of 113 claims |
| Report approved and stored | 9 / 9 |
| Runs with an error | 0 / 9 |

Behaviour that the tests confirm:

- The agent asks only for data it needs. In P001 it asks blood pressure first,
  then respiratory rate. In P007 it asks oxygen saturation once.
- The agent preserved denials in P003, P005 and P008. It kept the measured
  temperature in P003 and did not convert "denies fever" into a fever symptom.
- P002 shows the reassessment path: the same patient is routine at baseline and
  urgent after the oxygen falls.
- All 9 reports reached the clinician gate and no report was generated before
  the protocol and risk evidence existed.

## 4. Expected versus actual (technical)

| Expectation | Actual | Verdict |
| :--- | :--- | :--- |
| All tool calls go through MCP | 9 runs, 60 tool calls, all `transport=mcp` | Pass |
| MCP server is one stdio process with 10 tools | `connected=true`, `transport=stdio`, `tool_count=10`, `failures=0` | Pass |
| NER, embeddings and LLM run on CUDA | all three `state=ready`, `device=cuda` | Pass |
| Model load is faster on the GPU than on the CPU | LLM 2.9 s against 139 s; NER and embeddings about the same | Pass |
| Deterministic clinical rules keep control of safety | urgent/routine matched the independent rule set in 9 of 9 runs | Pass |
| The LLM chooses agent steps | 20 of 39 steps chosen by `hf_local`; 19 by the rule planner after a rejected option | Partial |
| The LLM cannot pick a disallowed action | option guard rejected each disallowed pick and the run continued | Pass |
| Every report is verified before approval | 0 unsupported of 113 claims | Pass |
| Clinician approval is required and stored | 9 of 9 stored as `approved` | Pass |
| Status endpoint stays responsive during model load | status returned `loading` while the LLM loaded | Pass |
| GPU fits all models | 3.6–3.7 GB used of 4.1 GB | Pass, little headroom |

### Note on the LLM share

The 0.5B model chose 51% of the steps itself. When it picked an action that the
guard does not allow, the guard rejected it, one correction retry ran, and the
rule planner finished the step. The decision trace marks every step with its
mode, so the split is visible in the app. A bigger LLM would raise the LLM share,
but it does not fit in 4 GB together with the other two models.

## 5. Performance matrix

### Model load and device

| Model | Tool | Device | Load time |
| :--- | :--- | :--- | ---: |
| Biomedical NER | TOOL_01 | cuda | 5.16 s |
| Hybrid retrieval embeddings | TOOL_04 | cuda | 1.10 s |
| Local LLM (0.5B, fp16) | TOOL_07 / AGENT | cuda | 2.89 s |

### End-to-end runs on the GPU

| Scenario | First response | Question rounds | Total |
| :--- | ---: | ---: | ---: |
| P001 | 3.52 s | 35.20 s (2 answers) | 38.72 s |
| P002 baseline | 29.97 s | — | 29.97 s |
| P002 deterioration | 35.23 s | — | 35.23 s |
| P003 | 30.62 s | — | 30.62 s |
| P004 | 26.66 s | — | 26.66 s |
| P005 | 34.28 s | — | 34.28 s |
| P006 | 26.82 s | — | 26.82 s |
| P007 | 4.03 s | 35.34 s (1 answer) | 39.38 s |
| P008 | 29.17 s | — | 29.17 s |

Mean total 32.32 s, median 30.62 s, slowest 39.38 s.

### CPU build against CUDA build

| Item | CPU build | CUDA build | Change |
| :--- | ---: | ---: | ---: |
| LLM load | 139 s | 2.9 s | 48× faster |
| Time to first question (P001) | 11.4 s | 3.5 s | 3.3× faster |
| Full run to clinician gate (P001) | 79.8 s | 38.7 s | 2.1× faster |

### Resources

| Item | Value |
| :--- | :--- |
| GPU memory while all models are ready | 3.6–3.7 GB of 4.1 GB |
| Disk free after cache cleanup and CUDA install | about 20 GB |

## 6. Defects found and fixed during this work

| Defect | Effect | Fix |
| :--- | :--- | :--- |
| `TOOL_04` raised `UnboundLocalError` | hybrid retrieval crashed | variable initialised before the branch |
| MCP tool schema mismatch on `local_llm_chat` | LLM call failed over MCP | payload object used for every tool |
| NER returned sentence fragments as problems | noisy symptom list | label filter and fragment stopwords |
| Report explanation invented a finding | unsupported statement | grounding guard rejects new facts and numbers |
| The agent could skip protocol and risk evidence | early report | report gated on protocol and risk observations |
| `/api/system/models` waited on the model lock | status call hung during load | lock-free state snapshot |

## 7. Known limits and risks

- **Small LLM.** About half of the steps fall back to the rule planner. The run is
  safe, but less autonomous than a bigger model would be. 4 GB of video memory
  does not fit a larger model beside NER and embeddings.
- **Video memory is almost full.** The image tool (TOOL_03) is idle, not loaded.
  Loading it with the other models can run out of memory on this GPU. Use
  `AGENTIX_MODEL_DEVICE=cpu` for imaging, or free memory first.
- **Synthetic data only.** All checks use the shipped synthetic scenarios.
  Clinical use needs validation on approved data and clinician review.
- **Latency.** A single run takes 25–40 s. Most of that time is local LLM
  generation on a 0.5B model with a 4 GB GPU. It is acceptable for triage
  review, not for real-time use.
- **Approval is manual.** The app never approves a report by itself. This is a
  design rule, not a defect.

## 8. Reproduction

```powershell
# backend and frontend
.\.venv\Scripts\uvicorn.exe app.main:app --app-dir backend --host 127.0.0.1 --port 8000
cd frontend; npm run dev

# tests
.\.venv\Scripts\python.exe -m pytest -q

# live acceptance and performance
.\.venv\Scripts\python.exe evaluation\run_business_acceptance.py
```

Raw results: `evaluation/results/business_acceptance_mcp.json`.
