# Local LLM setup (free, offline)

**Default path:** the app already runs a free local model with no setup. The MCP server
serves `Qwen/Qwen2.5-0.5B-Instruct` on CUDA and the decision trace shows `hf_local:mcp`.
This is the configuration used in the acceptance report.

**Optional path:** this page explains how to run a larger local model through Ollama,
for a machine with more video memory. No API key is needed in either case, and no
patient text leaves the machine.

## Why a small model is enough

The model only picks the next step from the options the code gives it.
The safety rules, red flags, risk score and clinician approval stay in Python.
A model cannot skip a safety check.

## Install

```powershell
winget install Ollama.Ollama
ollama serve
ollama pull qwen2.5:7b-instruct
```

Then set these lines in `.env` at the project root:

```
AGENTIX_LLM_PROVIDER=ollama
AGENTIX_LLM_MODEL=qwen2.5:7b-instruct
AGENTIX_OLLAMA_BASE_URL=http://localhost:11434/v1
```

Start the backend as usual. The decision trace shows `mode=ollama` on each step.

## Model choice by hardware

| Hardware | Model | Why |
| --- | --- | --- |
| 4 GB GPU, 16 GB RAM or more | `qwen2.5:7b-instruct` (Q4, 4.7 GB) | Best quality that still fits. Part of it runs on the CPU, so it is slower. |
| 4 GB GPU, low RAM | `qwen2.5:3b-instruct` (Q4, 1.9 GB) | Fits fully on the GPU. Faster. Weaker on long text. |
| 6–8 GB GPU | `qwen2.5:7b-instruct` | Fits fully on the GPU. |
| No GPU | `qwen2.5:3b-instruct` | Usable speed on a modern CPU. |

Do not use `qwen3:4b` here. It is a thinking model. With Ollama, it writes long
hidden reasoning and does not answer the JSON order. The agent then falls back to
the rule-based planner. Use `think: false` models, like Qwen2.5-Instruct.

## What the code does for local models

- It calls the native Ollama endpoint `POST /api/chat`.
- It sets `think: false`. This stops hidden reasoning.
- It sets `format: json` and `temperature: 0`.
- It asks once more if the reply has no allowed action.
- It falls back to the rule-based planner if the reply is still invalid.
- It writes `mode=ollama` in the decision trace for each LLM step.

## Limits

- A local 3B or 7B model writes less fluent text than a hosted model.
- The rule-based fallback is still active, so a slow or broken model does not block triage.
- The model is advisory. A qualified clinician must validate every report.

## Measured on this PC

Hardware: Intel i5-12400F, 32 GB DDR4-3200, GTX 1650 Super 4 GB.
Model: `qwen2.5:7b-instruct` Q4, split between the GPU and the CPU.

| Case | Decisions by the model | End-to-end |
| --- | --- | --- |
| Chest tightness, 57 years, complete vitals | 3 | 51 s |
| Fever, no temperature | 2 | 23 s |

Each model decision takes about 10–18 s. The safety checks and tools add a few seconds.
If you need faster answers, use `qwen2.5:3b-instruct`. It fits fully on the 4 GB GPU.

## Check it works

1. `ollama serve` runs in one terminal.
2. Start the backend and send a case.
3. Open the decision trace. At least one step must show `mode=ollama`.
4. If no step shows `mode=ollama`, the model failed and the rule-based planner answered.
   Check `ollama list` and the model name in `.env`.
