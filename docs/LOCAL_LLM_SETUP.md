# Local and hosted LLM planner

Agentix_1 uses Qwen3 1.7B through Ollama for the portfolio demo. Each planning call receives the current observations and concrete choices. Ollama uses a JSON schema that enumerates those choices, and the backend checks the selected tool, question, or action before it runs. The trace shows the provider, model, choice, and action purpose alongside verified observations. Vital-sign completeness comes from the safety analyzer.

## Local portfolio

Install [Ollama](https://ollama.com/download) and start the Ollama app. If you use the terminal server, run `ollama serve` in a separate terminal. Download the model once.

```powershell
ollama pull qwen3:1.7b
```

Use these settings in the backend environment or local `.env`.

```dotenv
AGENTIX_LLM_PROVIDER=ollama
AGENTIX_LLM_MODEL=qwen3:1.7b
AGENTIX_REQUIRE_LLM_PLANNER=true
AGENTIX_OLLAMA_BASE_URL=http://localhost:11434/v1
AGENTIX_ENABLE_LOCAL_MODELS=false
AGENTIX_ENABLE_MCP_TOOLS=true
```

`AGENTIX_ENABLE_LOCAL_MODELS` controls the separate Transformers models. Ollama runs Qwen independently, and MCP still runs the clinical tools. The planner calls the loopback Ollama endpoint, so the local profile uses neither a remote planner nor an API key.

## Why this model

On the workstation's GTX 1650 SUPER with 4 GB VRAM, both installed Qwen3 models processed the same 12 scripted decision points with the initial strict Ollama prompt. The 1.7B model matched **11 of 12** expected choices. The 4B model matched **10 of 12**. After the first request, observed latency was roughly **1.7–2.5 seconds** per decision for 1.7B and **3.9–6.2 seconds** for 4B. Ollama showed 1.7B entirely on the GPU and 4B split between CPU and GPU. The first request can take substantially longer while weights load. With the final prompt, a live synthetic case showed six recorded 1.7B decisions through report generation and subsequent clinician approval. Clinical validation remains open.

## Hosted API profile

Set the backend environment as follows. Inject the key from your deployment secret store.

```dotenv
AGENTIX_LLM_PROVIDER=openai
AGENTIX_LLM_MODEL=gpt-4.1-mini-2025-04-14
AGENTIX_REQUIRE_LLM_PLANNER=true
AGENTIX_OPENAI_API_KEY=<server-side secret>
```

This configuration uses [GPT-4.1 mini](https://developers.openai.com/api/docs/models/gpt-4.1-mini) and the Chat Completions JSON schema response format. Keep hosted testing synthetic until the deployment and data-handling arrangements are authorized for patient data.

## Failure behavior

If the provider is unavailable or returns an invalid choice, the encounter pauses. **Retry LLM planner** resumes the same decision from its checkpoint. Mandatory vital-sign checks and escalation run independently, and clinicians retain report approval and triage completion. The baseline and rule planner remain available to offline evaluations with the LLM requirement explicitly disabled.
