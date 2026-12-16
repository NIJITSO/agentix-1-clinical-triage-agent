# Model Stack and MCP Link

Agentix_1 runs every tool behind one local model server. The server speaks the
Model Context Protocol (MCP) over stdio. The FastAPI app is the MCP client.

```
Browser (React) ──HTTP──▶ FastAPI app ──MCP/stdio──▶ model server (mcp_server.py)
                                                        ├─ pretrained NLP model
                                                        ├─ pretrained embeddings
                                                        ├─ local language model
                                                        └─ deterministic engines
```

## Why MCP

- One process loads the weights once. The API process stays small.
- Every tool has one typed contract (`payload` JSON in, JSON out).
- The tool trace shows how each call was reached: `MCP` or `direct`.
- If the model server is down, the app still runs the tools in-process. The
  safety layer never depends on the transport.

## Tool → model binding

| Tool | Engine | Pretrained model | Notes |
| :--- | :--- | :--- | :--- |
| TOOL_01 | Clinical NER | `d4data/biomedical-ner-all` | Token classification, merged with the rule-based negation and terminology map |
| TOOL_02 | Vital signs | NEWS2 / PALS rule engine | Guidelines, no weights, cannot be disabled |
| TOOL_03 | Chest X-ray | `densenet121-res224-all` (torchxrayvision) | Advisory only |
| TOOL_04 | Protocol search | `pritamdeka/S-PubMedBert-MS-MARCO` | Biomedical embeddings fused with BM25 and SNOMED concepts |
| TOOL_05 | Risk | NEWS2 + qSOFA + guardrails | Deterministic; the report explains it |
| TOOL_06 | Record store | SQLite | Data engine |
| TOOL_07 | Report | `Qwen/Qwen2.5-0.5B-Instruct` | Local LLM summary, template fallback |
| TOOL_08 | Escalation | Deterministic dispatcher | Cannot be skipped |
| Orchestrator | Next-step choice | `Qwen/Qwen2.5-0.5B-Instruct` | JSON action constrained to the offered options |

Every neural model is optional. If the weights are missing, disabled, or the
model raises, the tool falls back to its deterministic path and the model page
shows the reason.

## GPU

The three neural models run on the CUDA device when it is available. The wheel
must be a CUDA build; the plain PyPI wheel on Windows is CPU-only.

```powershell
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu130 `
  "torch==2.14.1+cu130" "torchvision==0.29.1+cu130"
```

Set `AGENTIX_MODEL_DEVICE=auto` (default), `cuda` or `cpu`. The MCP client sets
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to limit fragmentation.

Measured on a GTX 1650 SUPER (4 GB):

| Item | CPU build | CUDA build |
| :--- | ---: | ---: |
| NER load | 5.1 s | 5.2 s |
| Embedding load | 1.0 s | 1.1 s |
| LLM load | 139 s | 2.9 s |
| Time to first question (P001) | 11.4 s | 5.4 s |
| Full run to clinician gate | 79.8 s | 34.8 s |
| GPU memory while all models are ready | — | 3.6–3.7 GB of 4 GB |

The GPU is almost full with the three models. A larger LLM, or the image model
on top, needs more video memory or a smaller local LLM.

## Configuration

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `AGENTIX_LLM_PROVIDER` | `hf` | `hf` = local model through MCP |
| `AGENTIX_ENABLE_LOCAL_MODELS` | `true` | Load pretrained weights |
| `AGENTIX_ENABLE_MCP_TOOLS` | `true` | Use the MCP server |
| `AGENTIX_NER_MODEL` | `d4data/biomedical-ner-all` | Clinical NER checkpoint |
| `AGENTIX_EMBEDDING_MODEL` | `pritamdeka/S-PubMedBert-MS-MARCO` | Retrieval embeddings |
| `AGENTIX_HF_LLM_MODEL` | `Qwen/Qwen2.5-0.5B-Instruct` | Local LLM |
| `AGENTIX_MODEL_DEVICE` | `auto` | `auto`, `cpu` or `cuda` |

## Endpoints

- `GET /api/system/models` — MCP link state, model state, load time, device, LLM mode.
- The UI page **Model Stack** shows the same data.

## Measured behaviour on this machine

- Test suite: 80 passed, 1 skipped. The skipped test needs real weights and an
  explicitly enabled model stack.
- MCP server: connected, 10 tools, 0 transport failures.
- Model load time (CUDA, cold): NER 5.2 s, embeddings 1.1 s, local LLM 2.9 s.
  On the earlier CPU build the local LLM took 139 s to load.
- Live encounter P001 (agent mode, local LLM): all 9 tool calls went through MCP;
  hypoxemia escalated before the first question; the agent asked for blood
  pressure and respiratory rate, then reached the clinician gate. Report RPT
  verified with 0 unsupported statements; approval persisted.
- The 0.5B model runs on CUDA with the other two models. It chose 20 of 39
  steps in the acceptance run; the guard rejected the other picks, one
  correction retry ran, and the deterministic planner finished those steps. The
  decision trace names the mode of each step, so this is visible, not hidden.
- GPU memory: 3.6–3.7 GB of 4.1 GB while all three models are ready. The image
  model is not loaded, and it may not fit beside them on a 4 GB card.

## Start order

The API starts the MCP server in its lifespan. The server preloads the three
neural models in a background thread. The first call that needs a model waits
for its weights.
