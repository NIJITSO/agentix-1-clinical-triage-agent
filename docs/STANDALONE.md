# Agentix standalone workstation

The standalone install serves the built browser interface and API from one local process. It starts with an empty patient queue, uses a generated clinician token, and stores encounters, workflow checkpoints, uploaded files, and protocols in its own instance directory. The synthetic scenario loader is disabled. The app remains a clinical decision-support prototype for evaluation.

## Clean installation

Run these commands from the source checkout with Python 3.12 or newer and Node.js 22 with npm. The installer creates a separate virtual environment, installs Python dependencies, and builds the UI with the npm lockfile. The installed instance contains the backend and built UI and can run outside the checkout.

For local inference, install and start Ollama, then run the following in PowerShell.

```powershell
ollama pull qwen3:1.7b
$instance = "$env:LOCALAPPDATA\Agentix"
python scripts/standalone.py --instance "$instance" install
python "$instance/agentix.py" check-llm
python "$instance/agentix.py" start
```

Open [http://127.0.0.1:8184/](http://127.0.0.1:8184/). In the instance `.env`, find `AGENTIX_CLINICIAN_TOKENS` and copy the portion before the first colon into the **Clinician token** field. Press Enter to unlock the queue. A custom instance directory is supported. `start --port 8185` serves it on a different local port.

## Hosted planner

For a new installation, use `install --provider openai`. For an existing instance, set the following in the instance `.env`. Supply the provider key through `AGENTIX_OPENAI_API_KEY` in that file or the process environment.

```dotenv
AGENTIX_LLM_PROVIDER=openai
AGENTIX_LLM_MODEL=gpt-4.1-mini-2025-04-14
```

Run `check-llm` before starting the workstation. The command sends a synthetic structured choice through the same planner used by triage. Then submit a synthetic intake in the running app and confirm that the decision trace names `openai`. When the planner is unavailable, triage can pause for retry. Hosted requests can include information from intake, so use synthetic data for provider testing.

## Backup and restore

Stop the workstation with Ctrl+C before running `backup` or `restore`. The backup directory must be outside the instance and must be new. The backup contains the SQLite database, including committed workflow and audit records, plus uploaded files and the current knowledge base. Keep the instance `.env` and its secrets separately. Store the backup in a protected location because it contains the saved encounter data and uploads.

```powershell
$backup = "$env:USERPROFILE\Agentix-backups\workstation-2026-12-21"
python "$instance/agentix.py" backup "$backup"

$recovery = "$env:LOCALAPPDATA\Agentix-Recovery"
python scripts/standalone.py --instance "$recovery" install
python "$recovery/agentix.py" restore "$backup"
python "$recovery/agentix.py" start --port 8185
```

Restore into a newly installed instance before first start. Restore checks the SQLite copy and refuses to overwrite a data directory. Sign in using the recovery instance's token, then check the active queue, patient history, and a pending review. Configure the recovery instance's provider credentials separately if you use a hosted LLM.

## Release verification

Two fresh Windows installations succeeded with Python 3.14.2 and Node.js 22.13.0. The first served the built UI, required a clinician token for the queue, and exposed an empty queue with synthetic scenarios disabled. Two manually supplied synthetic intakes each recorded five decisions from live Ollama and reached clinician review through MCP. The backend suite in the clean Python environment passed 109 tests with one optional pretrained-model test skipped.

The recovery installation reopened the pending report with its original decision trace. The clinician approved and completed the encounter after restore. Earlier completed history, approval and completion audit events, an approved protocol, and the uploaded document bytes were also recovered. The tests verified that backup refuses to run while the instance is active and that restore refuses to replace existing data.

The OpenAI profile passed the automated structured-response test and rejected a missing credential during installed preflight. The live hosted run still requires a valid provider credential.
