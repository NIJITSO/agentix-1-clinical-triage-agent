# Future Work — Set Aside From the Core Prototype

This project keeps one agent that observes, decides, asks and checks. The items below are
**not part of the current agent path**. They are listed here so the core stays small and honest.

## Not implemented, and not claimed

| Item | Where the code sits | State |
| :--- | :--- | :--- |
| PACS / DICOMweb (QIDO-RS, WADO-RS, STOW-RS) | `backend/app/services/pacs_service.py` | Prototype module only. No route, no configuration, no live server test. |
| CT and MRI diagnostic models | `backend/app/tools/medical_image_tool.py`, `backend/app/services/medical_imaging_service.py` | CT/MRI images are preprocessed, but the models report `inference_status="unavailable"` until trained weights are supplied. Only the chest X-ray model runs. |
| HL7 FHIR R4 and HL7v2 ORU device ingestion | `backend/app/services/device_integration_service.py` | Parsers only. The `/api/triage/device-ingest` route is removed. No hospital system was connected. |
| External ML risk model and its training script | `backend/app/services/risk_model_service.py`, `scripts/train_risk_model.py` | Not loaded. TOOL_05 returns rules and NEWS2/qSOFA only (`model_status="clinical_rules_and_news2_only"`). |

> **Note:** chest X-ray support (`TOOL_03`) is no longer on this list. It runs with real
> `torchxrayvision` `densenet121-res224-all` weights, and the agent can choose it when an image
> is attached. See [`TOOLS_REFERENCE.md`](TOOLS_REFERENCE.md#tool_03--medical-image-analyzer-optional).

## Why they are set aside

- They do not change the agent behaviour that this prototype studies: observations, choices,
  follow-up questions, verification, and safety outside the agent.
- Each one needs data, a real endpoint or a validated model that this repository does not have.
- A claim about interoperability without a connected system is not a result.

## To bring one back

1. Add a real, testable endpoint and credentials.
2. Add the tool to `build_agent_options` in `backend/app/agents/agent_observations.py`.
3. Keep it outside the deterministic safety path.
4. Add a test that fails when the integration is missing.

## Not planned for this prototype

- Multiple agents or MCP servers. One agent is easier to defend and to evaluate.
- Autonomous triage priority. A clinician always approves, modifies or rejects the report.
- Clinical validation. That needs an ethics approval, a protocol and a study. It is **not performed**.
