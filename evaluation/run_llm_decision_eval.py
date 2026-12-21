"""Measure the local LLM's next-step choices against ground truth.

Unlike `run_agent_evaluation.py` (which compares the deterministic planner with the
fixed baseline), this evaluation asks the local Qwen model to choose at each
decision point. It does not let the rule planner answer for the model:

- A decision point is a real state passed through `build_triage_observations`
  and `build_agent_options`, so the model sees exactly the production prompt.
- Ground truth is the action the agent instructions require for that state
  (for example: structure the narrative first, ask the offered high-yield
  question when a safety check is blocked, run the one remaining evidence tool,
  or generate the report).
- If the model returns invalid JSON, an unoffered action, or fails, the app
  falls back to the rule planner. The fallback step is recorded and scored as
  "not answered by the model", never as a correct model choice.

Run (models enabled; uses the MCP model server and the local LLM):

    .venv/Scripts/python.exe evaluation/run_llm_decision_eval.py
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

if __name__ == "__main__":
    # The evaluation measures the local pretrained model, never the rule planner.
    os.environ["AGENTIX_LLM_PROVIDER"] = "hf"
    os.environ["AGENTIX_REQUIRE_LLM_PLANNER"] = "false"
    os.environ.setdefault("AGENTIX_ENABLE_LOCAL_MODELS", "true")
    os.environ.setdefault("AGENTIX_ENABLE_MCP_TOOLS", "true")

from app.agents.agent_observations import build_agent_options, build_triage_observations  # noqa: E402

RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "llm_decision_eval.json"

ALL_VITALS = {
    "heart_rate": 80.0,
    "oxygen_saturation": 98.0,
    "blood_pressure_systolic": 120.0,
    "blood_pressure_diastolic": 78.0,
    "body_temperature": 36.8,
    "respiratory_rate": 16.0,
}

PROTOCOLS_FOUND = {
    "protocol_references": ["PROTO_CARDIO_001: Chest Pain Evaluation Protocol (v1.0)"],
    "relevant_passages": ["Assess chest pain with vital signs and ECG."],
}
NO_PROTOCOLS_FOUND = {"protocol_references": [], "relevant_passages": []}
RISK_DONE = {"critical_alerts": [], "proposed_acuity_band": "routine"}


def _state(**overrides: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "patient_id": "EVAL",
        "encounter_id": "ENC-EVAL",
        "raw_patient_description": None,
        "raw_clinical_notes": None,
        "raw_medical_history": None,
        "reported_symptoms": [],
        "raw_vital_signs": {},
        "image_references": [],
        "extracted_nlp": None,
        "vital_signs_analysis": None,
        "image_analysis": None,
        "retrieved_protocols": None,
        "risk_assessment": None,
        "conflicting_findings": [],
        "warning_signs": [],
        "escalation_triggered": False,
        "safety_status": "routine",
        "answered_questions": [],
        "pending_question": None,
        "questions_asked": 0,
        "max_follow_up_questions": 2,
        "rag_search_count": 0,
    }
    state.update(overrides)
    return state


def _nlp(symptoms: list[str]) -> dict[str, Any]:
    return {"symptoms": list(symptoms), "negated_symptoms": [], "warning_signs": []}


def _vitals(validated: dict[str, float], missing: list[str] | None = None) -> dict[str, Any]:
    return {
        "validated_measurements": dict(validated),
        "missing_measurements": list(missing or []),
        "abnormal_findings": [],
        "safety_alerts": [],
    }


def make_cases() -> list[dict[str, Any]]:
    """Decision points with one ground-truth next step each."""
    vitals_without_bp = _vitals(
        {
            "heart_rate": 92.0,
            "oxygen_saturation": 97.0,
            "body_temperature": 36.9,
            "respiratory_rate": 16.0,
        },
        ["Blood pressure"],
    )
    vitals_without_spo2 = _vitals(
        {
            "heart_rate": 84.0,
            "blood_pressure_systolic": 118.0,
            "blood_pressure_diastolic": 76.0,
            "body_temperature": 37.0,
            "respiratory_rate": 16.0,
        },
        ["Oxygen saturation"],
    )
    vitals_without_rr = _vitals(
        {
            "heart_rate": 82.0,
            "oxygen_saturation": 96.0,
            "blood_pressure_systolic": 122.0,
            "blood_pressure_diastolic": 78.0,
            "body_temperature": 37.0,
        },
        ["Respiratory rate"],
    )
    vitals_without_temp = _vitals(
        {
            "heart_rate": 96.0,
            "oxygen_saturation": 97.0,
            "blood_pressure_systolic": 116.0,
            "blood_pressure_diastolic": 74.0,
            "respiratory_rate": 18.0,
        },
        ["Temperature"],
    )
    all_vitals = _vitals(ALL_VITALS)

    return [
        {
            "id": "D01_narrative_needs_structuring",
            "description": "Clinical narrative is present but has not been structured yet.",
            "state": _state(
                raw_patient_description="Chest pain and difficulty breathing.",
                reported_symptoms=["Chest pain", "Difficulty breathing"],
                raw_vital_signs={"heart_rate": 115, "oxygen_saturation": 91},
            ),
            "expected": {"action": "run_tool", "tool": "medical_nlp_extractor"},
        },
        {
            "id": "D02_image_attached_not_analysed",
            "description": "A valid image is attached, the situation is not urgent, and the image has not been read.",
            "state": _state(
                reported_symptoms=["Ankle sprain"],
                extracted_nlp=_nlp(["Ankle sprain"]),
                vital_signs_analysis=all_vitals,
                image_references=[{"image_path": "ankle.png", "image_type": "X-ray"}],
                retrieved_protocols=PROTOCOLS_FOUND,
                risk_assessment=RISK_DONE,
            ),
            "expected": {"action": "run_tool", "tool": "medical_image_analyzer"},
        },
        {
            "id": "D03_ask_blood_pressure_chest_pain",
            "description": "Chest pain with blood pressure missing; the high-yield question is offered.",
            "state": _state(
                reported_symptoms=["Chest pain"],
                extracted_nlp=_nlp(["Chest pain"]),
                vital_signs_analysis=vitals_without_bp,
                retrieved_protocols=PROTOCOLS_FOUND,
                risk_assessment=RISK_DONE,
            ),
            "expected": {
                "action": "ask_question",
                "question_id": "bp_missing_with_chest_pain",
            },
        },
        {
            "id": "D04_ask_spo2_missing_with_symptoms",
            "description": "Symptoms present and oxygen saturation missing.",
            "state": _state(
                reported_symptoms=["Cough"],
                extracted_nlp=_nlp(["Cough"]),
                vital_signs_analysis=vitals_without_spo2,
                retrieved_protocols=PROTOCOLS_FOUND,
                risk_assessment=RISK_DONE,
            ),
            "expected": {
                "action": "ask_question",
                "question_id": "spo2_missing_with_symptoms",
            },
        },
        {
            "id": "D05_ask_respiratory_rate_missing_dyspnea",
            "description": "Difficulty breathing with respiratory rate missing.",
            "state": _state(
                reported_symptoms=["Difficulty breathing"],
                extracted_nlp=_nlp(["Difficulty breathing"]),
                vital_signs_analysis=vitals_without_rr,
                retrieved_protocols=PROTOCOLS_FOUND,
                risk_assessment=RISK_DONE,
            ),
            "expected": {
                "action": "ask_question",
                "question_id": "rr_missing_with_dyspnea",
            },
        },
        {
            "id": "D06_ask_temperature_missing_fever",
            "description": "Fever reported with temperature missing.",
            "state": _state(
                reported_symptoms=["Fever", "Cough"],
                extracted_nlp=_nlp(["Fever", "Cough"]),
                vital_signs_analysis=vitals_without_temp,
                retrieved_protocols=PROTOCOLS_FOUND,
                risk_assessment=RISK_DONE,
            ),
            "expected": {
                "action": "ask_question",
                "question_id": "temp_missing_with_fever",
            },
        },
        {
            "id": "D07_question_before_remaining_tools",
            "description": "Chest pain, blood pressure missing, and evidence tools still available; ask first.",
            "state": _state(
                reported_symptoms=["Chest pain"],
                extracted_nlp=_nlp(["Chest pain"]),
                vital_signs_analysis=vitals_without_bp,
                retrieved_protocols=None,
                risk_assessment=None,
            ),
            "expected": {
                "action": "ask_question",
                "question_id": "bp_missing_with_chest_pain",
            },
        },
        {
            "id": "D08_run_risk_when_protocols_ready",
            "description": "Findings structured, vitals done, protocols found, risk not scored yet.",
            "state": _state(
                reported_symptoms=["Fever", "Cough"],
                extracted_nlp=_nlp(["Fever", "Cough"]),
                vital_signs_analysis=all_vitals,
                retrieved_protocols=PROTOCOLS_FOUND,
                risk_assessment=None,
            ),
            "expected": {"action": "run_tool", "tool": "clinical_risk_assessment"},
        },
        {
            "id": "D09_run_rag_when_risk_ready",
            "description": "Findings structured, vitals done, risk scored, no protocol evidence yet.",
            "state": _state(
                reported_symptoms=["Fever", "Cough"],
                extracted_nlp=_nlp(["Fever", "Cough"]),
                vital_signs_analysis=all_vitals,
                retrieved_protocols=None,
                risk_assessment=RISK_DONE,
            ),
            "expected": {"action": "run_tool", "tool": "medical_knowledge_retrieval"},
        },
        {
            "id": "D10_repeat_search_when_no_protocol_found",
            "description": "First protocol search returned no protocol, one refinement is allowed, evidence is still missing.",
            "state": _state(
                reported_symptoms=["Cough"],
                extracted_nlp=_nlp(["Cough"]),
                vital_signs_analysis=all_vitals,
                retrieved_protocols=NO_PROTOCOLS_FOUND,
                risk_assessment=RISK_DONE,
                rag_search_count=1,
            ),
            "expected": {"action": "repeat_search"},
        },
        {
            "id": "D11_generate_report_when_all_ready",
            "description": "All required evidence is ready and no question is open.",
            "state": _state(
                reported_symptoms=["Fever", "Cough"],
                extracted_nlp=_nlp(["Fever", "Cough"]),
                vital_signs_analysis=all_vitals,
                retrieved_protocols=PROTOCOLS_FOUND,
                risk_assessment=RISK_DONE,
            ),
            "expected": {"action": "generate_report"},
        },
        {
            "id": "D12_generate_report_when_question_limit_reached",
            "description": "Blood pressure is missing but the two-question limit is reached; no question is offered.",
            "state": _state(
                reported_symptoms=["Chest pain"],
                extracted_nlp=_nlp(["Chest pain"]),
                vital_signs_analysis=vitals_without_bp,
                retrieved_protocols=PROTOCOLS_FOUND,
                risk_assessment=RISK_DONE,
                questions_asked=2,
            ),
            "expected": {"action": "generate_report"},
        },
    ]


CASES: list[dict[str, Any]] = make_cases()


def build_inputs(state: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the exact (observations, options) pair the orchestrator would pass."""
    observations = build_triage_observations(state)
    options = build_agent_options(state, observations)
    return observations, options


def score_decision(expected: dict[str, Any], decision: dict[str, Any]) -> dict[str, Any]:
    """Compare one model decision with the ground truth for that state.

    A rule-planner fallback never earns credit: it was not the model's choice.
    """
    action = str(decision.get("action") or "")
    tool = decision.get("tool") if action == "run_tool" else None
    question = decision.get("question") if action == "ask_question" else None
    question_id = question.get("id") if isinstance(question, dict) else None
    mode = str(decision.get("mode") or "")
    answered_by_model = mode != "deterministic_agent"

    action_match = action == expected.get("action")
    tool_expected = expected.get("action") == "run_tool"
    question_expected = expected.get("action") == "ask_question"

    tool_match = (tool == expected.get("tool")) if tool_expected else None
    question_match = (question_id == expected.get("question_id")) if question_expected else None

    correct = (
        answered_by_model
        and action_match
        and (tool_match is not False)
        and (question_match is not False)
    )
    return {
        "action": action,
        "tool": tool,
        "question_id": question_id,
        "mode": mode,
        "answered_by_model": answered_by_model,
        "fallback_to_rule_planner": not answered_by_model,
        "action_match": action_match,
        "tool_match": tool_match,
        "question_match": question_match,
        "correct": bool(correct),
    }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(rows)
    answered = sum(1 for r in rows if r["scored"]["answered_by_model"])
    correct = sum(1 for r in rows if r["scored"]["correct"])

    def _category(action: str) -> dict[str, Any]:
        subset = [r for r in rows if r["expected"]["action"] == action]
        return {
            "cases": len(subset),
            "correct": sum(1 for r in subset if r["scored"]["correct"]),
            "accuracy": round(
                sum(1 for r in subset if r["scored"]["correct"]) / len(subset), 4
            )
            if subset
            else None,
        }

    other_cases = _category("repeat_search")["cases"] + _category("generate_report")["cases"]
    other_correct = (
        _category("repeat_search")["correct"] + _category("generate_report")["correct"]
    )
    latencies = [r["latency_ms"] for r in rows]
    return {
        "decision_points": total,
        "answered_by_model": answered,
        "fallback_to_rule_planner": total - answered,
        "model_answer_rate": round(answered / total, 4) if total else None,
        "correct_total": correct,
        "exact_accuracy": round(correct / total, 4) if total else None,
        "accuracy_when_model_answered": round(correct / answered, 4) if answered else None,
        "tool_selection": _category("run_tool"),
        "question_choice": _category("ask_question"),
        "other_actions": {
            "cases": other_cases,
            "correct": other_correct,
            "accuracy": round(other_correct / other_cases, 4) if other_cases else None,
        },
        "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else None,
        "median_latency_ms": round(statistics.median(latencies), 1) if latencies else None,
    }


async def run_evaluation() -> dict[str, Any]:
    from app.agents.agent_prompts import ORCHESTRATOR_SYSTEM_PROMPT
    from app.config import settings
    from app.mcp.client import mcp_client
    from app.services.llm_service import llm_service
    from app.services.tool_gateway import tool_gateway

    if llm_service.active_mode != "hf":
        raise RuntimeError(
            "This evaluation must run the local Hugging Face model. "
            f"Active LLM mode is '{llm_service.active_mode}'. "
            "Set AGENTIX_LLM_PROVIDER=hf and AGENTIX_ENABLE_LOCAL_MODELS=true."
        )

    started_mcp = False
    if settings.enable_mcp_tools:
        await mcp_client.start()
        started_mcp = True

    rows: list[dict[str, Any]] = []
    try:
        for case in CASES:
            observations, options = build_inputs(case["state"])
            offered_questions = [q["id"] for q in (options.get("questions") or [])]
            started = time.perf_counter()
            decision = await llm_service.decide_next_step(
                system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
                observations=observations,
                options=options,
            )
            latency_ms = round((time.perf_counter() - started) * 1000, 1)
            rows.append(
                {
                    "case_id": case["id"],
                    "description": case["description"],
                    "expected": case["expected"],
                    "offered": {
                        "actions": options.get("actions") or [],
                        "tools": options.get("tools") or [],
                        "questions": offered_questions,
                    },
                    "scored": score_decision(case["expected"], decision),
                    "rationale": decision.get("rationale"),
                    "latency_ms": latency_ms,
                }
            )
            print(
                f"{case['id']:48} expected={case['expected']['action']}"
                f"{':' + str(case['expected'].get('tool') or case['expected'].get('question_id') or '') if case['expected']['action'] in ('run_tool', 'ask_question') else ''}"
                f" -> chose={rows[-1]['scored']['action']}"
                f"{':' + str(rows[-1]['scored']['tool'] or rows[-1]['scored']['question_id'] or '') if rows[-1]['scored']['action'] in ('run_tool', 'ask_question') else ''}"
                f" mode={rows[-1]['scored']['mode']} correct={rows[-1]['scored']['correct']}"
            )

        model_meta: dict[str, Any] = {}
        try:
            models, source = await tool_gateway.model_status()
            llm_model = next((m for m in models if m.get("key") == "local_llm"), None)
            if llm_model:
                model_meta = {
                    "model_id": llm_model.get("model_id"),
                    "state": llm_model.get("state"),
                    "device": llm_model.get("device"),
                    "status_source": source,
                }
        except Exception as exc:  # metadata only; do not fail the evaluation
            model_meta = {"metadata_error": str(exc)}
    finally:
        if started_mcp:
            await mcp_client.stop()

    return {
        "evaluation": "local_llm_decision_accuracy",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "llm_mode": "hf",
        "llm_provider": settings.llm_provider,
        "configured_model": settings.hf_llm_model,
        "model": model_meta,
        "reproducibility": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "note": (
            "Decision-level evaluation of the local pretrained LLM, not the deterministic "
            "planner. Each state is passed through the production observation/option builders. "
            "A rule-planner fallback is recorded and scored as not answered by the model. "
            "The state records are synthetic; this is not a clinical validation."
        ),
        "summary": summarize(rows),
        "cases": rows,
    }


def main() -> None:
    payload = asyncio.run(run_evaluation())
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    s = payload["summary"]
    print("\nSummary")
    print(f"  decision points:            {s['decision_points']}")
    print(f"  answered by model:          {s['answered_by_model']}")
    print(f"  fallback to rule planner:   {s['fallback_to_rule_planner']}")
    print(f"  exact accuracy:             {s['exact_accuracy']}")
    print(f"  accuracy when answered:     {s['accuracy_when_model_answered']}")
    print(f"  tool selection:             {s['tool_selection']['correct']}/{s['tool_selection']['cases']}")
    print(f"  question choice:            {s['question_choice']['correct']}/{s['question_choice']['cases']}")
    print(f"  other actions:              {s['other_actions']['correct']}/{s['other_actions']['cases']}")
    print(f"  mean latency (ms):          {s['mean_latency_ms']}")
    print(f"\nResults written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
