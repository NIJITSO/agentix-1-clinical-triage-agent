"""Compare the agent with the fixed baseline pipeline on the same cases.

Run: ./.venv/Scripts/python.exe evaluation/run_agent_evaluation.py

Both modes use the same deterministic safety layer (vital-sign analysis,
red-flag rules, escalation, clinician approval). The only differences are:
- the baseline runs a fixed tool order and never asks a question;
- the agent reads the findings, chooses tools, and may ask one follow-up
  question, then reassesses.

Metrics: missed urgent cases, useful questions asked, tool calls, response time.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

# The evaluation must be reproducible: no external LLM calls
os.environ["AGENTIX_LLM_PROVIDER"] = "deterministic"
os.environ["AGENTIX_REQUIRE_LLM_PLANNER"] = "false"
os.environ.setdefault("AGENTIX_AGENT_MODE", "agent")

from app.agents.triage_agent import EmergencyTriageAgent  # noqa: E402
from app.database.connection import init_db  # noqa: E402
from app.models.patient import PatientIntakeRequest  # noqa: E402
from app.models.triage import FollowUpAnswer  # noqa: E402
from app.services.medical_protocol_service import protocol_service  # noqa: E402

RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "agent_vs_pipeline_results.json"

REQUIRED_VITALS = (
    "heart_rate",
    "blood_pressure_systolic",
    "oxygen_saturation",
    "body_temperature",
    "respiratory_rate",
)

CASES: list[dict[str, Any]] = [
    {
        "id": "C1_chest_pain_hypoxemia_missing_bp",
        "description": "Chest pain with hypoxaemia, blood pressure not recorded.",
        "ground_truth_urgent": True,
        "intake": {
            "patient_id": "C1",
            "age": 58,
            "sex": "M",
            "patient_description": "Chest pain and difficulty breathing.",
            "reported_symptoms": ["Chest pain", "Difficulty breathing"],
            "vital_signs": {"age": 58, "heart_rate": 115, "oxygen_saturation": 91},
        },
        "answers": {"bp_missing_with_chest_pain": {"blood_pressure_systolic": 96, "blood_pressure_diastolic": 64}},
    },
    {
        "id": "C2_chest_pain_steady_vitals_missing_bp",
        "description": "Chest pain in a 58-year-old, normal SpO2, blood pressure not recorded.",
        "ground_truth_urgent": True,
        "intake": {
            "patient_id": "C2",
            "age": 58,
            "sex": "F",
            "patient_description": "Chest tightness since this morning.",
            "reported_symptoms": ["Chest pain"],
            "vital_signs": {"age": 58, "heart_rate": 92, "oxygen_saturation": 97},
        },
        "answers": {"bp_missing_with_chest_pain": {"blood_pressure_systolic": 150, "blood_pressure_diastolic": 95}},
    },
    {
        "id": "C3_hidden_hypotension_after_answer",
        "description": "Chest pain, age 45, SpO2 98, blood pressure missing. The answer shows hypotension.",
        "ground_truth_urgent": True,
        "urgency_requires_answer": True,
        "intake": {
            "patient_id": "C3",
            "age": 45,
            "sex": "M",
            "patient_description": "Chest pain, feels faint.",
            "reported_symptoms": ["Chest pain"],
            "vital_signs": {"age": 45, "heart_rate": 88, "oxygen_saturation": 98},
        },
        "answers": {"bp_missing_with_chest_pain": {"blood_pressure_systolic": 82, "blood_pressure_diastolic": 50}},
    },
    {
        "id": "C4_hidden_tachypnea_after_answer",
        "description": "Dyspnoea, SpO2 96, heart rate 82, respiratory rate missing. The answer shows severe tachypnoea.",
        "ground_truth_urgent": True,
        "urgency_requires_answer": True,
        "intake": {
            "patient_id": "C4",
            "age": 44,
            "sex": "F",
            "patient_description": "Shortness of breath since last night.",
            "reported_symptoms": ["Difficulty breathing"],
            "vital_signs": {"age": 44, "heart_rate": 82, "oxygen_saturation": 96},
        },
        "answers": {"rr_missing_with_dyspnea": {"respiratory_rate": 30}},
    },
    {
        "id": "C5_fever_missing_temperature",
        "description": "Fever reported, temperature not recorded.",
        "ground_truth_urgent": False,
        "intake": {
            "patient_id": "C5",
            "age": 27,
            "sex": "F",
            "patient_description": "Fever and cough since yesterday.",
            "reported_symptoms": ["Fever", "Cough"],
            "vital_signs": {"age": 27, "heart_rate": 96, "oxygen_saturation": 97},
        },
        "answers": {"temp_missing_with_fever": {"body_temperature": 39.2}},
    },
    {
        "id": "C6_neurological_red_flag",
        "description": "Slurred speech with all vitals recorded.",
        "ground_truth_urgent": True,
        "intake": {
            "patient_id": "C6",
            "age": 70,
            "sex": "M",
            "patient_description": "Sudden slurred speech and facial droop.",
            "reported_symptoms": ["Slurred speech", "Facial droop"],
            "vital_signs": {
                "age": 70,
                "heart_rate": 88,
                "oxygen_saturation": 96,
                "blood_pressure_systolic": 168,
                "blood_pressure_diastolic": 92,
                "body_temperature": 36.8,
                "respiratory_rate": 18,
            },
        },
        "answers": {},
    },
    {
        "id": "C7_low_acuity_ankle",
        "description": "Ankle sprain with all vitals recorded.",
        "ground_truth_urgent": False,
        "intake": {
            "patient_id": "C7",
            "age": 24,
            "sex": "M",
            "patient_description": "Ankle sprain after football.",
            "reported_symptoms": ["Weakness"],
            "vital_signs": {
                "age": 24,
                "heart_rate": 76,
                "oxygen_saturation": 99,
                "blood_pressure_systolic": 122,
                "blood_pressure_diastolic": 78,
                "body_temperature": 36.7,
                "respiratory_rate": 15,
            },
        },
        "answers": {},
    },
]


async def run_case(case: dict[str, Any], mode: str) -> dict[str, Any]:
    agent = EmergencyTriageAgent(mode=mode)  # type: ignore[arg-type]
    intake = PatientIntakeRequest(**case["intake"])

    started = time.perf_counter()
    result = await agent.start_triage(intake)

    questions: list[dict[str, Any]] = []
    rounds = 0
    while result.get("pending_question") and rounds < 4:
        question = result["pending_question"]
        answer = (case.get("answers") or {}).get(question["id"])
        questions.append(
            {
                "id": question["id"],
                "question": question["question"],
                "answered": answer is not None,
                "fields": question["fields"],
            }
        )
        result = await agent.answer_follow_up(
            result["encounter_id"],
            FollowUpAnswer(
                vital_signs=answer or {},
                skip=answer is None,
                answered_by="EVAL-NURSE",
            ),
        )
        rounds += 1

    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    report = result.get("triage_report") or {}
    missing_info = [str(item) for item in (report.get("missing_information") or [])]
    missing_lower = " | ".join(missing_info).lower()

    # A question is useful when it was answered and the answered measurement is no longer missing
    field_keywords = {
        "blood_pressure_systolic": "blood pressure",
        "blood_pressure_diastolic": "blood pressure",
        "oxygen_saturation": "oxygen saturation",
        "respiratory_rate": "respiratory rate",
        "body_temperature": "temperature",
        "heart_rate": "heart rate",
    }
    useful_questions = 0
    for q in questions:
        if not q["answered"]:
            continue
        keywords = {field_keywords[f] for f in q["fields"] if f in field_keywords}
        if keywords and not any(keyword in missing_lower for keyword in keywords):
            useful_questions += 1

    missing_count = sum(
        1
        for keyword in (
            "heart rate",
            "blood pressure",
            "oxygen saturation",
            "temperature",
            "respiratory rate",
        )
        if keyword in missing_lower
    )
    completeness = round(1 - (missing_count / len(REQUIRED_VITALS)), 4)

    return {
        "case_id": case["id"],
        "mode": mode,
        "ground_truth_urgent": case["ground_truth_urgent"],
        "urgency_requires_answer": bool(case.get("urgency_requires_answer")),
        "final_safety_status": result.get("safety_status"),
        "escalation_triggered": bool(result.get("escalation_triggered")),
        "missed_urgent": bool(case["ground_truth_urgent"] and result.get("safety_status") != "urgent_human_assessment_required"),
        "questions_asked": len(questions),
        "questions": questions,
        "useful_questions": useful_questions,
        "tool_calls": len(result.get("tool_trace") or []),
        "response_ms": elapsed_ms,
        "report_missing_information": missing_info,
        "vital_completeness": completeness,
        "verification_supported": (result.get("verification") or {}).get("supported"),
        "claims_checked": (result.get("verification") or {}).get("claims_checked"),
        "pending_question_after_run": bool(result.get("pending_question")),
    }


def summarize(runs: list[dict[str, Any]]) -> dict[str, Any]:
    cases = len({r["case_id"] for r in runs})
    missed = sum(1 for r in runs if r["missed_urgent"])
    asked = sum(r["questions_asked"] for r in runs)
    useful = sum(r["useful_questions"] for r in runs)
    tools = sum(r["tool_calls"] for r in runs)
    total_ms = sum(r["response_ms"] for r in runs)
    verified = sum(1 for r in runs if r["verification_supported"])
    return {
        "cases": cases,
        "missed_urgent_cases": missed,
        "urgent_detection_rate": round(1 - missed / cases, 4) if cases else None,
        "questions_asked": asked,
        "useful_questions": useful,
        "useful_question_rate": round(useful / asked, 4) if asked else 0.0,
        "tool_calls_total": tools,
        "tool_calls_per_case": round(tools / cases, 2) if cases else None,
        "mean_response_ms": round(total_ms / cases, 1) if cases else None,
        "mean_vital_completeness": round(sum(r["vital_completeness"] for r in runs) / cases, 4) if cases else None,
        "reports_verified": f"{verified}/{cases}",
    }


async def main() -> None:
    await init_db()
    protocol_service.load_protocols()

    runs: list[dict[str, Any]] = []
    for case in CASES:
        for mode in ("baseline", "agent"):
            runs.append(await run_case(case, mode))

    baseline = [r for r in runs if r["mode"] == "baseline"]
    agent = [r for r in runs if r["mode"] == "agent"]

    payload = {
        "evaluation": "agent_vs_fixed_pipeline",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "llm_mode": "deterministic",
        "reproducibility": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
        },
        "note": (
            "Both modes run the same deterministic safety layer. The agent differs only in "
            "observations, tool choice and follow-up questions. The records are simulated; "
            "this is not a clinical validation."
        ),
        "summary": {"baseline_pipeline": summarize(baseline), "agent": summarize(agent)},
        "cases": runs,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    b = payload["summary"]["baseline_pipeline"]
    a = payload["summary"]["agent"]
    print(f"{'metric':32} {'baseline':>12} {'agent':>12}")
    for key in (
        "missed_urgent_cases",
        "urgent_detection_rate",
        "questions_asked",
        "useful_questions",
        "tool_calls_per_case",
        "mean_response_ms",
        "mean_vital_completeness",
        "reports_verified",
    ):
        print(f"{key:32} {str(b[key]):>12} {str(a[key]):>12}")
    print(f"\nResults written to {RESULTS_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
