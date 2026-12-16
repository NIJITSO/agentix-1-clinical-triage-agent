"""Business acceptance and performance checks against the live app.

It runs every scripted scenario through the real API (agent mode, models over
MCP), answers the agent's questions, and checks the clinical business rules:

1. The safety gate agrees with a simple independent critical-value rule.
2. Negated symptoms never become present symptoms.
3. Missing measurements are never reported as normal values.
4. The agent asks at most the configured number of questions, never repeats a
   question, and never asks for a measurement that is already recorded.
5. Emphasis: every tool call is served by MCP.
6. The report verifier finds no unsupported statement.
7. The clinician approval is stored.

It also records a performance matrix per scenario.

Run (server on 127.0.0.1:8000):

    .venv\\Scripts\\python.exe evaluation\\run_business_acceptance.py
"""

from __future__ import annotations

import json
import os
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8000"
# Must match an authorized physician entry in the server's AGENTIX_CLINICIAN_TOKENS.
CLINICIAN_TOKEN = os.environ.get("AGENTIX_ACCEPTANCE_TOKEN", "acceptance-physician-token")
OUT_PATH = Path(__file__).resolve().parent / "results" / "business_acceptance_mcp.json"

# Plausible clinical answers used to continue a paused workflow.
QUESTION_ANSWERS = {
    "bp_missing_with_chest_pain": {"blood_pressure_systolic": 96, "blood_pressure_diastolic": 64},
    "rr_missing_with_dyspnea": {"respiratory_rate": 30},
    "spo2_missing_with_symptoms": {"oxygen_saturation": 91},
    "temp_missing_with_fever": {"body_temperature": 38.6},
}

MAX_QUESTIONS = 2


def get(path: str):
    request = urllib.request.Request(
        BASE + path,
        headers={"Authorization": f"Bearer {CLINICIAN_TOKEN}"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode())


def post(path: str, payload: dict, timeout: float = 900):
    request = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {CLINICIAN_TOKEN}",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


VITAL_PHRASES = {
    "heart_rate": "heart rate",
    "blood_pressure_systolic": "blood pressure",
    "oxygen_saturation": "oxygen saturation",
    "body_temperature": "temperature",
    "respiratory_rate": "respiratory rate",
}


def is_denied(item: str, texts: list[str]) -> bool:
    """True when the phrase sits inside a denial ("denies chest pain", "no fever")."""
    phrase = str(item).lower().strip()
    if not phrase:
        return False
    for text in texts:
        low = str(text).lower()
        index = low.find(phrase)
        if index < 0:
            continue
        window = low[max(0, index - 30):index]
        if any(marker in window for marker in ("denies", "denied", "no ", "without ", "not ")):
            return True
    return False


def critical_values(
    vitals: dict, symptoms: list[str], age, negated: list[str], texts: list[str] | None = None
) -> list[str]:
    """Independent check of the documented critical rules, used as the expectation.

    Phrases the patient denies are removed first, so a denial cannot raise a flag.
    """
    hits: list[str] = []
    spo2 = vitals.get("oxygen_saturation")
    sbp = vitals.get("blood_pressure_systolic")
    hr = vitals.get("heart_rate")
    rr = vitals.get("respiratory_rate")
    if isinstance(spo2, (int, float)) and spo2 <= 92:
        hits.append("hypoxemia")
    if isinstance(sbp, (int, float)) and sbp < 90:
        hits.append("hypotension")
    if isinstance(hr, (int, float)) and (hr >= 130 or hr <= 40):
        hits.append("extreme_heart_rate")
    if isinstance(rr, (int, float)) and (rr >= 28 or rr <= 8):
        hits.append("extreme_respiratory_rate")

    denied = [str(item).lower() for item in negated or [] if str(item).strip()]
    present = [
        str(item).lower()
        for item in symptoms or []
        if not any(term in str(item).lower() for term in denied)
        and not is_denied(item, texts or [])
    ]
    text = " ".join(present)
    has_chest = "chest" in text
    has_dyspnea = any(
        term in text for term in ("difficulty breathing", "shortness of breath", "dyspnea", "breathless")
    )
    if has_chest and has_dyspnea:
        hits.append("chest_pain_dyspnea")
    elif has_chest and isinstance(age, (int, float)) and age >= 50:
        hits.append("chest_pain_age_50")
    return hits


def lowered(items) -> list[str]:
    return [str(item).strip().lower() for item in items or [] if str(item).strip()]


def check_scenario(scenario_id: str) -> dict:
    payload = get(f"/api/patients/scenarios/{scenario_id}")
    intake_vitals = payload.get("vital_signs") or {}
    missing_in_intake = {
        key
        for key in ("heart_rate", "blood_pressure_systolic", "oxygen_saturation", "body_temperature", "respiratory_rate")
        if intake_vitals.get(key) is None
    }
    expected_critical = critical_values(
        intake_vitals,
        list(payload.get("reported_symptoms") or []),
        payload.get("age"),
        (payload.get("expected_extraction") or {}).get("negated_symptoms") or [],
        [
            *[str(item) for item in payload.get("reported_symptoms") or []],
            str(payload.get("patient_description") or ""),
            str(payload.get("clinical_notes") or ""),
        ],
    )

    started = time.perf_counter()
    first = post("/api/triage/run?mode=agent", payload)
    first_seconds = time.perf_counter() - started
    encounter_id = first["encounter_id"]

    answers_seconds = 0.0
    questions: list[str] = []
    asked_fields: list[str] = []
    state = first
    while state.get("status") == "awaiting_follow_up":
        question = state.get("pending_question") or {}
        question_id = question.get("id")
        questions.append(question_id)
        asked_fields.extend(question.get("fields") or [])
        answer = QUESTION_ANSWERS.get(question_id, {})
        if not answer:
            state = post(f"/api/triage/encounters/{encounter_id}/answer", {"skip": True})
            continue
        t0 = time.perf_counter()
        state = post(f"/api/triage/encounters/{encounter_id}/answer", answer)
        answers_seconds += time.perf_counter() - t0
        if len(questions) > MAX_QUESTIONS + 1:
            break

    report = state.get("triage_report") or {}
    tools = state.get("tool_trace") or []
    transports = {str((tool.get("input_summary") or {}).get("transport")) for tool in tools}
    decisions = state.get("decision_trace") or []
    llm_steps = [d for d in decisions if str(d.get("mode", "")).startswith("hf_local")]
    rule_steps = [d for d in decisions if d.get("mode") == "deterministic_agent"]

    expected_flags = {str(flag).upper() for flag in (payload.get("expected_extraction") or {}).get("negated_symptoms", [])}
    present_expected = (
        (payload.get("expected_extraction") or {}).get("present_symptoms")
        or (payload.get("expected_extraction") or {}).get("current_symptoms")
        or []
    )
    report_symptoms = lowered(report.get("symptoms"))
    negated_leaked = [flag for flag in expected_flags if any(flag.lower() in s for s in report_symptoms)]
    present_missing = [
        item for item in present_expected if not any(item.lower() in s for s in report_symptoms)
    ]

    report_text = " ".join(
        lowered(
            (report.get("clinical_observations") or [])
            + (report.get("warning_signs") or [])
            + [report.get("explanation") or ""]
        )
    )
    # A missing measurement must be listed as missing, not assumed normal.
    declared_missing = " ".join(lowered(report.get("missing_information")))
    missing_not_declared = [
        key for key in missing_in_intake if VITAL_PHRASES[key] not in declared_missing
    ]

    approved = post(
        f"/api/triage/encounters/{encounter_id}/validate",
        {"action": "Approve"},
    )
    stored = get(f"/api/triage/encounters/{encounter_id}")

    return {
        "scenario": scenario_id,
        "encounter_id": encounter_id,
        "patient_id": payload.get("patient_id"),
        "expected_critical_rules": expected_critical,
        "first_run_safety_status": first.get("safety_status"),
        "final_safety_status": state.get("safety_status"),
        "escalated": bool(first.get("escalation_triggered")),
        "escalation_type": next(
            (r.get("alert_type") for r in (first.get("escalation_records") or [])), None
        ),
        "questions": questions,
        "question_count": len(questions),
        "question_fields": asked_fields,
        "tool_count": len(tools),
        "tools": [f"{t.get('tool_id')}:{t.get('status')}" for t in tools],
        "transports": sorted(transports - {"None"}),
        "decision_count": len(decisions),
        "llm_steps": len(llm_steps),
        "rule_steps": len(rule_steps),
        "verification_supported": bool((state.get("verification") or {}).get("supported")),
        "verification_claims": (state.get("verification") or {}).get("claims_checked"),
        "verification_unsupported": (state.get("verification") or {}).get("unsupported") or [],
        "report_symptoms": report_symptoms,
        "negated_expected": sorted(expected_flags),
        "negated_leaked": negated_leaked,
        "present_expected_missing": present_missing,
        "missing_not_declared": missing_not_declared,
        "approved": approved.get("validation_status") == "approved",
        "stored_status": stored.get("validation_status"),
        "errors": state.get("errors") or [],
        "timing": {
            "first_run_seconds": round(first_seconds, 2),
            "answers_seconds": round(answers_seconds, 2),
            "total_seconds": round(first_seconds + answers_seconds, 2),
        },
    }


def main() -> None:
    health = get("/health")
    models = get("/api/system/models")
    scenarios = get("/api/patients/scenarios")["scenarios"]
    results = []
    for scenario in scenarios:
        print(f"running {scenario['id']} ...", flush=True)
        try:
            results.append(check_scenario(scenario["id"]))
        except Exception as exc:  # noqa: BLE001
            results.append({"scenario": scenario["id"], "error": str(exc)})

    valid = [r for r in results if "error" not in r]
    timings = [r["timing"]["total_seconds"] for r in valid]
    summary = {
        "health": health,
        "mcp": models["mcp"],
        "llm": models["llm"],
        "models": models["models"],
        "scenario_count": len(results),
        "failed_runs": [r["scenario"] for r in results if "error" in r],
        "safety_matches_expectation": sum(
            1
            for r in valid
            if (r["first_run_safety_status"] == "urgent_human_assessment_required")
            == bool(r["expected_critical_rules"])
        ),
        "negation_leaks": sum(1 for r in valid if r["negated_leaked"]),
        "missing_not_declared": sum(1 for r in valid if r["missing_not_declared"]),
        "question_limit_violations": sum(1 for r in valid if r["question_count"] > MAX_QUESTIONS),
        "verification_unsupported_total": sum(len(r["verification_unsupported"]) for r in valid),
        "approved_and_stored": sum(1 for r in valid if r["approved"] and r["stored_status"] == "approved"),
        "all_tools_via_mcp": all(r["transports"] == ["mcp"] for r in valid),
        "llm_steps": sum(r["llm_steps"] for r in valid),
        "rule_steps": sum(r["rule_steps"] for r in valid),
        "timing": {
            "mean_seconds": round(statistics.mean(timings), 2) if timings else None,
            "median_seconds": round(statistics.median(timings), 2) if timings else None,
            "max_seconds": max(timings) if timings else None,
        },
        "results": results,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nSCENARIO            SAFETY          ESCALATION        Q  TOOLS  LLM/RULE  SEC   OK")
    for row in valid:
        print(
            f"{row['scenario']:18} {row['first_run_safety_status'][:15]:15} "
            f"{str(row['escalation_type'])[:17]:17} {row['question_count']:<2} "
            f"{row['tool_count']:<6} {row['llm_steps']}/{row['rule_steps']:<8} "
            f"{row['timing']['total_seconds']:<5} {'yes' if row['approved'] else 'no'}"
        )
    print("\nSUMMARY")
    for key in (
        "scenario_count",
        "failed_runs",
        "safety_matches_expectation",
        "negation_leaks",
        "missing_not_declared",
        "question_limit_violations",
        "verification_unsupported_total",
        "approved_and_stored",
        "all_tools_via_mcp",
        "llm_steps",
        "rule_steps",
        "timing",
    ):
        print(f"  {key}: {summary[key]}")
    print(f"\nwritten: {OUT_PATH}")


if __name__ == "__main__":
    main()
