"""Checks for the local-LLM decision evaluation dataset and scorer.

These tests use no model. They prove that each ground-truth label is a real
option the agent offers for that state, and that the scorer gives credit only
to the model, never to a rule-planner fallback.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = PROJECT_ROOT / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from run_llm_decision_eval import CASES, build_inputs, score_decision  # noqa: E402


def test_every_ground_truth_choice_is_offered_for_its_state():
    for case in CASES:
        _observations, options = build_inputs(case["state"])
        expected = case["expected"]
        action = expected["action"]
        assert action in options["actions"], f"{case['id']}: action {action} not offered"

        if action == "run_tool":
            assert expected["tool"] in options["tools"], f"{case['id']}: tool not offered"
        if action == "ask_question":
            offered = [q["id"] for q in options["questions"]]
            assert expected["question_id"] in offered, f"{case['id']}: question not offered"
        if action == "repeat_search":
            assert options["can_refine_search"] is True, f"{case['id']}: repeat_search not allowed"
        if action == "generate_report":
            assert options["actions"] == ["generate_report"], f"{case['id']}: report not the only option"


def test_cases_cover_tool_question_and_other_actions():
    actions = {case["expected"]["action"] for case in CASES}
    assert {"run_tool", "ask_question", "repeat_search", "generate_report"} <= actions
    assert len(CASES) == len({case["id"] for case in CASES})


def test_scorer_gives_credit_only_for_a_correct_model_answer():
    expected_tool = {"action": "run_tool", "tool": "clinical_risk_assessment"}
    wrong_tool = {"action": "run_tool", "tool": "medical_knowledge_retrieval"}
    right_tool = {"action": "run_tool", "tool": "clinical_risk_assessment"}

    hit = score_decision(expected_tool, {**right_tool, "mode": "hf_local:mcp"})
    assert hit["correct"] is True
    assert hit["answered_by_model"] is True

    miss = score_decision(expected_tool, {**wrong_tool, "mode": "hf_local:mcp"})
    assert miss["correct"] is False
    assert miss["tool_match"] is False

    fallback = score_decision(expected_tool, {**right_tool, "mode": "deterministic_agent"})
    assert fallback["correct"] is False
    assert fallback["fallback_to_rule_planner"] is True
    assert fallback["action_match"] is True


def test_scorer_checks_the_question_id_not_just_the_action():
    expected = {"action": "ask_question", "question_id": "bp_missing_with_chest_pain"}
    other_question = {
        "action": "ask_question",
        "question": {"id": "rr_missing_with_dyspnea"},
        "mode": "hf_local:mcp",
    }
    result = score_decision(expected, other_question)
    assert result["correct"] is False
    assert result["question_match"] is False
