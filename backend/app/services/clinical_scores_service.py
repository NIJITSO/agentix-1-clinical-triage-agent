"""Validated deterministic clinical scoring systems (NEWS2 and qSOFA)."""

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class ClinicalScoresResult:
    news2_score: Optional[int]
    news2_risk_band: str
    news2_breakdown: dict[str, int]
    news2_missing_parameters: list[str]
    qsofa_score: Optional[int]
    qsofa_missing_parameters: list[str]


def _score_news2_rr(rr: float) -> int:
    if rr <= 8 or rr >= 25:
        return 3
    if 21 <= rr <= 24:
        return 2
    if 9 <= rr <= 11:
        return 1
    return 0


def _score_news2_spo2(spo2: float) -> int:
    if spo2 <= 91:
        return 3
    if 92 <= spo2 <= 93:
        return 2
    if 94 <= spo2 <= 95:
        return 1
    return 0


def _score_news2_sbp(sbp: float) -> int:
    if sbp <= 90 or sbp >= 220:
        return 3
    if 91 <= sbp <= 100:
        return 2
    if 101 <= sbp <= 110:
        return 1
    return 0


def _score_news2_hr(hr: float) -> int:
    if hr <= 40 or hr >= 131:
        return 3
    if 111 <= hr <= 130:
        return 2
    if 41 <= hr <= 50 or 91 <= hr <= 110:
        return 1
    return 0


def _score_news2_temp(temp: float) -> int:
    if temp <= 35.0:
        return 3
    if temp >= 39.1:
        return 2
    if 35.1 <= temp <= 36.0 or 38.1 <= temp <= 39.0:
        return 1
    return 0


def compute_clinical_scores(
    *,
    vital_signs: dict[str, Any],
    symptoms: list[str],
) -> ClinicalScoresResult:
    """Compute partial/complete NEWS2 and qSOFA strictly from documented parameters.

    Never imputes missing parameters.
    """
    breakdown: dict[str, int] = {}
    missing_news2: list[str] = []

    rr = vital_signs.get("respiratory_rate")
    if isinstance(rr, (int, float)):
        breakdown["respiratory_rate"] = _score_news2_rr(float(rr))
    else:
        missing_news2.append("respiratory_rate")

    spo2 = vital_signs.get("oxygen_saturation")
    if isinstance(spo2, (int, float)):
        breakdown["oxygen_saturation"] = _score_news2_spo2(float(spo2))
    else:
        missing_news2.append("oxygen_saturation")

    sbp = vital_signs.get("blood_pressure_systolic")
    if isinstance(sbp, (int, float)):
        breakdown["blood_pressure_systolic"] = _score_news2_sbp(float(sbp))
    else:
        missing_news2.append("blood_pressure_systolic")

    hr = vital_signs.get("heart_rate")
    if isinstance(hr, (int, float)):
        breakdown["heart_rate"] = _score_news2_hr(float(hr))
    else:
        missing_news2.append("heart_rate")

    temp = vital_signs.get("body_temperature")
    if isinstance(temp, (int, float)):
        breakdown["body_temperature"] = _score_news2_temp(float(temp))
    else:
        missing_news2.append("body_temperature")

    norm_symptoms = {s.lower() for s in symptoms}
    altered_consciousness = any(
        kw in sym for sym in norm_symptoms for kw in ("altered mental", "confusion", "unresponsive")
    )
    if altered_consciousness:
        breakdown["consciousness"] = 3

    news2_score: Optional[int] = sum(breakdown.values()) if breakdown else None
    news2_band = "unavailable"
    if news2_score is not None:
        has_single_three = any(v == 3 for v in breakdown.values())
        if news2_score >= 7:
            news2_band = "high"
        elif news2_score >= 5:
            news2_band = "medium"
        elif has_single_three:
            news2_band = "low_medium"
        else:
            news2_band = "low"

    # qSOFA (RR >= 22, SBP <= 100, Altered mental status)
    qsofa_missing: list[str] = []
    qsofa_points = 0
    qsofa_evaluated = 0
    if isinstance(rr, (int, float)):
        qsofa_evaluated += 1
        if float(rr) >= 22:
            qsofa_points += 1
    else:
        qsofa_missing.append("respiratory_rate")

    if isinstance(sbp, (int, float)):
        qsofa_evaluated += 1
        if float(sbp) <= 100:
            qsofa_points += 1
    else:
        qsofa_missing.append("blood_pressure_systolic")

    if altered_consciousness:
        qsofa_evaluated += 1
        qsofa_points += 1

    qsofa_score: Optional[int] = qsofa_points if qsofa_evaluated > 0 else None

    return ClinicalScoresResult(
        news2_score=news2_score,
        news2_risk_band=news2_band,
        news2_breakdown=breakdown,
        news2_missing_parameters=missing_news2,
        qsofa_score=qsofa_score,
        qsofa_missing_parameters=qsofa_missing,
    )
