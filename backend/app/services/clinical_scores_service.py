"""Official Royal College of Physicians NEWS2 (2017) and qSOFA clinical scoring."""

from dataclasses import dataclass
from typing import Any, Literal, Optional


NEWS2_SPEC_VERSION = "RCP-NEWS2-2017"


@dataclass(frozen=True)
class ClinicalScoresResult:
    news2_score: Optional[int]
    news2_risk_band: str
    news2_breakdown: dict[str, int]
    news2_missing_parameters: list[str]
    news2_spo2_scale: int
    news2_escalation_guidance: Optional[str]
    news2_spec_version: str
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


def _score_news2_spo2_scale1(spo2: float) -> int:
    if spo2 <= 91:
        return 3
    if 92 <= spo2 <= 93:
        return 2
    if 94 <= spo2 <= 95:
        return 1
    return 0


def _score_news2_spo2_scale2(spo2: float, on_supplemental_oxygen: bool) -> int:
    if spo2 <= 83:
        return 3
    if 84 <= spo2 <= 85:
        return 2
    if 86 <= spo2 <= 87:
        return 1
    if 88 <= spo2 <= 92:
        return 0
    if not on_supplemental_oxygen:
        return 0
    if 93 <= spo2 <= 94:
        return 1
    if 95 <= spo2 <= 96:
        return 2
    return 3  # >= 97 on supplemental O2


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
    on_supplemental_oxygen: bool = False,
    spo2_scale: Literal[1, 2] = 1,
    hypercapnic_respiratory_failure: bool = False,
    consciousness: Literal["A", "C", "V", "P", "U"] = "A",
) -> ClinicalScoresResult:
    """Compute official RCP NEWS2 (2017) and qSOFA strictly from documented parameters."""
    # Never use Scale 2 without documented hypercapnic respiratory failure
    effective_scale: Literal[1, 2] = 2 if (spo2_scale == 2 and hypercapnic_respiratory_failure) else 1

    breakdown: dict[str, int] = {}
    missing_news2: list[str] = []

    rr = vital_signs.get("respiratory_rate")
    if isinstance(rr, (int, float)):
        breakdown["respiratory_rate"] = _score_news2_rr(float(rr))
    else:
        missing_news2.append("respiratory_rate")

    spo2 = vital_signs.get("oxygen_saturation")
    if isinstance(spo2, (int, float)):
        breakdown["oxygen_saturation"] = (
            _score_news2_spo2_scale2(float(spo2), on_supplemental_oxygen)
            if effective_scale == 2
            else _score_news2_spo2_scale1(float(spo2))
        )
    else:
        missing_news2.append("oxygen_saturation")

    if on_supplemental_oxygen:
        breakdown["supplemental_oxygen"] = 2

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
    altered_from_symptoms = any(
        kw in sym for sym in norm_symptoms for kw in ("altered mental", "confusion", "unresponsive")
    )
    if consciousness != "A" or altered_from_symptoms:
        breakdown["consciousness"] = 3
    elif any(k in breakdown for k in ("respiratory_rate", "oxygen_saturation", "blood_pressure_systolic", "heart_rate", "body_temperature")):
        breakdown["consciousness"] = 0

    news2_score: Optional[int] = sum(breakdown.values()) if breakdown else None
    news2_band = "unavailable"
    guidance: Optional[str] = None

    if news2_score is not None:
        has_single_three = any(
            v == 3 for k, v in breakdown.items() if k != "supplemental_oxygen"
        )
        if news2_score >= 7:
            news2_band = "high"
            guidance = "Urgent/emergency response: immediate assessment by clinical team with critical care competencies."
        elif news2_score >= 5:
            news2_band = "medium"
            guidance = "Key threshold for urgent response: urgent review by clinician with acute illness competencies."
        elif has_single_three:
            news2_band = "low_medium"
            guidance = "Single-parameter extreme score (3): urgent ward-based review to determine cause."
        else:
            news2_band = "low"
            guidance = "Routine clinical monitoring per local protocol."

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

    if consciousness != "A" or altered_from_symptoms:
        qsofa_evaluated += 1
        qsofa_points += 1

    qsofa_score: Optional[int] = qsofa_points if qsofa_evaluated > 0 else None

    return ClinicalScoresResult(
        news2_score=news2_score,
        news2_risk_band=news2_band,
        news2_breakdown=breakdown,
        news2_missing_parameters=missing_news2,
        news2_spo2_scale=effective_scale,
        news2_escalation_guidance=guidance,
        news2_spec_version=NEWS2_SPEC_VERSION,
        qsofa_score=qsofa_score,
        qsofa_missing_parameters=qsofa_missing,
    )
