"""TOOL_02: Deterministic Vital Signs Analyzer (Units, Pediatric Ranges, NEWS2, Trends)."""

from typing import Any, Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import VitalSignsAnalysisOutput
from app.safety.data_validation import validate_vital_plausibility
from app.services.clinical_scores_service import compute_clinical_scores


class VitalSignsAnalyzerInput(BaseModel):
    age: Optional[int] = Field(default=None, ge=0, le=130)
    is_pregnant: Optional[bool] = None
    temperature_unit: Literal["C", "F"] = "C"
    pressure_unit: Literal["mmHg", "kPa"] = "mmHg"
    heart_rate: Optional[float] = None
    blood_pressure_systolic: Optional[float] = None
    blood_pressure_diastolic: Optional[float] = None
    oxygen_saturation: Optional[float] = None
    body_temperature: Optional[float] = None
    respiratory_rate: Optional[float] = None
    historical_readings: list[dict[str, Any]] = Field(default_factory=list)
    other_measurements: dict[str, Any] = Field(default_factory=dict)


HUMAN_LABELS = {
    "heart_rate": "Heart rate",
    "blood_pressure_systolic": "Blood pressure (systolic)",
    "blood_pressure_diastolic": "Blood pressure (diastolic)",
    "oxygen_saturation": "Oxygen saturation",
    "body_temperature": "Temperature",
    "respiratory_rate": "Respiratory rate",
}


def _classify_age_group(age: Optional[int]) -> str:
    if age is None or age >= 16:
        return "adult"
    if age >= 12:
        return "pediatric_adolescent"
    if age >= 6:
        return "pediatric_school_age"
    if age >= 1:
        return "pediatric_toddler"
    return "pediatric_infant"


def _age_adjusted_hr_bounds(age: Optional[int], is_pregnant: Optional[bool] = None) -> tuple[float, float]:
    if age is None or age >= 16:
        return (60.0, 110.0 if is_pregnant else 100.0)
    if age >= 12:
        return (60.0, 105.0)
    if age >= 6:
        return (70.0, 120.0)
    if age >= 1:
        return (80.0, 140.0)
    return (100.0, 160.0)


def _age_adjusted_rr_bounds(age: Optional[int]) -> tuple[float, float]:
    if age is None or age >= 12:
        return (12.0, 20.0)
    if age >= 6:
        return (18.0, 25.0)
    if age >= 1:
        return (20.0, 30.0)
    return (30.0, 55.0)


def _age_adjusted_sbp_bounds(age: Optional[int]) -> tuple[float, float]:
    """Pediatric PALS / adult systolic BP thresholds (lower_hypotension, upper_hypertension)."""
    if age is None or age >= 12:
        return (90.0, 140.0)
    if age >= 1:
        # PALS pediatric hypotension threshold: < (70 + 2 * age_in_years) mmHg
        return (float(70 + 2 * age), 120.0)
    return (70.0, 100.0)


def _convert_units(input_data: VitalSignsAnalyzerInput) -> tuple[dict[str, Any], list[str]]:
    raw = input_data.model_dump()
    conversions: list[str] = []

    temp = raw.get("body_temperature")
    if isinstance(temp, (int, float)):
        if input_data.temperature_unit == "F" or (80.0 <= float(temp) <= 115.0):
            converted_c = round((float(temp) - 32.0) * 5.0 / 9.0, 2)
            raw["body_temperature"] = converted_c
            conversions.append(f"Converted body_temperature {temp} F -> {converted_c} C")

    if input_data.pressure_unit == "kPa":
        for bp_key in ("blood_pressure_systolic", "blood_pressure_diastolic"):
            val = raw.get(bp_key)
            if isinstance(val, (int, float)):
                mmhg = round(float(val) * 7.50062, 1)
                raw[bp_key] = mmhg
                conversions.append(f"Converted {bp_key} {val} kPa -> {mmhg} mmHg")

    return raw, conversions


def _analyze_trends(
    validated: dict[str, float],
    historical_readings: list[dict[str, Any]],
) -> tuple[list[str], list[str]]:
    if not historical_readings or not validated:
        return [], []

    # Compare against the most recent prior valid reading for each vital sign
    trend_findings: list[str] = []
    trend_alerts: list[str] = []

    def _latest_prior(key: str) -> Optional[float]:
        for reading in reversed(historical_readings):
            val = reading.get(key)
            if isinstance(val, (int, float)):
                return float(val)
        return None

    if "oxygen_saturation" in validated:
        prev_spo2 = _latest_prior("oxygen_saturation")
        if prev_spo2 is not None:
            delta = round(validated["oxygen_saturation"] - prev_spo2, 1)
            if delta <= -3.0:
                msg = f"Deteriorating oxygenation trend: SpO2 dropped by {abs(delta)}% ({prev_spo2}% -> {validated['oxygen_saturation']}%)"
                trend_findings.append(msg)
                trend_alerts.append(msg)
            elif delta >= 3.0:
                trend_findings.append(f"Improving oxygenation trend: SpO2 rose by +{delta}%")

    if "heart_rate" in validated:
        prev_hr = _latest_prior("heart_rate")
        if prev_hr is not None:
            delta = round(validated["heart_rate"] - prev_hr, 1)
            if delta >= 20.0:
                msg = f"Rising heart rate trend: +{delta} bpm ({prev_hr} -> {validated['heart_rate']} bpm)"
                trend_findings.append(msg)
                trend_alerts.append(msg)
            elif delta <= -20.0:
                trend_findings.append(f"Decreasing heart rate trend: {delta} bpm")

    if "blood_pressure_systolic" in validated:
        prev_sbp = _latest_prior("blood_pressure_systolic")
        if prev_sbp is not None:
            delta = round(validated["blood_pressure_systolic"] - prev_sbp, 1)
            if delta <= -15.0:
                msg = f"Falling systolic BP trend: dropped by {abs(delta)} mmHg ({prev_sbp} -> {validated['blood_pressure_systolic']} mmHg)"
                trend_findings.append(msg)
                trend_alerts.append(msg)

    if "respiratory_rate" in validated:
        prev_rr = _latest_prior("respiratory_rate")
        if prev_rr is not None:
            delta = round(validated["respiratory_rate"] - prev_rr, 1)
            if delta >= 5.0:
                trend_findings.append(
                    f"Increasing respiratory rate trend: +{delta} /min ({prev_rr} -> {validated['respiratory_rate']} /min)"
                )

    return trend_findings, trend_alerts


def run_vital_signs_analyzer(input_data: VitalSignsAnalyzerInput) -> VitalSignsAnalysisOutput:
    """Validate vital signs, convert units, apply pediatric/adult ranges, compute NEWS2 (adults), and analyze trends."""
    raw_dict, unit_conversions = _convert_units(input_data)
    validated, missing_keys, invalid = validate_vital_plausibility(raw_dict)

    missing_readable: list[str] = []
    if "blood_pressure_systolic" in missing_keys and "blood_pressure_diastolic" in missing_keys:
        missing_readable.append("Blood pressure")
    else:
        if "blood_pressure_systolic" in missing_keys:
            missing_readable.append(HUMAN_LABELS["blood_pressure_systolic"])
        if "blood_pressure_diastolic" in missing_keys:
            missing_readable.append(HUMAN_LABELS["blood_pressure_diastolic"])

    for key in ("heart_rate", "oxygen_saturation", "body_temperature", "respiratory_rate"):
        if key in missing_keys:
            missing_readable.append(HUMAN_LABELS[key])

    abnormal_findings: list[str] = []
    safety_alerts: list[str] = []

    age_group = _classify_age_group(input_data.age)
    hr_low, hr_high = _age_adjusted_hr_bounds(input_data.age, input_data.is_pregnant)
    rr_low, rr_high = _age_adjusted_rr_bounds(input_data.age)
    sbp_low, sbp_high = _age_adjusted_sbp_bounds(input_data.age)

    if "heart_rate" in validated:
        hr = validated["heart_rate"]
        if hr > hr_high:
            abnormal_findings.append(f"Elevated heart rate ({hr} bpm)")
            if hr >= 130 or (input_data.age is not None and input_data.age < 12 and hr >= hr_high + 20):
                safety_alerts.append(f"Severe tachycardia detected (HR={hr} bpm)")
        elif hr < hr_low:
            abnormal_findings.append(f"Low heart rate ({hr} bpm)")
            if hr <= 40 or (input_data.age is not None and input_data.age < 12 and hr <= hr_low - 20):
                safety_alerts.append(f"Severe bradycardia detected (HR={hr} bpm)")

    if "oxygen_saturation" in validated:
        spo2 = validated["oxygen_saturation"]
        if spo2 <= 92:
            abnormal_findings.append(f"Low oxygen saturation (SpO2={spo2}%)")
            safety_alerts.append(f"Critical hypoxemia detected (SpO2={spo2}% <= 92%)")
        elif spo2 < 95:
            abnormal_findings.append(f"Borderline low oxygen saturation (SpO2={spo2}%)")

    if "blood_pressure_systolic" in validated:
        sbp = validated["blood_pressure_systolic"]
        if sbp < sbp_low:
            abnormal_findings.append(f"Hypotension (Systolic BP={sbp} mmHg < {sbp_low} mmHg)")
            safety_alerts.append(f"Critical hypotension (Systolic BP={sbp} mmHg < {sbp_low} mmHg)")
        elif sbp >= 180 or (input_data.age is not None and input_data.age < 12 and sbp > sbp_high):
            abnormal_findings.append(f"Hypertensive range (Systolic BP={sbp} mmHg)")
            if sbp >= 180:
                safety_alerts.append(f"Severely elevated systolic blood pressure ({sbp} mmHg)")

    if "body_temperature" in validated:
        temp = validated["body_temperature"]
        if temp >= 38.0:
            abnormal_findings.append(f"Elevated temperature / fever ({temp} C)")
        elif temp <= 35.5:
            abnormal_findings.append(f"Hypothermia ({temp} C)")
            safety_alerts.append(f"Low body temperature ({temp} C <= 35.5 C)")

    if "respiratory_rate" in validated:
        rr = validated["respiratory_rate"]
        if rr > rr_high:
            abnormal_findings.append(f"Elevated respiratory rate ({rr} breaths/min)")
            if rr >= 28 or (input_data.age is not None and input_data.age < 6 and rr >= rr_high + 10):
                safety_alerts.append(f"Severe tachypnea (RR={rr} breaths/min)")
        elif rr < rr_low:
            abnormal_findings.append(f"Low respiratory rate ({rr} breaths/min)")
            if rr <= 8:
                safety_alerts.append(f"Critical bradypnea (RR={rr} breaths/min)")

    # NEWS2 is validated for adults >= 16 years old only
    news2_applicable = input_data.age is None or input_data.age >= 16
    if news2_applicable:
        scores = compute_clinical_scores(vital_signs=validated, symptoms=[])
        news2_score = scores.news2_score
        news2_band = scores.news2_risk_band
    else:
        news2_score = None
        news2_band = "not_applicable_pediatric (<16y)"

    trend_findings, trend_alerts = _analyze_trends(validated, input_data.historical_readings)
    safety_alerts.extend(trend_alerts)

    status = "completed"
    if not validated and invalid:
        status = "failed"
    elif missing_readable or invalid:
        status = "partial" if not validated else "completed"

    return VitalSignsAnalysisOutput(
        validated_measurements=validated,
        missing_measurements=missing_readable,
        invalid_measurements=invalid,
        abnormal_findings=abnormal_findings,
        safety_alerts=list(dict.fromkeys(safety_alerts)),
        unit_conversions=unit_conversions,
        age_group=age_group,
        news2_applicable=news2_applicable,
        news2_score=news2_score,
        news2_risk_band=news2_band,
        trend_findings=trend_findings,
        trend_alerts=trend_alerts,
        analysis_status=status,
    )


@tool("vital_signs_analyzer", args_schema=VitalSignsAnalyzerInput)
def vital_signs_analyzer_tool(
    age: Optional[int] = None,
    is_pregnant: Optional[bool] = None,
    temperature_unit: Literal["C", "F"] = "C",
    pressure_unit: Literal["mmHg", "kPa"] = "mmHg",
    heart_rate: Optional[float] = None,
    blood_pressure_systolic: Optional[float] = None,
    blood_pressure_diastolic: Optional[float] = None,
    oxygen_saturation: Optional[float] = None,
    body_temperature: Optional[float] = None,
    respiratory_rate: Optional[float] = None,
    historical_readings: Optional[list[dict[str, Any]]] = None,
    other_measurements: Optional[dict[str, Any]] = None,
) -> dict:
    """Validate vital signs, convert units, apply pediatric/adult ranges, compute NEWS2 (adults), and analyze trends."""
    result = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=age,
            is_pregnant=is_pregnant,
            temperature_unit=temperature_unit,
            pressure_unit=pressure_unit,
            heart_rate=heart_rate,
            blood_pressure_systolic=blood_pressure_systolic,
            blood_pressure_diastolic=blood_pressure_diastolic,
            oxygen_saturation=oxygen_saturation,
            body_temperature=body_temperature,
            respiratory_rate=respiratory_rate,
            historical_readings=historical_readings or [],
            other_measurements=other_measurements or {},
        )
    )
    return result.model_dump()
