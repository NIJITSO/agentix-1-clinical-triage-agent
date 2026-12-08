"""TOOL_02: Deterministic Vital Signs Analyzer."""

from typing import Any, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import VitalSignsAnalysisOutput
from app.safety.data_validation import validate_vital_plausibility


class VitalSignsAnalyzerInput(BaseModel):
    age: Optional[int] = Field(default=None, ge=0, le=130)
    heart_rate: Optional[float] = None
    blood_pressure_systolic: Optional[float] = None
    blood_pressure_diastolic: Optional[float] = None
    oxygen_saturation: Optional[float] = None
    body_temperature: Optional[float] = None
    respiratory_rate: Optional[float] = None
    other_measurements: dict[str, Any] = Field(default_factory=dict)


HUMAN_LABELS = {
    "heart_rate": "Heart rate",
    "blood_pressure_systolic": "Blood pressure (systolic)",
    "blood_pressure_diastolic": "Blood pressure (diastolic)",
    "oxygen_saturation": "Oxygen saturation",
    "body_temperature": "Temperature",
    "respiratory_rate": "Respiratory rate",
}


def _age_adjusted_hr_bounds(age: Optional[int]) -> tuple[float, float]:
    if age is None or age >= 12:
        return (60.0, 100.0)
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


def run_vital_signs_analyzer(input_data: VitalSignsAnalyzerInput) -> VitalSignsAnalysisOutput:
    """Validate vital signs and detect physiological abnormalities without imputing missing values."""
    raw_dict = input_data.model_dump()
    validated, missing_keys, invalid = validate_vital_plausibility(raw_dict)

    # Group systolic/diastolic into readable "Blood pressure" if both missing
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

    hr_low, hr_high = _age_adjusted_hr_bounds(input_data.age)
    rr_low, rr_high = _age_adjusted_rr_bounds(input_data.age)

    if "heart_rate" in validated:
        hr = validated["heart_rate"]
        if hr > hr_high:
            abnormal_findings.append(f"Elevated heart rate ({hr} bpm)")
            if hr >= 130:
                safety_alerts.append(f"Severe tachycardia detected (HR={hr} bpm)")
        elif hr < hr_low:
            abnormal_findings.append(f"Low heart rate ({hr} bpm)")
            if hr <= 40:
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
        if sbp < 90:
            abnormal_findings.append(f"Hypotension (Systolic BP={sbp} mmHg)")
            safety_alerts.append(f"Critical hypotension (Systolic BP={sbp} mmHg < 90)")
        elif sbp >= 180:
            abnormal_findings.append(f"Hypertensive range (Systolic BP={sbp} mmHg)")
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
            if rr >= 28:
                safety_alerts.append(f"Severe tachypnea (RR={rr} breaths/min)")
        elif rr < rr_low:
            abnormal_findings.append(f"Low respiratory rate ({rr} breaths/min)")
            if rr <= 8:
                safety_alerts.append(f"Critical bradypnea (RR={rr} breaths/min)")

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
        safety_alerts=safety_alerts,
        analysis_status=status,
    )


@tool("vital_signs_analyzer", args_schema=VitalSignsAnalyzerInput)
def vital_signs_analyzer_tool(
    age: Optional[int] = None,
    heart_rate: Optional[float] = None,
    blood_pressure_systolic: Optional[float] = None,
    blood_pressure_diastolic: Optional[float] = None,
    oxygen_saturation: Optional[float] = None,
    body_temperature: Optional[float] = None,
    respiratory_rate: Optional[float] = None,
    other_measurements: Optional[dict[str, Any]] = None,
) -> dict:
    """Validate numerical vital signs, detect implausible/missing values, and compare with age-specific thresholds."""
    result = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=age,
            heart_rate=heart_rate,
            blood_pressure_systolic=blood_pressure_systolic,
            blood_pressure_diastolic=blood_pressure_diastolic,
            oxygen_saturation=oxygen_saturation,
            body_temperature=body_temperature,
            respiratory_rate=respiratory_rate,
            other_measurements=other_measurements or {},
        )
    )
    return result.model_dump()
