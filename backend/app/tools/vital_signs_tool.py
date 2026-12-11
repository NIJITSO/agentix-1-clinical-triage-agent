"""TOOL_02: Deterministic Vital Signs Analyzer (Explicit Units, Pediatric/Pregnancy, RCP NEWS2, Timestamped Trends)."""

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.models.triage import UnitConversionRecord, VitalSignsAnalysisOutput, VitalTrendFinding
from app.safety.data_validation import validate_vital_plausibility
from app.services.clinical_scores_service import NEWS2_SPEC_VERSION, compute_clinical_scores

THRESHOLD_SOURCE_VERSION = "PALS-2020 / RCP-NEWS2-2017"


class VitalSignsAnalyzerInput(BaseModel):
    age: Optional[int] = Field(default=None, ge=0, le=130)
    is_pregnant: Optional[bool] = None
    gestational_age_weeks: Optional[int] = Field(default=None, ge=1, le=45)
    on_supplemental_oxygen: bool = False
    spo2_scale: Literal[1, 2] = 1
    hypercapnic_respiratory_failure: bool = False
    consciousness: Literal["A", "C", "V", "P", "U"] = "A"
    temperature_unit: str = "C"
    pressure_unit: str = "mmHg"
    heart_rate: Optional[float] = None
    blood_pressure_systolic: Optional[float] = None
    blood_pressure_diastolic: Optional[float] = None
    oxygen_saturation: Optional[float] = None
    body_temperature: Optional[float] = None
    respiratory_rate: Optional[float] = None
    measured_at: Optional[datetime] = None
    measurement_source: str = "manual_triage"
    device_id: Optional[str] = None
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
    if age is None:
        return "unspecified"
    if age >= 16:
        return "adult"
    if age >= 12:
        return "pediatric_adolescent"
    if age >= 6:
        return "pediatric_school_age"
    if age >= 1:
        return "pediatric_toddler"
    return "pediatric_infant"


def _age_adjusted_hr_bounds(age: Optional[int]) -> tuple[float, float]:
    if age is None or age >= 16:
        return (60.0, 100.0)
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
    """PALS-2020 / adult systolic BP thresholds (lower_hypotension, upper_hypertension)."""
    if age is None or age >= 12:
        return (90.0, 140.0)
    if age >= 1:
        return (float(70 + 2 * age), 120.0)
    return (70.0, 100.0)


def _convert_explicit_units(
    input_data: VitalSignsAnalyzerInput,
) -> tuple[dict[str, Any], list[UnitConversionRecord], list[str], list[str]]:
    """Convert units strictly from explicit unit metadata; never guess Fahrenheit from numeric range."""
    raw = input_data.model_dump()
    records: list[UnitConversionRecord] = []
    readable: list[str] = []
    unit_errors: list[str] = []

    temp_unit = (input_data.temperature_unit or "").strip().upper()
    temp = raw.get("body_temperature")
    if temp_unit not in ("C", "F"):
        unit_errors.append(
            f"temperature_unit: unsupported or ambiguous unit '{input_data.temperature_unit}' (expected 'C' or 'F')"
        )
        raw["body_temperature"] = None
    elif isinstance(temp, (int, float)):
        if temp_unit == "F":
            converted_c = round((float(temp) - 32.0) * 5.0 / 9.0, 2)
            raw["body_temperature"] = converted_c
            records.append(
                UnitConversionRecord(
                    field="body_temperature",
                    original_value=float(temp),
                    original_unit="F",
                    normalized_value=converted_c,
                    normalized_unit="C",
                    conversion_applied=True,
                )
            )
            readable.append(f"Converted body_temperature {temp} F -> {converted_c} C")
        else:
            records.append(
                UnitConversionRecord(
                    field="body_temperature",
                    original_value=float(temp),
                    original_unit="C",
                    normalized_value=float(temp),
                    normalized_unit="C",
                    conversion_applied=False,
                )
            )

    press_unit = (input_data.pressure_unit or "").strip()
    if press_unit not in ("mmHg", "kPa"):
        unit_errors.append(
            f"pressure_unit: unsupported or ambiguous unit '{input_data.pressure_unit}' (expected 'mmHg' or 'kPa')"
        )
        raw["blood_pressure_systolic"] = None
        raw["blood_pressure_diastolic"] = None
    else:
        for bp_key in ("blood_pressure_systolic", "blood_pressure_diastolic"):
            val = raw.get(bp_key)
            if isinstance(val, (int, float)):
                if press_unit == "kPa":
                    mmhg = round(float(val) * 7.50062, 1)
                    raw[bp_key] = mmhg
                    records.append(
                        UnitConversionRecord(
                            field=bp_key,
                            original_value=float(val),
                            original_unit="kPa",
                            normalized_value=mmhg,
                            normalized_unit="mmHg",
                            conversion_applied=True,
                        )
                    )
                    readable.append(f"Converted {bp_key} {val} kPa -> {mmhg} mmHg")
                else:
                    records.append(
                        UnitConversionRecord(
                            field=bp_key,
                            original_value=float(val),
                            original_unit="mmHg",
                            normalized_value=float(val),
                            normalized_unit="mmHg",
                            conversion_applied=False,
                        )
                    )

    return raw, records, readable, unit_errors


def _parse_iso_ts(raw_ts: Any) -> Optional[datetime]:
    if isinstance(raw_ts, datetime):
        return raw_ts if raw_ts.tzinfo else raw_ts.replace(tzinfo=timezone.utc)
    if isinstance(raw_ts, str) and raw_ts.strip():
        try:
            dt = datetime.fromisoformat(raw_ts.strip().replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _analyze_timestamped_trends(
    validated: dict[str, float],
    input_data: VitalSignsAnalyzerInput,
) -> tuple[list[str], list[VitalTrendFinding], list[str], list[str]]:
    """Sort out-of-order historical readings, deduplicate, check intervals, and compute structured trends."""
    if not input_data.historical_readings or not validated:
        return [], [], [], []

    warnings: list[str] = []
    parsed_readings: list[tuple[Optional[datetime], int, dict[str, Any]]] = []
    for idx, r in enumerate(input_data.historical_readings):
        ts = _parse_iso_ts(r.get("timestamp"))
        if r.get("timestamp") is not None and ts is None:
            warnings.append(f"Historical reading #{idx + 1} has invalid timestamp '{r.get('timestamp')}'.")
        elif r.get("timestamp") is None:
            warnings.append(f"Historical reading #{idx + 1} is missing a timestamp; using submission order.")
        parsed_readings.append((ts, idx, r))

    # Detect out-of-order timestamps before sorting
    valid_ts_list = [ts for ts, _, _ in parsed_readings if ts is not None]
    if len(valid_ts_list) >= 2 and valid_ts_list != sorted(valid_ts_list):
        warnings.append("Out-of-order historical timestamps detected; readings sorted chronologically.")

    parsed_readings.sort(key=lambda item: (item[0] is None, item[0] or datetime.min.replace(tzinfo=timezone.utc), item[1]))

    current_ts = input_data.measured_at
    if current_ts and current_ts.tzinfo is None:
        current_ts = current_ts.replace(tzinfo=timezone.utc)

    trend_findings_text: list[str] = []
    structured_trends: list[VitalTrendFinding] = []
    trend_alerts: list[str] = []

    rules = [
        ("oxygen_saturation", "SpO2_DETERIORATION", -3.0, "le", "CRITICAL", "SpO2 drop >= 3%"),
        ("heart_rate", "HEART_RATE_ELEVATION", 20.0, "ge", "HIGH", "HR rise >= 20 bpm"),
        ("blood_pressure_systolic", "SBP_DROP", -15.0, "le", "CRITICAL", "SBP drop >= 15 mmHg"),
        ("respiratory_rate", "RESPIRATORY_RATE_RISE", 5.0, "ge", "HIGH", "RR rise >= 5 /min"),
        ("body_temperature", "TEMPERATURE_SPIKE", 1.0, "ge", "MODERATE", "Temp rise >= 1.0 C"),
    ]

    for field, trend_type, threshold, direction, severity, rule_name in rules:
        if field not in validated:
            continue
        latest_val = validated[field]

        # Collect deduplicated historical points for this field
        seen_points: set[tuple[Optional[str], float]] = set()
        series: list[tuple[Optional[datetime], float]] = []
        for ts, _, r in parsed_readings:
            v = r.get(field)
            if not isinstance(v, (int, float)):
                continue
            key = (ts.isoformat() if ts else None, float(v))
            if key in seen_points:
                warnings.append(f"Duplicate {field} observation skipped ({key[1]} at {key[0] or 'no-ts'}).")
                continue
            seen_points.add(key)
            series.append((ts, float(v)))

        if not series:
            continue

        baseline_ts, baseline_val = series[0]
        delta = round(latest_val - baseline_val, 2)

        interval_str = "unknown_interval"
        unrealistic_interval = False
        if baseline_ts is not None and current_ts is not None:
            seconds = (current_ts - baseline_ts).total_seconds()
            if seconds <= 0 or seconds > 72 * 3600:
                unrealistic_interval = True
                interval_str = f"unrealistic_interval ({round(seconds / 60.0, 1)} min)"
                warnings.append(f"Unrealistic time interval for {field} trend: {interval_str}")
            else:
                interval_str = f"{round(seconds / 60.0, 1)} min"

        triggered = (delta <= threshold) if direction == "le" else (delta >= threshold)
        if triggered:
            msg = f"{rule_name}: {baseline_val} -> {latest_val} (change {delta:+}) over {interval_str}"
            trend_findings_text.append(msg)
            if severity in ("CRITICAL", "HIGH"):
                trend_alerts.append(msg)
            structured_trends.append(
                VitalTrendFinding(
                    trend_type=trend_type,
                    baseline_value=baseline_val,
                    latest_value=latest_val,
                    change=delta,
                    time_interval=interval_str,
                    severity=severity,  # type: ignore[arg-type]
                    triggered_rule=rule_name,
                    requires_human_review=unrealistic_interval or severity in ("CRITICAL", "HIGH"),
                )
            )

    return trend_findings_text, structured_trends, trend_alerts, list(dict.fromkeys(warnings))


def run_vital_signs_analyzer(input_data: VitalSignsAnalyzerInput) -> VitalSignsAnalysisOutput:
    """Validate vital signs, convert explicit units, apply pediatric/adult/pregnancy rules, compute RCP NEWS2, and analyze trends."""
    raw_dict, conv_records, conv_readable, unit_errors = _convert_explicit_units(input_data)
    validated, missing_keys, invalid = validate_vital_plausibility(raw_dict)
    invalid = unit_errors + invalid
    validation_warnings: list[str] = []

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
    hr_low, hr_high = _age_adjusted_hr_bounds(input_data.age)
    rr_low, rr_high = _age_adjusted_rr_bounds(input_data.age)
    sbp_low, sbp_high = _age_adjusted_sbp_bounds(input_data.age)

    if input_data.is_pregnant:
        validation_warnings.append(
            "Obstetric review required: pregnancy physiology requires dedicated maternal early warning assessment rather than generic adult thresholds."
        )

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

    # Scale 2 guard
    if input_data.spo2_scale == 2 and not input_data.hypercapnic_respiratory_failure:
        validation_warnings.append(
            "NEWS2 Scale 2 requested without confirmed hypercapnic respiratory failure; defaulted to Scale 1."
        )

    # NEWS2 eligibility: strictly >= 16 years old; never silently assume adult when age is None
    if input_data.age is None:
        news2_applicable = False
        news2_score = None
        news2_band = "age_unspecified_eligibility_unconfirmed"
        news2_components: dict[str, int] = {}
        news2_scale = None
        news2_guidance = None
        validation_warnings.append("Patient age is unspecified; adult NEWS2 eligibility cannot be assumed.")
    elif input_data.age < 16:
        news2_applicable = False
        news2_score = None
        news2_band = "not_applicable_pediatric (<16y)"
        news2_components = {}
        news2_scale = None
        news2_guidance = None
    elif input_data.is_pregnant:
        news2_applicable = False
        news2_score = None
        news2_band = "not_applicable_pregnancy_obstetric_review_required"
        news2_components = {}
        news2_scale = None
        news2_guidance = "Use validated obstetric early warning assessment (MEOWS)."
    else:
        news2_applicable = True
        scores = compute_clinical_scores(
            vital_signs=validated,
            symptoms=[],
            on_supplemental_oxygen=input_data.on_supplemental_oxygen,
            spo2_scale=input_data.spo2_scale,
            hypercapnic_respiratory_failure=input_data.hypercapnic_respiratory_failure,
            consciousness=input_data.consciousness,
        )
        news2_score = scores.news2_score
        news2_band = scores.news2_risk_band
        news2_components = scores.news2_breakdown
        news2_scale = scores.news2_spo2_scale
        news2_guidance = scores.news2_escalation_guidance

    trend_text, structured_trends, trend_alerts, trend_warnings = _analyze_timestamped_trends(validated, input_data)
    validation_warnings.extend(trend_warnings)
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
        validation_warnings=list(dict.fromkeys(validation_warnings)),
        abnormal_findings=abnormal_findings,
        safety_alerts=list(dict.fromkeys(safety_alerts)),
        unit_conversions=conv_readable,
        unit_conversion_records=conv_records,
        age_group=age_group,
        threshold_source_version=THRESHOLD_SOURCE_VERSION,
        requires_obstetric_review=bool(input_data.is_pregnant),
        gestational_age_weeks=input_data.gestational_age_weeks,
        news2_applicable=news2_applicable,
        news2_spec_version=NEWS2_SPEC_VERSION,
        news2_spo2_scale=news2_scale,
        news2_component_scores=news2_components,
        news2_score=news2_score,
        news2_risk_band=news2_band,
        news2_escalation_guidance=news2_guidance,
        trend_findings=trend_text,
        structured_trends=structured_trends,
        trend_alerts=trend_alerts,
        analysis_status=status,
    )


@tool("vital_signs_analyzer", args_schema=VitalSignsAnalyzerInput)
def vital_signs_analyzer_tool(
    age: Optional[int] = None,
    is_pregnant: Optional[bool] = None,
    gestational_age_weeks: Optional[int] = None,
    on_supplemental_oxygen: bool = False,
    spo2_scale: Literal[1, 2] = 1,
    hypercapnic_respiratory_failure: bool = False,
    consciousness: Literal["A", "C", "V", "P", "U"] = "A",
    temperature_unit: str = "C",
    pressure_unit: str = "mmHg",
    heart_rate: Optional[float] = None,
    blood_pressure_systolic: Optional[float] = None,
    blood_pressure_diastolic: Optional[float] = None,
    oxygen_saturation: Optional[float] = None,
    body_temperature: Optional[float] = None,
    respiratory_rate: Optional[float] = None,
    measured_at: Optional[datetime] = None,
    historical_readings: Optional[list[dict[str, Any]]] = None,
    other_measurements: Optional[dict[str, Any]] = None,
) -> dict:
    """Validate vital signs, convert explicit units, apply pediatric/adult/pregnancy rules, compute RCP NEWS2, and analyze trends."""
    result = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=age,
            is_pregnant=is_pregnant,
            gestational_age_weeks=gestational_age_weeks,
            on_supplemental_oxygen=on_supplemental_oxygen,
            spo2_scale=spo2_scale,
            hypercapnic_respiratory_failure=hypercapnic_respiratory_failure,
            consciousness=consciousness,
            temperature_unit=temperature_unit,
            pressure_unit=pressure_unit,
            heart_rate=heart_rate,
            blood_pressure_systolic=blood_pressure_systolic,
            blood_pressure_diastolic=blood_pressure_diastolic,
            oxygen_saturation=oxygen_saturation,
            body_temperature=body_temperature,
            respiratory_rate=respiratory_rate,
            measured_at=measured_at,
            historical_readings=historical_readings or [],
            other_measurements=other_measurements or {},
        )
    )
    return result.model_dump()
