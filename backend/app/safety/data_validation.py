"""Input/output schema validation and contradiction detection helpers."""

from typing import Any


# Physiological plausibility bounds (beyond these values, sensor/entry error is flagged)
PLAUSIBLE_VITAL_BOUNDS: dict[str, tuple[float, float, str]] = {
    "heart_rate": (20.0, 260.0, "bpm"),
    "blood_pressure_systolic": (40.0, 280.0, "mmHg"),
    "blood_pressure_diastolic": (20.0, 180.0, "mmHg"),
    "oxygen_saturation": (40.0, 100.0, "%"),
    "body_temperature": (25.0, 45.0, "C"),
    "respiratory_rate": (2.0, 70.0, "breaths/min"),
}


def validate_vital_plausibility(
    measurements: dict[str, Any],
) -> tuple[dict[str, float], list[str], list[str]]:
    """Validate vital sign values without ever imputing missing values.

    Returns (validated_measurements, missing_measurements, invalid_measurements).
    """
    validated: dict[str, float] = {}
    missing: list[str] = []
    invalid: list[str] = []

    for field_name, (low, high, unit) in PLAUSIBLE_VITAL_BOUNDS.items():
        raw_val = measurements.get(field_name)
        if raw_val is None or raw_val == "":
            missing.append(field_name)
            continue
        try:
            numeric_val = float(raw_val)
        except (TypeError, ValueError):
            invalid.append(f"{field_name}: non-numeric value '{raw_val}'")
            continue

        if numeric_val < low or numeric_val > high:
            invalid.append(
                f"{field_name}: implausible value {numeric_val} {unit} (expected {low}-{high} {unit})"
            )
            continue

        validated[field_name] = numeric_val

    # Cross-field systolic/diastolic consistency check
    sbp = validated.get("blood_pressure_systolic")
    dbp = validated.get("blood_pressure_diastolic")
    if sbp is not None and dbp is not None and dbp >= sbp:
        invalid.append(
            f"blood_pressure: diastolic ({dbp} mmHg) >= systolic ({sbp} mmHg)"
        )

    return validated, missing, invalid


def usable_vital_measurements(
    raw_vitals: dict[str, Any], analysis: dict[str, Any] | None
) -> dict[str, Any]:
    """Use normalized measurements and exclude values the analyzer rejected."""
    analysis = analysis or {}
    measurements = {**raw_vitals, **analysis.get("validated_measurements", {})}
    for issue in analysis.get("invalid_measurements", []):
        field = issue.split(":", 1)[0]
        if field in PLAUSIBLE_VITAL_BOUNDS:
            measurements.pop(field, None)
    return measurements


def detect_clinical_contradictions(
    *,
    reported_symptoms: list[str],
    negated_symptoms: list[str],
    vital_abnormalities: list[str],
) -> list[str]:
    """Identify conflicts between stated symptoms, negations, and objective findings."""
    conflicts: list[str] = []
    reported_lower = {s.strip().lower() for s in reported_symptoms}
    negated_lower = {s.strip().lower() for s in negated_symptoms}

    for neg in negated_lower:
        for rep in reported_lower:
            if neg in rep or rep in neg:
                conflicts.append(
                    f"Conflicting symptom report: '{rep}' appears both reported and negated."
                )

    if any("fever" in neg for neg in negated_lower) and any(
        "hyperthermia" in ab.lower() or "fever" in ab.lower() for ab in vital_abnormalities
    ):
        conflicts.append(
            "Conflict: Patient denied fever, but measured body temperature indicates fever."
        )

    return conflicts
