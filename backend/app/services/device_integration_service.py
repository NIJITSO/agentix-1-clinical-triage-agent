"""Bedside monitor & hospital EHR integration adapters (HL7 FHIR R4 Observations & HL7v2 ORU^R01)."""

from typing import Any, Optional

from app.models.patient import VitalSignsInput

# Standard LOINC code mapping for vital sign observations
LOINC_TO_VITAL_FIELD: dict[str, str] = {
    "8867-4": "heart_rate",
    "2708-6": "oxygen_saturation",
    "59408-5": "oxygen_saturation",
    "8480-6": "blood_pressure_systolic",
    "8462-4": "blood_pressure_diastolic",
    "8310-5": "body_temperature",
    "9279-1": "respiratory_rate",
}


def parse_fhir_observation_bundle(
    bundle: dict[str, Any],
    *,
    age: Optional[int] = None,
) -> VitalSignsInput:
    """Parse an HL7 FHIR R4 Bundle (or list of Observation resources) into VitalSignsInput."""
    entries = bundle.get("entry") or []
    resources = [
        entry.get("resource", entry) if isinstance(entry, dict) else {}
        for entry in entries
    ]
    if not resources and bundle.get("resourceType") == "Observation":
        resources = [bundle]

    kwargs: dict[str, Any] = {"age": age}

    for obs in resources:
        if obs.get("resourceType") != "Observation":
            continue

        # Handle Blood Pressure panel with components (85354-9)
        components = obs.get("component") or []
        if components:
            for comp in components:
                _extract_fhir_component(comp, kwargs)
            continue

        _extract_fhir_component(obs, kwargs)

    return VitalSignsInput(**kwargs)


def _extract_fhir_component(node: dict[str, Any], kwargs: dict[str, Any]) -> None:
    codings = (node.get("code") or {}).get("coding") or []
    val_qty = node.get("valueQuantity") or {}
    val = val_qty.get("value")
    if not isinstance(val, (int, float)):
        return

    unit = str(val_qty.get("unit") or val_qty.get("code") or "").lower()
    for coding in codings:
        code = str(coding.get("code") or "")
        field = LOINC_TO_VITAL_FIELD.get(code)
        if not field:
            continue
        kwargs[field] = float(val)
        if field == "body_temperature" and ("f" in unit or "degf" in unit):
            kwargs["temperature_unit"] = "F"
        elif field in ("blood_pressure_systolic", "blood_pressure_diastolic") and "kpa" in unit:
            kwargs["pressure_unit"] = "kPa"
        break


def parse_hl7v2_oru_message(
    hl7_text: str,
    *,
    age: Optional[int] = None,
) -> VitalSignsInput:
    """Parse HL7v2 ORU^R01 OBX segments from bedside monitors into VitalSignsInput."""
    kwargs: dict[str, Any] = {"age": age}
    lines = [line.strip() for line in hl7_text.replace("\r", "\n").split("\n") if line.strip()]

    for line in lines:
        if not line.startswith("OBX|"):
            continue
        fields = line.split("|")
        if len(fields) < 6:
            continue
        obs_id = fields[3].split("^")[0].strip()
        raw_val = fields[5].strip()
        unit = fields[6].strip().lower() if len(fields) > 6 else ""

        target_field = LOINC_TO_VITAL_FIELD.get(obs_id)
        if not target_field:
            continue
        try:
            num_val = float(raw_val)
        except ValueError:
            continue

        kwargs[target_field] = num_val
        if target_field == "body_temperature" and "f" in unit:
            kwargs["temperature_unit"] = "F"
        elif target_field in ("blood_pressure_systolic", "blood_pressure_diastolic") and "kpa" in unit:
            kwargs["pressure_unit"] = "kPa"

    return VitalSignsInput(**kwargs)
