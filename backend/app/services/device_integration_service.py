"""Bedside monitor & hospital EHR integration adapters (HL7 FHIR R4 Observations & HL7v2 ORU^R01)."""

from datetime import datetime, timezone
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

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

VALID_FHIR_STATUSES = {"registered", "preliminary", "final", "amended", "corrected"}

UCUM_VALID_UNITS: dict[str, set[str]] = {
    "heart_rate": {"/min", "{beats}/min", "bpm"},
    "oxygen_saturation": {"%"},
    "blood_pressure_systolic": {"mm[hg]", "mmhg", "kpa"},
    "blood_pressure_diastolic": {"mm[hg]", "mmhg", "kpa"},
    "body_temperature": {"cel", "c", "[degf]", "f", "degf"},
    "respiratory_rate": {"/min", "{breaths}/min", "breaths/min"},
}


class DeviceIngestionResult(BaseModel):
    vital_signs: VitalSignsInput
    patient_reference: Optional[str] = None
    encounter_reference: Optional[str] = None
    device_reference: Optional[str] = None
    effective_timestamp: Optional[datetime] = None
    ack_status: Literal["AA", "AE", "AR"] = "AA"  # Application Accept / Error / Reject
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    live_transport_connected: bool = False


def _parse_ts(raw: Optional[str]) -> Optional[datetime]:
    if not raw or not raw.strip():
        return None
    s = raw.strip()
    # HL7v2 YYYYMMDDHHMMSS
    if s.isdigit() and len(s) in (12, 14):
        fmt = "%Y%m%d%H%M%S" if len(s) == 14 else "%Y%m%d%H%M"
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def parse_fhir_observation_bundle_detailed(
    bundle: dict[str, Any],
    *,
    age: Optional[int] = None,
) -> DeviceIngestionResult:
    """Parse & validate HL7 FHIR R4 Observation resources/Bundles with LOINC, UCUM, references, and timestamps."""
    warnings: list[str] = []
    errors: list[str] = []

    if not isinstance(bundle, dict) or not bundle.get("resourceType"):
        return DeviceIngestionResult(
            vital_signs=VitalSignsInput(age=age),
            ack_status="AR",
            errors=["Invalid FHIR payload: missing 'resourceType'."],
        )

    if bundle.get("resourceType") == "Observation":
        resources = [bundle]
    elif bundle.get("resourceType") == "Bundle":
        entries = bundle.get("entry") or []
        resources = [e.get("resource", {}) for e in entries if isinstance(e, dict)]
    else:
        return DeviceIngestionResult(
            vital_signs=VitalSignsInput(age=age),
            ack_status="AR",
            errors=[f"Unsupported FHIR resourceType '{bundle.get('resourceType')}'."],
        )

    kwargs: dict[str, Any] = {"age": age, "measurement_source": "fhir_r4"}
    patient_ref: Optional[str] = None
    encounter_ref: Optional[str] = None
    device_ref: Optional[str] = None
    latest_ts: Optional[datetime] = None
    seen_obs_keys: set[tuple[str, str, float]] = set()

    for idx, obs in enumerate(resources):
        if obs.get("resourceType") != "Observation":
            warnings.append(f"Bundle entry #{idx + 1} skipped (not an Observation).")
            continue

        status = str(obs.get("status") or "").lower()
        if status and status not in VALID_FHIR_STATUSES:
            errors.append(f"Observation #{idx + 1} has invalid FHIR status '{status}'.")
            continue
        if status in ("entered-in-error", "cancelled"):
            warnings.append(f"Observation #{idx + 1} skipped (status='{status}').")
            continue

        patient_ref = patient_ref or (obs.get("subject") or {}).get("reference")
        encounter_ref = encounter_ref or (obs.get("encounter") or {}).get("reference")
        device_ref = device_ref or (obs.get("device") or {}).get("reference")
        if device_ref:
            kwargs["device_id"] = device_ref

        raw_eff = obs.get("effectiveDateTime")
        if raw_eff:
            ts = _parse_ts(str(raw_eff))
            if ts is None:
                errors.append(f"Observation #{idx + 1} has invalid effectiveDateTime '{raw_eff}'.")
            elif latest_ts is None or ts > latest_ts:
                latest_ts = ts

        components = obs.get("component") or []
        nodes = components if components else [obs]
        for node in nodes:
            _extract_fhir_node(node, kwargs, warnings, errors, seen_obs_keys, str(raw_eff or ""))

    if latest_ts is not None:
        kwargs["measured_at"] = latest_ts

    ack: Literal["AA", "AE", "AR"] = "AE" if errors else "AA"
    return DeviceIngestionResult(
        vital_signs=VitalSignsInput(**kwargs),
        patient_reference=patient_ref,
        encounter_reference=encounter_ref,
        device_reference=device_ref,
        effective_timestamp=latest_ts,
        ack_status=ack,
        warnings=warnings,
        errors=errors,
    )


def _extract_fhir_node(
    node: dict[str, Any],
    kwargs: dict[str, Any],
    warnings: list[str],
    errors: list[str],
    seen: set[tuple[str, str, float]],
    ts_str: str,
) -> None:
    codings = (node.get("code") or {}).get("coding") or []
    val_qty = node.get("valueQuantity") or {}
    val = val_qty.get("value")
    if not isinstance(val, (int, float)):
        errors.append("Observation missing numeric valueQuantity.value.")
        return

    unit_raw = str(val_qty.get("code") or val_qty.get("unit") or "").strip()
    unit_lower = unit_raw.lower()

    matched_field: Optional[str] = None
    for coding in codings:
        code = str(coding.get("code") or "")
        if code in LOINC_TO_VITAL_FIELD:
            matched_field = LOINC_TO_VITAL_FIELD[code]
            break

    if not matched_field:
        warnings.append(f"Unsupported LOINC coding in Observation: {codings}")
        return

    if not unit_lower:
        errors.append(f"{matched_field}: missing UCUM unit in FHIR Observation.")
        return
    if unit_lower not in UCUM_VALID_UNITS[matched_field]:
        errors.append(f"{matched_field}: invalid UCUM unit '{unit_raw}'.")
        return

    dedup = (matched_field, ts_str, float(val))
    if dedup in seen:
        warnings.append(f"Duplicate FHIR Observation ignored for {matched_field}={val}.")
        return
    seen.add(dedup)

    kwargs[matched_field] = float(val)
    if matched_field == "body_temperature":
        kwargs["temperature_unit"] = "F" if "f" in unit_lower else "C"
    elif matched_field in ("blood_pressure_systolic", "blood_pressure_diastolic"):
        kwargs["pressure_unit"] = "kPa" if "kpa" in unit_lower else "mmHg"


def parse_fhir_observation_bundle(bundle: dict[str, Any], *, age: Optional[int] = None) -> VitalSignsInput:
    """Backwards-compatible wrapper returning VitalSignsInput."""
    return parse_fhir_observation_bundle_detailed(bundle, age=age).vital_signs


def parse_hl7v2_oru_message_detailed(
    hl7_text: str,
    *,
    age: Optional[int] = None,
) -> DeviceIngestionResult:
    """Parse HL7v2 ORU^R01 (PID, PV1, OBR, OBX) with validation, duplicate detection, and ACK status."""
    warnings: list[str] = []
    errors: list[str] = []
    kwargs: dict[str, Any] = {"age": age, "measurement_source": "hl7v2_oru"}
    patient_ref: Optional[str] = None
    encounter_ref: Optional[str] = None
    latest_ts: Optional[datetime] = None
    seen: set[tuple[str, str, float]] = set()

    lines = [line.strip() for line in hl7_text.replace("\r", "\n").split("\n") if line.strip()]
    if not lines or not lines[0].startswith("MSH|"):
        return DeviceIngestionResult(
            vital_signs=VitalSignsInput(age=age),
            ack_status="AR",
            errors=["Invalid HL7v2 ORU message: missing MSH header segment."],
        )

    for line in lines:
        seg = line.split("|")[0]
        fields = line.split("|")
        if seg == "PID" and len(fields) > 3:
            patient_ref = fields[3].split("^")[0].strip() or patient_ref
        elif seg == "PV1" and len(fields) > 19:
            encounter_ref = fields[19].split("^")[0].strip() or encounter_ref
        elif seg == "OBR" and len(fields) > 7 and fields[7].strip():
            ts = _parse_ts(fields[7].strip())
            if ts is None:
                errors.append(f"Invalid OBR timestamp '{fields[7]}'.")
            else:
                latest_ts = ts
        elif seg == "OBX":
            if len(fields) < 6:
                errors.append(f"Malformed OBX segment (too few fields): '{line}'")
                continue
            obs_id = fields[3].split("^")[0].strip()
            raw_val = fields[5].strip()
            unit_raw = fields[6].strip() if len(fields) > 6 else ""
            unit_lower = unit_raw.lower()
            ts_str = fields[14].strip() if len(fields) > 14 else ""
            if ts_str:
                ts = _parse_ts(ts_str)
                if ts is None:
                    errors.append(f"Invalid OBX timestamp '{ts_str}'.")
                elif latest_ts is None or ts > latest_ts:
                    latest_ts = ts

            target_field = LOINC_TO_VITAL_FIELD.get(obs_id)
            if not target_field:
                warnings.append(f"Unsupported OBX observation code '{obs_id}'.")
                continue

            try:
                num_val = float(raw_val)
            except ValueError:
                errors.append(f"Non-numeric OBX value '{raw_val}' for {obs_id}.")
                continue

            if not unit_lower:
                errors.append(f"{target_field}: missing unit in OBX segment.")
                continue
            if unit_lower not in UCUM_VALID_UNITS[target_field]:
                errors.append(f"{target_field}: invalid unit '{unit_raw}' in OBX segment.")
                continue

            dedup = (target_field, ts_str, num_val)
            if dedup in seen:
                warnings.append(f"Duplicate OBX observation ignored for {target_field}={num_val}.")
                continue
            seen.add(dedup)

            kwargs[target_field] = num_val
            if target_field == "body_temperature":
                kwargs["temperature_unit"] = "F" if "f" in unit_lower else "C"
            elif target_field in ("blood_pressure_systolic", "blood_pressure_diastolic"):
                kwargs["pressure_unit"] = "kPa" if "kpa" in unit_lower else "mmHg"

    if latest_ts is not None:
        kwargs["measured_at"] = latest_ts

    ack: Literal["AA", "AE", "AR"] = "AE" if errors else "AA"
    return DeviceIngestionResult(
        vital_signs=VitalSignsInput(**kwargs),
        patient_reference=patient_ref,
        encounter_reference=encounter_ref,
        effective_timestamp=latest_ts,
        ack_status=ack,
        warnings=warnings,
        errors=errors,
    )


def parse_hl7v2_oru_message(hl7_text: str, *, age: Optional[int] = None) -> VitalSignsInput:
    """Backwards-compatible wrapper returning VitalSignsInput."""
    return parse_hl7v2_oru_message_detailed(hl7_text, age=age).vital_signs
