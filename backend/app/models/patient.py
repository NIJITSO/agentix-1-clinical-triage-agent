"""Domain models for patient intake and encounter metadata."""

from datetime import datetime, timezone
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class ClinicalDatum(BaseModel):
    """Represents an observed clinical datum with explicit provenance."""

    value: Any
    unit: Optional[str] = None
    source: str = Field(..., description="Origin of datum, e.g. patient_intake_form, ehr_record")
    timestamp: datetime = Field(default_factory=utc_now)


class VitalSignsInput(BaseModel):
    """Structured vital sign input preserving None for unavailable measurements."""

    age: Optional[int] = Field(default=None, ge=0, le=130)
    is_pregnant: Optional[bool] = None
    gestational_age_weeks: Optional[int] = Field(default=None, ge=1, le=45)
    on_supplemental_oxygen: bool = False
    spo2_scale: Literal[1, 2] = 1
    hypercapnic_respiratory_failure: bool = False
    consciousness: Literal["A", "C", "V", "P", "U"] = "A"
    temperature_unit: str = "C"
    pressure_unit: str = "mmHg"
    heart_rate: Optional[float] = Field(default=None, description="Beats per minute (bpm)")
    blood_pressure_systolic: Optional[float] = Field(default=None, description="mmHg (or kPa)")
    blood_pressure_diastolic: Optional[float] = Field(default=None, description="mmHg (or kPa)")
    oxygen_saturation: Optional[float] = Field(default=None, description="SpO2 percentage")
    body_temperature: Optional[float] = Field(default=None, description="Degrees Celsius (or Fahrenheit)")
    respiratory_rate: Optional[float] = Field(default=None, description="Breaths per minute")
    measured_at: Optional[datetime] = None
    measurement_source: str = "manual_triage"
    device_id: Optional[str] = None
    historical_readings: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional prior vital sign readings with timestamp/source/device_id for trend analysis",
    )
    other_measurements: dict[str, Any] = Field(default_factory=dict)


class ImageReference(BaseModel):
    """Reference to an optional supported medical image."""

    image_path: str
    image_type: Literal["X-ray", "CT", "MRI", "Other"] = "X-ray"
    clinical_context: Optional[str] = None


class PatientIntakeRequest(BaseModel):
    """Multimodal intake payload submitted by clinical staff or intake UI."""

    patient_id: str = Field(..., min_length=1, max_length=64)
    encounter_id: Optional[str] = None
    age: Optional[int] = Field(default=None, ge=0, le=130)
    sex: Optional[Literal["F", "M", "Other", "Unknown"]] = None
    patient_description: Optional[str] = None
    clinical_notes: Optional[str] = None
    medical_history: Optional[str] = None
    reported_symptoms: list[str] = Field(default_factory=list)
    vital_signs: VitalSignsInput = Field(default_factory=VitalSignsInput)
    image_references: list[ImageReference] = Field(default_factory=list)
    source: str = Field(default="patient_intake_form")
    submitted_by_role: str = Field(default="triage_nurse")
    submitted_at: datetime = Field(default_factory=utc_now)
