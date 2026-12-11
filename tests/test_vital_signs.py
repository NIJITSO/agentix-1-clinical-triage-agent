"""Comprehensive tests for TOOL_02: Units, Pediatric/Pregnancy, Official RCP NEWS2, Timestamp Trends, FHIR/HL7v2."""

from datetime import datetime, timedelta, timezone

from app.services.device_integration_service import (
    parse_fhir_observation_bundle_detailed,
    parse_hl7v2_oru_message_detailed,
)
from app.tools.vital_signs_tool import VitalSignsAnalyzerInput, run_vital_signs_analyzer


def test_unit_conversion_explicit_and_ambiguous_rejection():
    # Explicit Fahrenheit & kPa conversion
    conv = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=40,
            body_temperature=101.3,
            temperature_unit="F",
            blood_pressure_systolic=16.0,
            blood_pressure_diastolic=10.5,
            pressure_unit="kPa",
        )
    )
    assert 38.4 <= conv.validated_measurements["body_temperature"] <= 38.6
    assert 119.5 <= conv.validated_measurements["blood_pressure_systolic"] <= 120.5
    assert any(r.conversion_applied for r in conv.unit_conversion_records)

    # Celsius & mmHg preservation (no conversion)
    pres = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(age=40, body_temperature=37.0, temperature_unit="C", blood_pressure_systolic=120, pressure_unit="mmHg")
    )
    assert pres.unit_conversions == []
    assert all(not r.conversion_applied for r in pres.unit_conversion_records)

    # Never guess Fahrenheit from numeric range (98.6 with temperature_unit='C' is implausible Celsius)
    no_guess = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(age=40, body_temperature=98.6, temperature_unit="C")
    )
    assert "body_temperature" not in no_guess.validated_measurements
    assert any("implausible" in err for err in no_guess.invalid_measurements)

    # Ambiguous / unsupported unit rejected
    bad_unit = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(age=40, body_temperature=310.0, temperature_unit="K", pressure_unit="bar")
    )
    assert any("temperature_unit" in err for err in bad_unit.invalid_measurements)
    assert any("pressure_unit" in err for err in bad_unit.invalid_measurements)


def test_official_rcp_news2_scale1_scale2_oxygen_and_age_rules():
    # Official RCP NEWS2 Scale 1 with supplemental O2 (+2) and Consciousness='C' (+3):
    # RR=22 (+2), SpO2=93 (+2), O2=True (+2), SBP=95 (+2), HR=115 (+2), Temp=38.5 (+1), Conscious='C' (+3) -> Total = 14 (high)
    out = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=65,
            respiratory_rate=22,
            oxygen_saturation=93,
            on_supplemental_oxygen=True,
            blood_pressure_systolic=95,
            heart_rate=115,
            body_temperature=38.5,
            consciousness="C",
        )
    )
    assert out.news2_applicable is True
    assert out.news2_spec_version == "RCP-NEWS2-2017"
    assert out.news2_score == 14
    assert out.news2_risk_band == "high"
    assert out.news2_component_scores["supplemental_oxygen"] == 2
    assert out.news2_component_scores["consciousness"] == 3

    # Scale 2 with confirmed hypercapnic respiratory failure: SpO2=90 -> 0 points on Scale 2!
    s2 = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=70,
            oxygen_saturation=90,
            spo2_scale=2,
            hypercapnic_respiratory_failure=True,
            on_supplemental_oxygen=False,
        )
    )
    assert s2.news2_spo2_scale == 2
    assert s2.news2_component_scores["oxygen_saturation"] == 0

    # Scale 2 requested WITHOUT hypercapnic respiratory failure -> defaults to Scale 1 with warning
    s2_guard = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(age=70, oxygen_saturation=90, spo2_scale=2, hypercapnic_respiratory_failure=False)
    )
    assert s2_guard.news2_spo2_scale == 1
    assert any("Scale 2 requested without confirmed hypercapnic" in w for w in s2_guard.validation_warnings)

    # Missing age must NOT silently assume adult eligibility
    no_age = run_vital_signs_analyzer(VitalSignsAnalyzerInput(age=None, heart_rate=110, oxygen_saturation=96))
    assert no_age.news2_applicable is False
    assert no_age.news2_risk_band == "age_unspecified_eligibility_unconfirmed"


def test_pediatric_and_pregnancy_handling():
    infant = run_vital_signs_analyzer(VitalSignsAnalyzerInput(age=0, heart_rate=125, blood_pressure_systolic=65))
    assert infant.age_group == "pediatric_infant"
    assert infant.news2_applicable is False
    assert any("Hypotension" in f for f in infant.abnormal_findings)

    preg = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(age=29, is_pregnant=True, gestational_age_weeks=28, heart_rate=106)
    )
    assert preg.requires_obstetric_review is True
    assert preg.gestational_age_weeks == 28
    assert preg.news2_applicable is False
    assert any("Obstetric review required" in w for w in preg.validation_warnings)


def test_timestamped_trends_out_of_order_and_duplicates():
    t0 = datetime(2026, 12, 11, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(minutes=20)
    t2 = t0 + timedelta(minutes=45)

    out = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=60,
            heart_rate=118,
            oxygen_saturation=90,
            blood_pressure_systolic=94,
            measured_at=t2,
            # Intentionally out-of-order + duplicate reading
            historical_readings=[
                {"timestamp": t1.isoformat(), "heart_rate": 96, "oxygen_saturation": 95, "blood_pressure_systolic": 114},
                {"timestamp": t0.isoformat(), "heart_rate": 88, "oxygen_saturation": 96, "blood_pressure_systolic": 122},
                {"timestamp": t0.isoformat(), "heart_rate": 88, "oxygen_saturation": 96, "blood_pressure_systolic": 122},
            ],
        )
    )

    assert any("Out-of-order" in w for w in out.validation_warnings)
    assert any("Duplicate" in w for w in out.validation_warnings)
    spo2_trend = next(t for t in out.structured_trends if t.trend_type == "SpO2_DETERIORATION")
    assert spo2_trend.baseline_value == 96.0
    assert spo2_trend.latest_value == 90.0
    assert spo2_trend.change == -6.0
    assert spo2_trend.time_interval == "45.0 min"
    assert spo2_trend.severity == "CRITICAL"


def test_fhir_and_hl7v2_valid_and_invalid_payloads():
    valid_fhir = {
        "resourceType": "Bundle",
        "entry": [
            {
                "resource": {
                    "resourceType": "Observation",
                    "status": "final",
                    "subject": {"reference": "Patient/P001"},
                    "encounter": {"reference": "Encounter/E001"},
                    "device": {"reference": "Device/MON-04"},
                    "effectiveDateTime": "2026-12-11T00:10:00Z",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "8867-4"}]},
                    "valueQuantity": {"value": 114, "code": "/min"},
                }
            }
        ],
    }
    ok_fhir = parse_fhir_observation_bundle_detailed(valid_fhir, age=55)
    assert ok_fhir.ack_status == "AA"
    assert ok_fhir.vital_signs.heart_rate == 114.0
    assert ok_fhir.device_reference == "Device/MON-04"

    # Invalid FHIR missing UCUM unit
    bad_fhir = {
        "resourceType": "Observation",
        "status": "final",
        "code": {"coding": [{"code": "8867-4"}]},
        "valueQuantity": {"value": 110},
    }
    err_fhir = parse_fhir_observation_bundle_detailed(bad_fhir)
    assert err_fhir.ack_status == "AE"
    assert any("missing UCUM unit" in e for e in err_fhir.errors)

    # HL7v2 ORU with duplicate OBX + unsupported code
    hl7 = (
        "MSH|^~\\&|MONITOR|ED|||\n"
        "PID|||P001\n"
        "PV1|||||||||||||||||||ENC-1\n"
        "OBX|1|NM|8867-4^Heart rate^LN||118|/min||||||F||20261211001000\n"
        "OBX|2|NM|8867-4^Heart rate^LN||118|/min||||||F||20261211001000\n"
        "OBX|3|NM|9999-9^Unknown^LN||42|units\n"
    )
    ok_hl7 = parse_hl7v2_oru_message_detailed(hl7, age=55)
    assert ok_hl7.ack_status == "AA"
    assert ok_hl7.patient_reference == "P001"
    assert ok_hl7.encounter_reference == "ENC-1"
    assert any("Duplicate OBX" in w for w in ok_hl7.warnings)
    assert any("Unsupported OBX" in w for w in ok_hl7.warnings)

    bad_hl7 = parse_hl7v2_oru_message_detailed("PID|||P001")
    assert bad_hl7.ack_status == "AR"
