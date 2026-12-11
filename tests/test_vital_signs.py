"""Unit tests for TOOL_02: Vital Signs Analyzer (Units, Pediatric Ranges, NEWS2, Trends, FHIR/HL7v2)."""

from app.services.device_integration_service import parse_fhir_observation_bundle, parse_hl7v2_oru_message
from app.tools.vital_signs_tool import VitalSignsAnalyzerInput, run_vital_signs_analyzer


def test_vital_signs_p001_detects_abnormalities_and_missing_with_news2():
    output = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=58,
            heart_rate=115,
            oxygen_saturation=91,
            blood_pressure_systolic=None,
            blood_pressure_diastolic=None,
            body_temperature=None,
            respiratory_rate=None,
        )
    )

    assert output.validated_measurements["heart_rate"] == 115.0
    assert output.validated_measurements["oxygen_saturation"] == 91.0
    assert "Blood pressure" in output.missing_measurements
    assert "Temperature" in output.missing_measurements
    assert "Respiratory rate" in output.missing_measurements
    assert any("Elevated heart rate" in f for f in output.abnormal_findings)
    assert any("Low oxygen saturation" in f for f in output.abnormal_findings)
    assert any("hypoxemia" in a.lower() for a in output.safety_alerts)
    assert output.age_group == "adult"
    assert output.news2_applicable is True
    assert output.news2_score == 5
    assert output.news2_risk_band == "medium"


def test_vital_signs_unit_conversion_fahrenheit_and_kpa():
    output = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=40,
            body_temperature=101.3,
            temperature_unit="F",
            blood_pressure_systolic=16.0,
            blood_pressure_diastolic=10.5,
            pressure_unit="kPa",
        )
    )

    assert 38.4 <= output.validated_measurements["body_temperature"] <= 38.6
    assert 119.5 <= output.validated_measurements["blood_pressure_systolic"] <= 120.5
    assert len(output.unit_conversions) == 3
    assert any("fever" in f.lower() for f in output.abnormal_findings)


def test_vital_signs_rejects_implausible_and_inverted_bp():
    output = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=30,
            heart_rate=500,  # implausible
            blood_pressure_systolic=90,
            blood_pressure_diastolic=110,  # diastolic >= systolic
            oxygen_saturation=98,
        )
    )

    assert "heart_rate" not in output.validated_measurements
    assert any("heart_rate" in err for err in output.invalid_measurements)
    assert any("diastolic" in err for err in output.invalid_measurements)


def test_pediatric_age_specific_thresholds_and_news2_exclusion():
    # Infant HR 125 is normal; NEWS2 is NOT applicable under 16 years old
    infant_out = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(age=0, heart_rate=125, blood_pressure_systolic=65)
    )
    adult_out = run_vital_signs_analyzer(VitalSignsAnalyzerInput(age=40, heart_rate=125))

    assert infant_out.age_group == "pediatric_infant"
    assert infant_out.news2_applicable is False
    assert infant_out.news2_score is None
    assert "not_applicable_pediatric" in infant_out.news2_risk_band
    assert any("Hypotension" in f for f in infant_out.abnormal_findings)
    assert any("Elevated heart rate" in f for f in adult_out.abnormal_findings)


def test_vital_signs_trend_analysis_detects_deterioration():
    output = run_vital_signs_analyzer(
        VitalSignsAnalyzerInput(
            age=62,
            heart_rate=118,
            oxygen_saturation=90,
            blood_pressure_systolic=94,
            historical_readings=[
                {"heart_rate": 88, "oxygen_saturation": 96, "blood_pressure_systolic": 122},
                {"heart_rate": 94, "oxygen_saturation": 95, "blood_pressure_systolic": 116},
            ],
        )
    )

    assert any("SpO2 dropped" in t for t in output.trend_findings)
    assert any("Rising heart rate trend" in t for t in output.trend_findings)
    assert any("Falling systolic BP trend" in t for t in output.trend_findings)
    assert len(output.trend_alerts) == 3


def test_device_integration_parses_fhir_r4_and_hl7v2_oru():
    fhir_bundle = {
        "resourceType": "Bundle",
        "entry": [
            {
                "resource": {
                    "resourceType": "Observation",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "8867-4"}]},
                    "valueQuantity": {"value": 112, "unit": "bpm"},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "2708-6"}]},
                    "valueQuantity": {"value": 91, "unit": "%"},
                }
            },
            {
                "resource": {
                    "resourceType": "Observation",
                    "code": {"coding": [{"system": "http://loinc.org", "code": "8310-5"}]},
                    "valueQuantity": {"value": 101.5, "unit": "degF"},
                }
            },
        ],
    }
    fhir_vitals = parse_fhir_observation_bundle(fhir_bundle, age=55)
    assert fhir_vitals.heart_rate == 112.0
    assert fhir_vitals.oxygen_saturation == 91.0
    assert fhir_vitals.temperature_unit == "F"

    hl7_msg = (
        "MSH|^~\\&|MONITOR|ED|||\n"
        "OBX|1|NM|8867-4^Heart rate^LN||120|/min\n"
        "OBX|2|NM|59408-5^Oxygen saturation^LN||89|%\n"
        "OBX|3|NM|8480-6^Systolic BP^LN||86|mmHg\n"
    )
    hl7_vitals = parse_hl7v2_oru_message(hl7_msg, age=60)
    assert hl7_vitals.heart_rate == 120.0
    assert hl7_vitals.oxygen_saturation == 89.0
    assert hl7_vitals.blood_pressure_systolic == 86.0
