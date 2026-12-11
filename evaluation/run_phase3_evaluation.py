"""Reproducible Phase 3 evaluation runner for Agentix."""
from __future__ import annotations

import asyncio
import json
import os
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.models.patient import VitalSignsInput
from app.tools.medical_nlp_tool import MedicalNLPInput, run_medical_nlp_extractor
from app.tools.vital_signs_tool import run_vital_signs_analyzer
from evaluation.metrics import compute_micro_macro_f1, compute_set_metrics

SEED = 42


def evaluate_nlp(dataset_path: Path) -> dict[str, Any]:
    """Evaluate TOOL_01 separately on English and French controlled vignettes."""
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    results_by_lang: dict[str, Any] = {}
    categories = ["symptoms", "negated_symptoms", "medications", "allergies", "medical_history"]

    for lang in ("en", "fr"):
        lang_cases = [c for c in data["cases"] if c["language"] == lang]
        counts = {cat: {"tp": 0, "fp": 0, "fn": 0} for cat in categories}
        case_details: list[dict[str, Any]] = []

        for case in lang_cases:
            out = asyncio.run(
                run_medical_nlp_extractor(
                    MedicalNLPInput(
                        patient_description=case["patient_description"],
                        clinical_notes=case["clinical_notes"],
                        medical_history=case["medical_history"],
                    )
                )
            )
            case_metrics: dict[str, Any] = {}
            for cat in categories:
                expected = {s.strip().lower() for s in case["expected"].get(cat, [])}
                predicted = {s.strip().lower() for s in getattr(out, cat, [])}
                m = compute_set_metrics(expected, predicted)
                counts[cat]["tp"] += m["tp"]
                counts[cat]["fp"] += m["fp"]
                counts[cat]["fn"] += m["fn"]
                case_metrics[cat] = m
            case_details.append(
                {
                    "id": case["id"],
                    "extraction_method": out.extraction_method,
                    "requires_human_review": out.requires_human_review,
                    "metrics": case_metrics,
                }
            )

        summary = compute_micro_macro_f1(counts)
        results_by_lang[lang] = {
            "num_cases": len(lang_cases),
            "summary": summary,
            "cases": case_details,
        }

    return {
        "dataset_id": data["dataset_id"],
        "version": data["version"],
        "license": data["license"],
        "results_by_language": results_by_lang,
    }


def evaluate_news2(dataset_path: Path) -> dict[str, Any]:
    """Evaluate TOOL_02 NEWS2 scoring against independent RCP-NEWS2-2017 reference cases."""
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    passed = 0
    details: list[dict[str, Any]] = []

    for case in data["cases"]:
        inp = case["input"]
        exp = case["expected"]
        out = run_vital_signs_analyzer(
            VitalSignsInput(
                age=inp.get("age"),
                respiratory_rate=inp.get("respiratory_rate"),
                oxygen_saturation=inp.get("oxygen_saturation"),
                on_supplemental_oxygen=inp.get("supplemental_oxygen", False),
                spo2_scale=inp.get("spo2_scale", 1),
                hypercapnic_respiratory_failure=(inp.get("spo2_scale", 1) == 2),
                blood_pressure_systolic=inp.get("blood_pressure_systolic"),
                heart_rate=inp.get("heart_rate"),
                body_temperature=inp.get("body_temperature"),
                consciousness=inp.get("consciousness") or "A",
            )
        )
        res = {
            "applicable": out.news2_applicable,
            "total_score": out.news2_score,
            "risk_band": out.news2_risk_band,
            "spec_version": out.news2_spec_version,
        }
        ok = (
            res.get("applicable") == exp.get("applicable")
            and res.get("total_score") == exp.get("total_score")
            and (not exp.get("applicable") or res.get("risk_band") == exp.get("risk_band"))
        )
        if ok:
            passed += 1
        details.append(
            {
                "id": case["id"],
                "passed": ok,
                "expected": exp,
                "actual": {
                    "applicable": res.get("applicable"),
                    "total_score": res.get("total_score"),
                    "risk_band": res.get("risk_band"),
                    "spec_version": res.get("spec_version"),
                },
            }
        )

    return {
        "dataset_id": data["dataset_id"],
        "specification": data["specification"],
        "total_cases": len(data["cases"]),
        "passed": passed,
        "exact_match_rate": round(passed / len(data["cases"]), 4) if data["cases"] else 0.0,
        "cases": details,
    }


def main() -> None:
    random.seed(SEED)
    datasets_dir = PROJECT_ROOT / "evaluation" / "datasets"
    results_dir = PROJECT_ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "phase": "Phase 3 — Clinical Evaluation & Reliability",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "reproducibility": {
            "random_seed": SEED,
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "clinical_bert_enabled": os.getenv("AGENTIX_ENABLE_CLINICAL_BERT", "false"),
            "densenet_enabled": os.getenv("AGENTIX_ENABLE_DENSENET", "false"),
        },
        "tool_01_nlp_evaluation": evaluate_nlp(datasets_dir / "nlp_eval_en_fr.json"),
        "tool_02_news2_verification": evaluate_news2(datasets_dir / "news2_reference_cases.json"),
        "tool_03_imaging_dataset_evaluation": {
            "status": "NOT_PERFORMED",
            "reason": "No external labelled chest X-ray dataset (e.g., CheXpert/MIMIC-CXR) is bundled in the repository; synthetic phantom inference is excluded from clinical accuracy claims.",
        },
        "clinical_validation": {
            "status": "NOT_PERFORMED",
            "reason": "Requires prospective/retrospective clinical study, institutional IRB/ethics approval, and regulatory review.",
        },
    }

    out_path = results_dir / "phase3_evaluation_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Phase 3 evaluation complete -> {out_path}")


if __name__ == "__main__":
    main()
