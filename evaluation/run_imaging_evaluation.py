"""Measure TOOL_03 (Medical Image Analyzer) with the real pretrained model.

Run: ./.venv/Scripts/python.exe evaluation/run_imaging_evaluation.py

The script downloads four public chest X-ray test images from the
torchxrayvision repository, runs the real DenseNet-121 weights on this machine,
and records engineering indicators:
- model load time and inference latency,
- reproducibility of the scores (same input twice),
- agreement with the published reference scores of the model card,
- the agent path: an attached image must make the agent choose TOOL_03 and
  carry the findings into the verified report.

It is not a clinical accuracy study: no labelled clinical dataset is bundled.
"""

from __future__ import annotations

import asyncio
import json
import os
import platform
import statistics
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

os.environ["AGENTIX_LLM_PROVIDER"] = "deterministic"
os.environ["AGENTIX_REQUIRE_LLM_PLANNER"] = "false"

from app.agents.triage_agent import EmergencyTriageAgent  # noqa: E402
from app.config import settings  # noqa: E402
from app.database.connection import init_db  # noqa: E402
from app.models.patient import ImageReference, PatientIntakeRequest, VitalSignsInput  # noqa: E402
from app.services.medical_imaging_service import (  # noqa: E402
    MedicalImagingModelRunner,
    preprocess_medical_image,
    select_imaging_pipeline,
)

RESULTS_PATH = PROJECT_ROOT / "evaluation" / "results" / "imaging_results.json"
SAMPLE_DIR = Path(tempfile.gettempdir()) / "agentix_imaging_samples"
BASE_URL = "https://raw.githubusercontent.com/mlmed/torchxrayvision/main/tests"

SAMPLES = [
    {"name": "00000001_000.png", "source": "NIH ChestX-ray14 test image"},
    {"name": "00027426_000.png", "source": "NIH ChestX-ray14 test image"},
    {"name": "16747_3_1.jpg", "source": "NIH ChestX-ray14 test image"},
    {"name": "covid-19-pneumonia-58-prior.jpg", "source": "Known COVID-19 pneumonia image"},
]

# Scores printed in the torchxrayvision model card example for 00000001_000.png
REFERENCE_SCORES = {
    "Atelectasis": 0.50577986,
    "Cardiomegaly": 0.62151504,
    "Emphysema": 0.503361,
    "Fibrosis": 0.5401596,
    "Infiltration": 0.5220189,
    "Nodule": 0.5091791,
    "Pleural_Thickening": 0.5104176,
}

REPEATS = 5


def _download_samples() -> list[Path]:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for sample in SAMPLES:
        target = SAMPLE_DIR / sample["name"]
        if not target.is_file():
            urllib.request.urlretrieve(f"{BASE_URL}/{sample['name']}", target)
        paths.append(target)
    return paths


def _percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return round(ordered[idx], 2)


def measure_model(paths: list[Path]) -> dict[str, Any]:
    runner = MedicalImagingModelRunner()
    pipeline = select_imaging_pipeline("X-ray")

    per_image: list[dict[str, Any]] = []
    inference_times: list[float] = []
    preprocess_times: list[float] = []
    load_ms: float | None = None
    repeat_deltas: list[float] = []

    for path in paths:
        t0 = time.perf_counter()
        pre = preprocess_medical_image(path, image_type="X-ray")
        pre_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        preprocess_times.append(pre_ms)

        backend, preds, top, status = runner.run_inference(preprocessed=pre, pipeline_name=pipeline)
        if status.load_duration_ms is not None:
            load_ms = status.load_duration_ms

        scores = {p["abnormality"]: p["raw_score"] for p in preds}
        first_run = list(preds)

        for _ in range(REPEATS - 1):
            t1 = time.perf_counter()
            _, repeat_preds, _, repeat_status = runner.run_inference(
                preprocessed=pre, pipeline_name=pipeline
            )
            inference_times.append(repeat_status.inference_duration_ms or 0.0)
            repeat_scores = {p["abnormality"]: p["raw_score"] for p in repeat_preds}
            for label, value in scores.items():
                if label in repeat_scores:
                    repeat_deltas.append(abs(value - repeat_scores[label]))

        inference_times.append(status.inference_duration_ms or 0.0)
        per_image.append(
            {
                "image": path.name,
                "source": next(s["source"] for s in SAMPLES if s["name"] == path.name),
                "preprocess_ms": pre_ms,
                "inference_status": status.inference_status,
                "model_backend": backend,
                "inference_ms": status.inference_duration_ms,
                "top_findings": first_run[:3],
                "all_scores": scores,
            }
        )

    reference_deltas = {}
    if per_image:
        observed = per_image[0]["all_scores"]
        reference_deltas = {
            label: round(abs(observed.get(label, 0.0) - value), 6)
            for label, value in REFERENCE_SCORES.items()
            if label in observed
        }

    return {
        "model_identifier": settings.imaging_checkpoint,
        "device": "cpu",
        "load_ms_weights_cached_on_disk": load_ms,
        "preprocess_ms_mean": round(statistics.mean(preprocess_times), 2),
        "inference_ms_mean": round(statistics.mean(inference_times), 2),
        "inference_ms_p50": _percentile(inference_times, 50),
        "inference_ms_p95": _percentile(inference_times, 95),
        "inference_runs": len(inference_times),
        "repeat_max_abs_score_delta": round(max(repeat_deltas), 6) if repeat_deltas else None,
        "reference_max_abs_score_delta": round(max(reference_deltas.values()), 6) if reference_deltas else None,
        "reference_deltas": reference_deltas,
        "per_image": per_image,
    }


async def measure_agent_path(image_path: Path) -> dict[str, Any]:
    upload_dir = Path(tempfile.mkdtemp(prefix="agentix_upload_"))
    settings.upload_dir = upload_dir
    stored = upload_dir / image_path.name
    stored.write_bytes(image_path.read_bytes())

    await init_db()
    agent = EmergencyTriageAgent(mode="agent")
    intake = PatientIntakeRequest(
        patient_id="IMG-EVAL",
        age=34,
        sex="F",
        patient_description="Cough and mild fever for two days.",
        reported_symptoms=["Cough", "Fever"],
        vital_signs=VitalSignsInput(
            age=34,
            heart_rate=88,
            oxygen_saturation=97,
            blood_pressure_systolic=118,
            blood_pressure_diastolic=76,
            body_temperature=38.1,
            respiratory_rate=16,
        ),
        image_references=[ImageReference(image_path=stored.name, image_type="X-ray")],
    )

    started = time.perf_counter()
    result = await agent.start_triage(intake)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

    trace = {t["tool_id"]: t for t in result.get("tool_trace", [])}
    image_trace = trace.get("TOOL_03") or {}
    decisions = result.get("decision_trace") or []
    report = result.get("triage_report") or {}

    return {
        "encounter_id": result.get("encounter_id"),
        "agent_mode": result.get("agent_mode"),
        "agent_chose_imaging": any(
            d.get("chose") == "run_tool: medical_image_analyzer" for d in decisions
        ),
        "tool_03_status": image_trace.get("status"),
        "tool_03_model_status": (image_trace.get("output_summary") or {}).get("model_status"),
        "candidate_findings": (image_trace.get("output_summary") or {}).get("candidate_findings", []),
        "report_image_summary": report.get("image_findings_summary", []),
        "verification_supported": (result.get("verification") or {}).get("supported"),
        "claims_checked": (result.get("verification") or {}).get("claims_checked"),
        "end_to_end_ms": elapsed_ms,
        "errors": result.get("errors", []),
    }


async def main() -> None:
    paths = _download_samples()
    print(f"Sample images: {len(paths)} in {SAMPLE_DIR}")

    model = measure_model(paths)
    agent = await measure_agent_path(paths[0])

    payload = {
        "evaluation": "tool_03_medical_image_analyzer",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "llm_mode": "deterministic",
        "reproducibility": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "repeats_per_image": REPEATS,
            "sample_source": f"{BASE_URL} (public torchxrayvision test images)",
        },
        "note": (
            "Engineering and runtime indicators only. No labelled clinical dataset was used, "
            "so this is not a measure of diagnostic accuracy. Scores are raw and uncalibrated."
        ),
        "model": model,
        "agent_path": agent,
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\nModel")
    print(f"  identifier                         {model['model_identifier']}")
    print(f"  load (weights on disk) ms          {model['load_ms_weights_cached_on_disk']}")
    print(f"  preprocess mean ms                 {model['preprocess_ms_mean']}")
    print(f"  inference mean / p50 / p95 ms      {model['inference_ms_mean']} / {model['inference_ms_p50']} / {model['inference_ms_p95']}")
    print(f"  repeat max abs score delta         {model['repeat_max_abs_score_delta']}")
    print(f"  reference max abs score delta      {model['reference_max_abs_score_delta']}")
    for item in model["per_image"]:
        top = ", ".join(f"{p['abnormality']}={p['raw_score']:.3f}" for p in item["top_findings"])
        print(f"  {item['image']:36} {item['inference_status']:10} {top}")

    print("\nAgent path")
    print(f"  chose imaging                      {agent['agent_chose_imaging']}")
    print(f"  TOOL_03 status                     {agent['tool_03_status']}")
    print(f"  findings in report                 {agent['report_image_summary']}")
    print(f"  verification supported             {agent['verification_supported']}")
    print(f"  end-to-end ms                      {agent['end_to_end_ms']}")
    print(f"\nResults written to {RESULTS_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
