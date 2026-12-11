"""Train, calibrate, and validate an ED triage risk model on a real de-identified CSV dataset.

Usage:
    .\.venv\Scripts\python.exe scripts\train_risk_model.py --csv path\to\ed_triage_dataset.csv --target high_acuity_outcome

Expected CSV columns:
    Required features: age, heart_rate, oxygen_saturation, blood_pressure_systolic, body_temperature, respiratory_rate
    Target column (binary 0/1): high_acuity_outcome (or custom via --target)
    Optional subgroup columns for fairness evaluation: sex
"""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

FEATURE_COLUMNS = [
    "age",
    "heart_rate",
    "oxygen_saturation",
    "blood_pressure_systolic",
    "body_temperature",
    "respiratory_rate",
]


def load_dataset(csv_path: Path, target_col: str):
    x_rows, y_rows, sexes = [], [], []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            y_val = row.get(target_col)
            if y_val is None or y_val == "":
                continue
            feats = []
            for col in FEATURE_COLUMNS:
                raw = row.get(col)
                feats.append(float(raw) if raw not in (None, "", "NA", "null") else np.nan)
            x_rows.append(feats)
            y_rows.append(int(float(y_val)))
            sexes.append((row.get("sex") or "Unknown").strip())
    return np.array(x_rows, dtype=float), np.array(y_rows, dtype=int), np.array(sexes)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "n_samples": int(len(y_true)),
        "positive_rate": round(float(np.mean(y_true)), 4),
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else None,
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4) if len(np.unique(y_true)) > 1 else None,
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "sensitivity": round(float(sensitivity), 4),
        "specificity": round(float(specificity), 4),
        "false_negative_rate": round(float(1.0 - sensitivity), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & validate calibrated ED triage risk model.")
    parser.add_argument("--csv", type=Path, required=True, help="Path to de-identified ED dataset CSV")
    parser.add_argument("--target", type=str, default="high_acuity_outcome", help="Binary target column")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "backend" / "models",
        help="Output directory for validated_risk_model.joblib and model_card.json",
    )
    args = parser.parse_args()

    x, y, sexes = load_dataset(args.csv, args.target)
    if len(y) < 100:
        raise ValueError(f"Dataset too small ({len(y)} rows). At least 100 validated records are required.")

    x_train, x_test, y_train, y_test, _, sex_test = train_test_split(
        x, y, sexes, test_size=0.2, random_state=42, stratify=y
    )

    base_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("clf", HistGradientBoostingClassifier(max_depth=4, random_state=42)),
        ]
    )
    calibrated = CalibratedClassifierCV(base_pipeline, method="isotonic", cv=5)
    calibrated.fit(x_train, y_train)

    y_prob = calibrated.predict_proba(x_test)[:, 1]
    overall_metrics = compute_metrics(y_test, y_prob)

    subgroup_metrics = {}
    for group in np.unique(sex_test):
        mask = sex_test == group
        if np.sum(mask) >= 10:
            subgroup_metrics[f"sex={group}"] = compute_metrics(y_test[mask], y_prob[mask])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "validated_risk_model.joblib"
    card_path = args.out_dir / "model_card.json"

    joblib.dump(calibrated, model_path)
    model_card = {
        "model_version": f"calibrated-hgbc-{datetime.now(timezone.utc).strftime('%Y%m%d')}",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": args.csv.name,
        "features": FEATURE_COLUMNS,
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "overall_validation_metrics": overall_metrics,
        "subgroup_metrics": subgroup_metrics,
    }
    card_path.write_text(json.dumps(model_card, indent=2), encoding="utf-8")
    print(f"Saved calibrated model to {model_path}")
    print(f"Saved validation model card to {card_path}")


if __name__ == "__main__":
    main()
