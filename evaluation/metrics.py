"""Reproducible clinical evaluation metrics for Agentix Phase 3."""
from __future__ import annotations

from typing import Any


def compute_set_metrics(expected: set[str], predicted: set[str]) -> dict[str, Any]:
    """Compute precision, recall, F1, and counts for exact normalized string sets."""
    tp = len(expected & predicted)
    fp = len(predicted - expected)
    fn = len(expected - predicted)
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not expected and not predicted else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if not expected and not predicted else 0.0)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_micro_macro_f1(per_class_counts: dict[str, dict[str, int]]) -> dict[str, Any]:
    """Compute per-class, micro-averaged, and macro-averaged F1 from {label: {tp, fp, fn}}."""
    per_class: dict[str, dict[str, float | int]] = {}
    total_tp = 0
    total_fp = 0
    total_fn = 0
    f1_values: list[float] = []

    for label, counts in per_class_counts.items():
        tp = int(counts.get("tp", 0))
        fp = int(counts.get("fp", 0))
        fn = int(counts.get("fn", 0))
        total_tp += tp
        total_fp += fp
        total_fn += fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[label] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        f1_values.append(f1)

    micro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (
        2 * micro_prec * micro_rec / (micro_prec + micro_rec)
        if (micro_prec + micro_rec) > 0
        else 0.0
    )
    macro_f1 = sum(f1_values) / len(f1_values) if f1_values else 0.0

    return {
        "per_class": per_class,
        "micro_precision": round(micro_prec, 4),
        "micro_recall": round(micro_rec, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_f1": round(macro_f1, 4),
    }


def compute_binary_imaging_metrics(
    y_true: list[int],
    y_scores: list[float],
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute AUROC, AUPRC, sensitivity, specificity, precision, recall, F1, and confusion matrix."""
    if len(y_true) != len(y_scores) or not y_true:
        return {"status": "invalid_input", "reason": "Empty or mismatched label/score arrays."}

    tp = sum(1 for yt, ys in zip(y_true, y_scores) if yt == 1 and ys >= threshold)
    fp = sum(1 for yt, ys in zip(y_true, y_scores) if yt == 0 and ys >= threshold)
    fn = sum(1 for yt, ys in zip(y_true, y_scores) if yt == 1 and ys < threshold)
    tn = sum(1 for yt, ys in zip(y_true, y_scores) if yt == 0 and ys < threshold)

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * precision * sensitivity / (precision + sensitivity)) if (precision + sensitivity) > 0 else 0.0

    auroc: float | None = None
    auprc: float | None = None
    if len(set(y_true)) == 2:
        from sklearn.metrics import average_precision_score, roc_auc_score

        auroc = round(float(roc_auc_score(y_true, y_scores)), 4)
        auprc = round(float(average_precision_score(y_true, y_scores)), 4)

    return {
        "threshold": threshold,
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision": round(precision, 4),
        "recall": round(sensitivity, 4),
        "f1": round(f1, 4),
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
