"""Clinical NER adapter.

The pretrained token-classification model now lives in the shared model
registry, so the NLP tool, the MCP model server and the model page all read the
same weights and the same load state. This module keeps the original public API
so the tool code and its tests stay unchanged.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from app.config import settings
from app.models.triage import ModelExecutionStatus
from app.services.model_registry import ModelUnavailable, registry

logger = logging.getLogger("agentix.clinical_bert")

# Biomedical NER labels that describe a patient problem. Age, dosage, anatomy,
# history and procedure labels are not symptoms and must not reach the tools.
CLINICAL_PROBLEM_LABELS = {
    "Sign_symptom",
    "Disease_disorder",
    "Clinical_event",
    "Injury_or_poisoning",
    "Symptom",
    "Disease",
    "Problem",
}
_PROBLEM_LABELS_LOWER = {label.lower() for label in CLINICAL_PROBLEM_LABELS}
MIN_NER_SCORE = 0.55
# Fragments the model tags as a symptom but that are not a clinical problem.
NER_FRAGMENT_STOPWORDS = {
    "pain",
    "ache",
    "acute",
    "severe",
    "mild",
    "chronic",
    "chest",
    "blood",
    "triage",
    "patient",
    "year",
    "years",
    "rate",
    "history",
    "currently",
    "onset",
}


class BioClinicalBERTService:
    """Adapter over the shared clinical NER model in the model registry."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.ner_model

    @staticmethod
    def _dependencies_installed() -> bool:
        import importlib.util

        return (
            importlib.util.find_spec("transformers") is not None
            and importlib.util.find_spec("torch") is not None
        )

    def ensure_loaded(self) -> ModelExecutionStatus:
        state = next(
            (item for item in registry.status() if item["key"] == "clinical_ner"), None
        )
        configured = bool(settings.enable_local_models or settings.enable_clinical_bert)
        deps_ok = self._dependencies_installed()
        loaded = bool(state and state["state"] == "ready")
        return ModelExecutionStatus(
            model_identifier=self.model_name,
            model_configured=configured,
            dependencies_installed=deps_ok,
            weights_available=loaded,
            model_loaded=loaded,
            device=(state or {}).get("device", "cpu"),
            inference_status="completed" if loaded else ("disabled" if not configured else "unavailable"),
            load_duration_ms=(state or {}).get("load_ms"),
            model_labels=list(((state or {}).get("extra") or {}).get("labels") or []),
            fallback_reason=None if loaded else (state or {}).get("last_error")
            or "Clinical NER model is loading or not available; deterministic NER is active.",
        )

    def extract_entities(
        self,
        text: str,
        *,
        is_french: bool = False,
    ) -> tuple[list[dict[str, Any]], ModelExecutionStatus]:
        """Run the pretrained NER model. English checkpoint: French text falls back."""
        status = self.ensure_loaded()
        if not text.strip():
            return [], status
        if is_french and "multilingual" not in self.model_name.lower():
            status.inference_status = "unavailable"
            status.fallback_reason = (
                f"Checkpoint '{self.model_name}' is English; deterministic French clinical NER is used."
            )
            return [], status
        try:
            spans = registry.ner(text)
            filtered = [
                span
                for span in spans
                if str(span.get("entity_group") or "").lower() in _PROBLEM_LABELS_LOWER
                and float(span.get("score") or 0.0) >= MIN_NER_SCORE
                and len(str(span.get("word") or "").strip()) >= 4
                and str(span.get("word") or "").strip().lower() not in NER_FRAGMENT_STOPWORDS
                and not str(span.get("word") or "").strip().replace("-", "").isdigit()
            ]
            status.inference_status = "completed"
            status.model_loaded = True
            status.weights_available = True
            return filtered, status
        except ModelUnavailable as exc:
            status.inference_status = "unavailable"
            status.model_loaded = False
            status.fallback_reason = str(exc)
            return [], status
        except Exception as exc:  # pragma: no cover - defensive
            status.inference_status = "failed"
            status.fallback_reason = f"Clinical NER inference failed: {exc}"
            logger.warning("%s", status.fallback_reason)
            return [], status

    def extract_entities_batch(
        self,
        texts: list[str],
        *,
        is_french: bool = False,
    ) -> tuple[list[list[dict[str, Any]]], ModelExecutionStatus]:
        batches: list[list[dict[str, Any]]] = []
        status = self.ensure_loaded()
        for text in texts:
            spans, status = self.extract_entities(text, is_french=is_french)
            batches.append(spans)
        return batches, status


clinical_bert_service = BioClinicalBERTService()
