"""Optional Hugging Face BioClinicalBERT / ClinicalBERT NER pipeline with honest status reporting."""

import importlib.util
import logging
import time
from typing import Any, Optional

from app.config import settings
from app.models.triage import ModelExecutionStatus

logger = logging.getLogger("agentix.clinical_bert")


class BioClinicalBERTService:
    """Lazy loader for Hugging Face ClinicalBERT / BioClinicalBERT token-classification models.

    Clearly distinguishes configuration, installed dependencies, weight loading,
    CPU/CUDA device selection, label schema verification, and inference execution.
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.clinical_bert_model
        self._pipeline: Any = None
        self._tokenizer: Any = None
        self._model: Any = None
        self._checked = False
        self._loaded = False
        self._device = "cpu"
        self._labels: list[str] = []
        self._last_error: Optional[str] = None

    @staticmethod
    def _dependencies_installed() -> bool:
        return (
            importlib.util.find_spec("transformers") is not None
            and importlib.util.find_spec("torch") is not None
        )

    def _detect_device(self) -> tuple[str, int]:
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "cuda", 0
        except Exception:
            pass
        return "cpu", -1

    def ensure_loaded(self) -> ModelExecutionStatus:
        """Attempt lazy tokenizer + model initialization if enabled and dependencies exist."""
        configured = bool(settings.enable_clinical_bert)
        deps_ok = self._dependencies_installed()

        if not configured:
            return ModelExecutionStatus(
                model_identifier=self.model_name,
                model_configured=False,
                dependencies_installed=deps_ok,
                weights_available=False,
                model_loaded=False,
                device="cpu",
                inference_status="disabled",
                fallback_reason="AGENTIX_ENABLE_CLINICAL_BERT is false; deterministic + optional LLM NER active.",
            )

        if not deps_ok:
            return ModelExecutionStatus(
                model_identifier=self.model_name,
                model_configured=True,
                dependencies_installed=False,
                weights_available=False,
                model_loaded=False,
                device="cpu",
                inference_status="unavailable",
                fallback_reason="Optional NLP dependencies ('transformers', 'torch') are not installed.",
            )

        if self._checked:
            return ModelExecutionStatus(
                model_identifier=self.model_name,
                model_configured=True,
                dependencies_installed=True,
                weights_available=self._loaded,
                model_loaded=self._loaded,
                device=self._device,
                inference_status="completed" if self._loaded else "failed",
                model_labels=self._labels,
                fallback_reason=self._last_error,
            )

        self._checked = True
        try:
            from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline  # type: ignore

            device_str, device_idx = self._detect_device()
            self._device = device_str
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForTokenClassification.from_pretrained(self.model_name)
            id2label = getattr(self._model.config, "id2label", {}) or {}
            self._labels = [str(v) for v in id2label.values()]

            # Verify label schema is a token-classification NER schema (not generic binary/uninitialized)
            if not self._labels or set(self._labels) == {"LABEL_0", "LABEL_1"}:
                raise ValueError(
                    f"Checkpoint '{self.model_name}' does not expose a clinical NER label schema (found: {self._labels})."
                )

            self._pipeline = pipeline(
                "token-classification",
                model=self._model,
                tokenizer=self._tokenizer,
                aggregation_strategy="simple",
                device=device_idx,
            )
            self._loaded = True
            self._last_error = None
            logger.info("Loaded ClinicalBERT NER model '%s' on %s", self.model_name, self._device)
            return ModelExecutionStatus(
                model_identifier=self.model_name,
                model_configured=True,
                dependencies_installed=True,
                weights_available=True,
                model_loaded=True,
                device=self._device,
                inference_status="completed",
                model_labels=self._labels,
            )
        except Exception as exc:
            self._loaded = False
            self._last_error = f"ClinicalBERT initialization failed: {exc}"
            logger.warning("%s", self._last_error)
            return ModelExecutionStatus(
                model_identifier=self.model_name,
                model_configured=True,
                dependencies_installed=True,
                weights_available=False,
                model_loaded=False,
                device=self._device,
                inference_status="failed",
                fallback_reason=self._last_error,
            )

    def extract_entities_batch(
        self,
        texts: list[str],
        *,
        is_french: bool = False,
    ) -> tuple[list[list[dict[str, Any]]], ModelExecutionStatus]:
        """Run batch token-classification if enabled, loaded, and language-appropriate."""
        status = self.ensure_loaded()
        if not texts or not status.model_loaded or self._pipeline is None:
            return [[] for _ in texts], status

        # English BioClinicalBERT checkpoints should not claim French NER support
        if is_french and "multilingual" not in self.model_name.lower() and "camembert" not in self.model_name.lower():
            status.inference_status = "unavailable"
            status.fallback_reason = (
                f"Configured English checkpoint '{self.model_name}' does not support French clinical NER; "
                "using deterministic French clinical NER."
            )
            return [[] for _ in texts], status

        t0 = time.perf_counter()
        try:
            raw_batches = self._pipeline(texts)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if texts and raw_batches and isinstance(raw_batches[0], dict):
                raw_batches = [raw_batches]

            parsed_batches: list[list[dict[str, Any]]] = []
            for batch in raw_batches:
                parsed_batches.append(
                    [
                        {
                            "word": item.get("word", ""),
                            "entity_group": item.get("entity_group", "PROBLEM"),
                            "score": round(float(item.get("score", 0.0)), 4),
                            "start": item.get("start"),
                            "end": item.get("end"),
                        }
                        for item in batch
                        if item.get("word")
                    ]
                )
            status.inference_status = "completed"
            status.inference_duration_ms = elapsed_ms
            return parsed_batches, status
        except Exception as exc:
            status.inference_status = "failed"
            status.fallback_reason = f"ClinicalBERT batch inference failed: {exc}"
            logger.warning("%s", status.fallback_reason)
            return [[] for _ in texts], status

    def extract_entities(
        self,
        text: str,
        *,
        is_french: bool = False,
    ) -> tuple[list[dict[str, Any]], ModelExecutionStatus]:
        batches, status = self.extract_entities_batch([text] if text.strip() else [], is_french=is_french)
        return (batches[0] if batches else []), status


clinical_bert_service = BioClinicalBERTService()
