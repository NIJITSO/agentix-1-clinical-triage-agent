"""Optional BioClinicalBERT / ClinicalBERT HuggingFace token-classification adapter."""

import logging
from typing import Any, Optional

from app.config import settings

logger = logging.getLogger("agentix.clinical_bert")


class BioClinicalBERTService:
    """Lazy loader for HuggingFace ClinicalBERT / BioClinicalBERT NER pipelines.

    Activated only when `AGENTIX_ENABLE_CLINICAL_BERT=true` and `transformers` +
    `torch` are installed in the runtime environment. Falls back cleanly otherwise.
    """

    def __init__(self, model_name: Optional[str] = None) -> None:
        self.model_name = model_name or settings.clinical_bert_model
        self._pipeline: Any = None
        self._checked = False
        self._available = False

    def is_available(self) -> bool:
        if not settings.enable_clinical_bert:
            return False
        if self._checked:
            return self._available
        self._checked = True
        try:
            from transformers import pipeline  # type: ignore

            self._pipeline = pipeline(
                "token-classification",
                model=self.model_name,
                aggregation_strategy="simple",
            )
            self._available = True
            logger.info("Loaded BioClinicalBERT NER pipeline: %s", self.model_name)
        except Exception as exc:
            logger.info("BioClinicalBERT pipeline unavailable (%s); using hybrid clinical NER.", exc)
            self._available = False
        return self._available

    def extract_entities(self, text: str) -> list[dict[str, Any]]:
        """Run BioClinicalBERT token-classification if enabled and available."""
        if not text.strip() or not self.is_available() or self._pipeline is None:
            return []
        try:
            raw = self._pipeline(text)
            return [
                {
                    "word": item.get("word", ""),
                    "entity_group": item.get("entity_group", "PROBLEM"),
                    "score": round(float(item.get("score", 0.0)), 4),
                    "start": item.get("start"),
                    "end": item.get("end"),
                }
                for item in raw
                if item.get("word")
            ]
        except Exception as exc:
            logger.warning("BioClinicalBERT inference failed: %s", exc)
            return []


clinical_bert_service = BioClinicalBERTService()
