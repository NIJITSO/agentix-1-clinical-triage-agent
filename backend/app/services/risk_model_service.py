"""External clinical dataset risk model loader (never uses synthetic toy training rows)."""

import json
import logging
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np

from app.config import PROJECT_ROOT

logger = logging.getLogger("agentix.risk_model")

DEFAULT_MODEL_PATH = PROJECT_ROOT / "backend" / "models" / "validated_risk_model.joblib"
DEFAULT_CARD_PATH = PROJECT_ROOT / "backend" / "models" / "model_card.json"

FEATURE_ORDER = (
    "age",
    "heart_rate",
    "oxygen_saturation",
    "blood_pressure_systolic",
    "body_temperature",
    "respiratory_rate",
)


class ExternalRiskModelService:
    """Loads an externally trained & calibrated clinical ML model artifact if present."""

    def __init__(
        self,
        model_path: Path = DEFAULT_MODEL_PATH,
        card_path: Path = DEFAULT_CARD_PATH,
    ) -> None:
        self.model_path = model_path
        self.card_path = card_path
        self._model: Any = None
        self._model_card: Optional[dict[str, Any]] = None
        self._checked = False

    def load_if_available(self) -> bool:
        if self._checked:
            return self._model is not None
        self._checked = True
        if self.model_path.exists() and self.card_path.exists():
            try:
                self._model = joblib.load(self.model_path)
                self._model_card = json.loads(self.card_path.read_text(encoding="utf-8"))
                logger.info("Loaded externally validated risk model: %s", self.model_card_version)
                return True
            except Exception as exc:
                logger.warning("Failed to load external risk model artifact: %s", exc)
                self._model = None
                self._model_card = None
        return False

    @property
    def is_loaded(self) -> bool:
        self.load_if_available()
        return self._model is not None

    @property
    def model_card_version(self) -> str:
        if self._model_card:
            return str(self._model_card.get("model_version", "external-validated-v1"))
        return "none-loaded"

    def predict_calibrated_risk(self, features: dict[str, Any]) -> Optional[float]:
        """Return calibrated probability only when an externally validated artifact is loaded."""
        if not self.load_if_available() or self._model is None:
            return None
        row = [
            float(features[k]) if isinstance(features.get(k), (int, float)) else np.nan
            for k in FEATURE_ORDER
        ]
        # Require at least 2 numeric features before invoking calibrated model
        if sum(1 for v in row if not np.isnan(v)) < 2:
            return None
        prob = float(self._model.predict_proba(np.array([row], dtype=float))[0][1])
        return round(prob, 4)


external_risk_model = ExternalRiskModelService()
