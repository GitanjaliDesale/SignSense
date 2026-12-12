"""Prediction with confidence handling. Used by every recognition path."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from src.config import CONFIDENCE_THRESHOLD
from src.data.feature_extraction import FEATURE_DIM

STATUS_NO_HAND = "no_hand"
STATUS_UNCERTAIN = "uncertain"
STATUS_CONFIRMED = "confirmed"


@dataclass
class PredictionResult:
    label: Optional[str]                 # best guess (None when no hand)
    confidence: float                    # 0..1 model probability of ``label``
    status: str                          # no_hand / uncertain / confirmed
    top_k: List[Tuple[str, float]] = field(default_factory=list)

    @property
    def accepted_label(self) -> Optional[str]:
        """The label only when confidence cleared the threshold."""
        return self.label if self.status == STATUS_CONFIRMED else None


class Predictor:
    def __init__(self, model, label_encoder, threshold: float = CONFIDENCE_THRESHOLD):
        self.model = model
        self.label_encoder = label_encoder
        self.threshold = threshold
        self._names = label_encoder.inverse_transform(np.asarray(model.classes_))

    def predict(self, features: Optional[np.ndarray], threshold: Optional[float] = None, k: int = 3) -> PredictionResult:
        """Predict from a feature vector. ``None`` means no hand was detected."""
        if features is None:
            return PredictionResult(None, 0.0, STATUS_NO_HAND)
        features = np.asarray(features, dtype=np.float32).reshape(1, -1)
        if features.shape[1] != FEATURE_DIM:
            raise ValueError(f"Expected {FEATURE_DIM} features, got {features.shape[1]}")
        proba = np.asarray(self.model.predict_proba(features))[0]
        order = np.argsort(proba)[::-1][:k]
        top_k = [(str(self._names[i]), float(np.clip(proba[i], 0.0, 1.0))) for i in order]
        label, confidence = top_k[0]
        limit = self.threshold if threshold is None else threshold
        status = STATUS_CONFIRMED if confidence >= limit else STATUS_UNCERTAIN
        return PredictionResult(label, confidence, status, top_k)
