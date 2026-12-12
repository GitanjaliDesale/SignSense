"""Shared model types: training result container and a NumPy MLP.

The ANN is trained with Keras (or scikit-learn's MLP as a fallback) but is
exported into ``NumpyMLP`` for inference, so the deployed web app does not
need TensorFlow (which is large and slow to install on free hosting).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import numpy as np


@dataclass
class TrainResult:
    model: Any
    best_params: Dict[str, Any]
    train_time_s: float                     # tuning + final fit, wall-clock
    extra: Dict[str, Any] = field(default_factory=dict)


class NumpyMLP:
    """Feed-forward ReLU network + softmax, with input standardisation baked in."""

    def __init__(self, weights: List[Tuple[np.ndarray, np.ndarray]], mean: np.ndarray, scale: np.ndarray,
                 classes: np.ndarray):
        self.weights = [(np.asarray(w, dtype=np.float32), np.asarray(b, dtype=np.float32)) for w, b in weights]
        self.mean = np.asarray(mean, dtype=np.float32)
        self.scale = np.where(np.asarray(scale) == 0, 1.0, scale).astype(np.float32)
        self.classes_ = np.asarray(classes)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        a = (np.asarray(X, dtype=np.float32) - self.mean) / self.scale
        for i, (w, b) in enumerate(self.weights):
            a = a @ w + b
            if i < len(self.weights) - 1:
                a = np.maximum(a, 0.0)
        a = a - a.max(axis=1, keepdims=True)
        e = np.exp(a)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
