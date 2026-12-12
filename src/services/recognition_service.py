"""Glue between hand detection, feature extraction and prediction, plus the
temporal logic (smoothing and auto-capture) used by live recognition."""
from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Callable, Deque, List, Optional, Tuple

import numpy as np

from src.config import (AUTO_CAPTURE_COOLDOWN_SECONDS, AUTO_CAPTURE_HOLD_SECONDS, CONFIDENCE_THRESHOLD,
                        SMOOTHING_AGREEMENT, SMOOTHING_WINDOW)
from src.data.feature_extraction import build_feature_vector
from src.models.predict import STATUS_CONFIRMED, STATUS_NO_HAND, PredictionResult, Predictor
from src.vision.hand_detector import Hand, draw_hands


@dataclass
class RecognitionOutput:
    hands: List[Hand]
    prediction: PredictionResult
    annotated: np.ndarray


class RecognitionService:
    """One pipeline for images, snapshots and video frames (identical features)."""

    def __init__(self, detector, predictor: Predictor):
        self.detector = detector
        self.predictor = predictor

    def recognize(self, rgb: np.ndarray, threshold: Optional[float] = None) -> RecognitionOutput:
        hands = self.detector.detect(rgb)
        features = build_feature_vector([h.landmarks for h in hands])
        prediction = self.predictor.predict(features, threshold)
        return RecognitionOutput(hands, prediction, draw_hands(rgb, hands))


class PredictionSmoother:
    """Rolling majority vote over the last N frames.

    A letter is *stable* only if (a) at least ``agreement`` of the window
    predicted it and (b) those frames cleared the confidence threshold.
    Single-frame flicker therefore never reaches the display.
    """

    def __init__(self, window: int = SMOOTHING_WINDOW, agreement: float = SMOOTHING_AGREEMENT):
        self.window = window
        self.agreement = agreement
        self._votes: Deque[Tuple[Optional[str], float]] = deque(maxlen=window)

    def update(self, result: PredictionResult) -> Tuple[Optional[str], float]:
        """Add one frame; return (stable_label or None, mean confidence of its votes)."""
        if result.status == STATUS_NO_HAND:
            self._votes.clear()
            return None, 0.0
        self._votes.append((result.accepted_label, result.confidence))
        accepted = [v for v in self._votes if v[0] is not None]
        if len(self._votes) < max(3, self.window // 2) or not accepted:
            return None, 0.0
        label, count = Counter(v[0] for v in accepted).most_common(1)[0]
        if count / len(self._votes) < self.agreement:
            return None, 0.0
        conf = float(np.mean([c for l, c in accepted if l == label]))
        return label, conf

    def reset(self) -> None:
        self._votes.clear()


class AutoCapture:
    """Fires once when the same stable letter has been held long enough.

    After firing it will not fire again until the hand is removed or the
    letter changes (so holding a sign never types it repeatedly), and a
    cooldown separates two captures.
    """

    def __init__(self, hold_seconds: float = AUTO_CAPTURE_HOLD_SECONDS,
                 cooldown_seconds: float = AUTO_CAPTURE_COOLDOWN_SECONDS,
                 clock: Callable[[], float] = time.monotonic):
        self.hold_seconds = hold_seconds
        self.cooldown_seconds = cooldown_seconds
        self._clock = clock
        self._candidate: Optional[str] = None
        self._since = 0.0
        self._fired_for: Optional[str] = None
        self._last_fire = -1e9

    def update(self, stable_label: Optional[str]) -> Optional[str]:
        now = self._clock()
        if stable_label is None:
            self._candidate = None
            self._fired_for = None
            return None
        if stable_label != self._candidate:
            self._candidate = stable_label
            self._since = now
            self._fired_for = None
            return None
        if (self._fired_for != stable_label and now - self._since >= self.hold_seconds
                and now - self._last_fire >= self.cooldown_seconds):
            self._fired_for = stable_label
            self._last_fire = now
            return stable_label
        return None

    def progress(self) -> float:
        """0..1 progress toward the next capture, for UI feedback."""
        if self._candidate is None or self._fired_for == self._candidate:
            return 0.0
        return float(min(1.0, (self._clock() - self._since) / max(self.hold_seconds, 1e-6)))
