
"""Frame processor for SignSense live webcam recognition.

Video frames continue flowing while hand recognition runs at a controlled
rate. Recognition uses the same feature extraction and prediction pipeline
as image upload and model training.
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.config import CONFIDENCE_THRESHOLD
from src.data.feature_extraction import build_feature_vector
from src.models.predict import STATUS_NO_HAND
from src.services.recognition_service import AutoCapture, PredictionSmoother
from src.vision.hand_detector import HandDetector, draw_hands

try:
    from streamlit_webrtc import VideoProcessorBase
except ImportError:
    VideoProcessorBase = object

logger = logging.getLogger(__name__)

# Performance settings
RECOGNITION_FPS = 15
RECOGNITION_WIDTH = 480

# Automatic capture must meet this confidence independently
# of the user's normal prediction threshold.
AUTO_CAPTURE_MIN_CONFIDENCE = 0.80


@dataclass
class LiveSnapshot:
    n_hands: int = 0
    stable_label: Optional[str] = None
    stable_confidence: float = 0.0
    raw_label: Optional[str] = None
    raw_confidence: float = 0.0
    status: str = STATUS_NO_HAND
    hold_progress: float = 0.0
    frames: int = 0
    error: Optional[str] = None


class SignSenseProcessor(VideoProcessorBase):
    """Process browser webcam frames without blocking video unnecessarily."""

    def __init__(self, predictor, model_path=None):
        self.predictor = predictor

        detector_kwargs = {"mode": "video"}
        if model_path is not None:
            detector_kwargs["model_path"] = model_path

        self.detector = HandDetector(**detector_kwargs)

        self._lock = threading.Lock()
        self._settings_lock = threading.Lock()

        self._snapshot = LiveSnapshot()

        self._smoother = PredictionSmoother()
        self._auto = AutoCapture()

        self.captured = queue.Queue()

        self.threshold = CONFIDENCE_THRESHOLD
        self.mirror = False
        self.auto_capture = False
        self.hold_seconds = self._auto.hold_seconds

        self._recognition_interval = 1.0 / RECOGNITION_FPS
        self._last_recognition_time = 0.0

        self._last_overlay = None
        self._last_overlay_time = 0.0

        self._closed = False

    def update_settings(
        self,
        threshold: float,
        mirror: bool,
        auto_capture: bool,
        hold_seconds: float,
    ) -> None:
        """Update recognition settings safely from the Streamlit thread."""
        with self._settings_lock:
            self.threshold = float(threshold)
            self.mirror = bool(mirror)
            self.auto_capture = bool(auto_capture)
            self.hold_seconds = float(hold_seconds)
            self._auto.hold_seconds = float(hold_seconds)

    def snapshot(self) -> LiveSnapshot:
        """Return a thread-safe copy of the latest recognition result."""
        with self._lock:
            return LiveSnapshot(**self._snapshot.__dict__)

    def _get_settings(self):
        with self._settings_lock:
            return (
                self.threshold,
                self.mirror,
                self.auto_capture,
                self.hold_seconds,
            )

    def _update_snapshot(self, **values):
        with self._lock:
            current = self._snapshot.__dict__.copy()
            current.update(values)
            self._snapshot = LiveSnapshot(**current)

    def _recognize(self, rgb, threshold, auto_capture):
        """Run hand detection and prediction on a recognition frame."""
        import cv2

        original_height, original_width = rgb.shape[:2]

        # Reduce recognition workload while preserving the aspect ratio.
        if original_width > RECOGNITION_WIDTH:
            scale = RECOGNITION_WIDTH / original_width
            new_width = RECOGNITION_WIDTH
            new_height = max(1, int(original_height * scale))

            recognition_rgb = cv2.resize(
                rgb,
                (new_width, new_height),
                interpolation=cv2.INTER_AREA,
            )
        else:
            recognition_rgb = rgb

        hands = self.detector.detect(recognition_rgb)

        # Convert landmarks back to original-frame coordinates.
        # The detector's own arrays remain unchanged.
        scale_x = original_width / recognition_rgb.shape[1]
        scale_y = original_height / recognition_rgb.shape[0]

        feature_landmarks = []

        for hand in hands:
            landmarks = hand.landmarks.copy()
            landmarks[:, 0] *= scale_x
            landmarks[:, 1] *= scale_y
            feature_landmarks.append(landmarks)

        features = build_feature_vector(feature_landmarks)

        result = self.predictor.predict(features, threshold)

        stable, stable_confidence = self._smoother.update(result)

        # Automatic capture is only a suggestion. The UI should ask the
        # user to confirm before adding the sign to the sentence.
        if auto_capture:
            eligible_label = (
                stable
                if stable and stable_confidence >= AUTO_CAPTURE_MIN_CONFIDENCE
                else None
            )

            fired = self._auto.update(eligible_label)

            if fired:
                self.captured.put((fired, stable_confidence))
        else:
            self._auto.update(None)

        annotated = draw_hands(rgb, hands)

        if stable:
            cv2.putText(
                annotated,
                f"{stable} {stable_confidence:.0%}",
                (16, 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (245, 242, 239),
                3,
                cv2.LINE_AA,
            )

        return annotated, hands, result, stable, stable_confidence

    def recv(self, frame):
        """Receive one browser frame and return its annotated video frame."""
        import av

        rgb = frame.to_ndarray(format="rgb24")

        threshold, mirror, auto_capture, _ = self._get_settings()

        if mirror:
            rgb = np.ascontiguousarray(rgb[:, ::-1])

        now = time.monotonic()
        output = rgb

        should_recognize = (
            now - self._last_recognition_time >= self._recognition_interval
        )

        if should_recognize:
            self._last_recognition_time = now

            try:
                (
                    annotated,
                    hands,
                    result,
                    stable,
                    stable_confidence,
                ) = self._recognize(rgb, threshold, auto_capture)

                self._last_overlay = annotated
                self._last_overlay_time = now

                self._update_snapshot(
                    n_hands=len(hands),
                    stable_label=stable,
                    stable_confidence=stable_confidence,
                    raw_label=result.label,
                    raw_confidence=result.confidence,
                    status=result.status,
                    hold_progress=(
                        self._auto.progress() if auto_capture else 0.0
                    ),
                    frames=self._snapshot.frames + 1,
                    error=None,
                )

                output = annotated

            except Exception as exc:
                logger.exception("SignSense webcam recognition failed")

                self._update_snapshot(
                    frames=self._snapshot.frames + 1,
                    error=str(exc),
                )

        # Reuse the last annotated frame briefly between recognition updates.
        # Otherwise return the current camera frame rather than freezing video.
        if (
            self._last_overlay is not None
            and now - self._last_overlay_time < 0.25
            and self._last_overlay.shape == rgb.shape
        ):
            output = self._last_overlay.copy()

        return av.VideoFrame.from_ndarray(output, format="rgb24")

    def on_ended(self):
        """Release MediaPipe resources when the WebRTC stream ends."""
        if self._closed:
            return

        self._closed = True

        try:
            self.detector.close()
        except Exception:
            logger.exception("Could not close MediaPipe hand detector")
