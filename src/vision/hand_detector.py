"""MediaPipe Hand Landmarker wrapper (Tasks API) and landmark drawing.

The Tasks API needs a ``hand_landmarker.task`` model file. It is downloaded
once with ``python -m training.download_hand_model`` and committed to
``models/`` so deployment needs no runtime download.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

from src.config import (HAND_MODEL_PATH, MIN_DETECTION_CONFIDENCE, NUM_HANDS)

# Standard 21-point hand skeleton (pairs of landmark indices).
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class HandModelMissingError(FileNotFoundError):
    """Raised when hand_landmarker.task is not present."""


@dataclass
class Hand:
    """One detected hand."""

    landmarks: np.ndarray      # (21, 3) scaled coordinates used for features
    norm_xy: np.ndarray        # (21, 2) normalised 0-1 image coordinates, for drawing
    handedness: str            # "Left" / "Right" as reported by MediaPipe
    score: float


class HandDetector:
    """Detect up to two hands in RGB images.

    ``mode="image"`` for independent images, ``mode="video"`` for a stream
    (enables MediaPipe's frame-to-frame tracking).
    """

    def __init__(self, model_path: Path | str = HAND_MODEL_PATH, mode: str = "image",
                 num_hands: int = NUM_HANDS, min_confidence: float = MIN_DETECTION_CONFIDENCE):
        model_path = Path(model_path)
        if not model_path.exists():
            raise HandModelMissingError(
                f"MediaPipe hand model not found at {model_path}. "
                "Run: python -m training.download_hand_model"
            )
        if mode not in ("image", "video"):
            raise ValueError("mode must be 'image' or 'video'")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        self._mode = mode
        running_mode = vision.RunningMode.IMAGE if mode == "image" else vision.RunningMode.VIDEO
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running_mode,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts_ms = 0
        self._t0 = time.monotonic()

    def detect(self, rgb: np.ndarray) -> List[Hand]:
        """Return the hands found in an RGB uint8 image (empty list if none)."""
        if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected an RGB image with shape (H, W, 3)")
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        height, width = rgb.shape[:2]
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self._mode == "image":
            result = self._landmarker.detect(mp_image)
        else:
            ts = int((time.monotonic() - self._t0) * 1000)
            ts = max(ts, self._last_ts_ms + 1)  # must strictly increase
            self._last_ts_ms = ts
            result = self._landmarker.detect_for_video(mp_image, ts)
        return _convert_result(result, width, height)

    def close(self) -> None:
        self._landmarker.close()


def _convert_result(result, width: int, height: int) -> List[Hand]:
    hands: List[Hand] = []
    for idx, points in enumerate(result.hand_landmarks or []):
        norm = np.array([[p.x, p.y, p.z] for p in points], dtype=np.float64)
        scaled = norm * np.array([width, height, width], dtype=np.float64)
        label, score = "Unknown", 0.0
        if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
            cat = result.handedness[idx][0]
            label, score = cat.category_name, float(cat.score)
        hands.append(Hand(landmarks=scaled, norm_xy=norm[:, :2], handedness=label, score=score))
    return hands


def draw_hands(rgb: np.ndarray, hands: List[Hand], colour=(140, 141, 186),
               joint_colour=(223, 174, 105)) -> np.ndarray:
    """Return a copy of ``rgb`` with the hand skeletons drawn on it."""
    import cv2

    out = np.ascontiguousarray(rgb.copy())
    h, w = out.shape[:2]
    thickness = max(2, round(min(h, w) / 220))
    for hand in hands:
        pts = [(int(x * w), int(y * h)) for x, y in hand.norm_xy]
        for a, b in HAND_CONNECTIONS:
            cv2.line(out, pts[a], pts[b], colour, thickness, cv2.LINE_AA)
        for p in pts:
            cv2.circle(out, p, thickness + 1, joint_colour, -1, cv2.LINE_AA)
    return out
