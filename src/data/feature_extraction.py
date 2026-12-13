"""Landmark -> feature-vector conversion.

This single function set is used by training, image upload and live webcam
recognition, so feature dimensions can never differ between them.

Input  : up to two hands, each a (21, 3) array of landmark coordinates
         (x and z scaled by image width, y by image height).
Output : a fixed-length float32 vector of ``FEATURE_DIM`` values.

Per hand (72 values)
    * 63  wrist-relative, scale-normalised x/y/z of the 21 landmarks
    * 5   fingertip-to-wrist distances (normalised)
    * 4   gaps between neighbouring fingertips (normalised)
Whole sample (+5 values)
    * 2   presence flags for hand slot 0 / slot 1
    * 3   wrist-to-wrist offset (x, y, z) divided by the larger hand scale

Hands are ordered by wrist x-position (left-most in the image first) rather
than by MediaPipe's handedness label, which flips when an image is mirrored.
A missing second hand is zero-filled and flagged by its presence value.
"""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

from src.config import NUM_HANDS, NUM_LANDMARKS

FINGERTIPS = (4, 8, 12, 16, 20)
PER_HAND_DIM = NUM_LANDMARKS * 3 + len(FINGERTIPS) + (len(FINGERTIPS) - 1)  # 72
FEATURE_DIM = NUM_HANDS * PER_HAND_DIM + NUM_HANDS + 3  # 149
_EPS = 1e-6


def _normalise_hand(landmarks: np.ndarray) -> tuple[Optional[np.ndarray], float]:
    """Return (feature block, raw scale) for one hand, or (None, 0) if degenerate."""
    pts = landmarks.astype(np.float64) - landmarks[0]
    scale = float(np.max(np.linalg.norm(pts[:, :2], axis=1)))
    if not np.isfinite(scale) or scale < _EPS:
        return None, 0.0
    pts /= scale
    tips = pts[list(FINGERTIPS)]
    tip_to_wrist = np.linalg.norm(tips, axis=1)
    tip_gaps = np.linalg.norm(np.diff(tips, axis=0), axis=1)
    return np.concatenate([pts.ravel(), tip_to_wrist, tip_gaps]), scale


def build_feature_vector(hands: Iterable[np.ndarray] | Sequence[np.ndarray]) -> Optional[np.ndarray]:
    """Build the model input from detected hands.

    Returns ``None`` when no usable hand is present (so callers can show a
    "no hand detected" state instead of predicting on zeros).
    """
    valid: list[np.ndarray] = []
    for hand in hands:
        arr = np.asarray(hand, dtype=np.float64)
        if arr.shape != (NUM_LANDMARKS, 3) or not np.all(np.isfinite(arr)):
            continue
        valid.append(arr)
    if not valid:
        return None

    valid.sort(key=lambda a: a[0, 0])  # left-most wrist first
    blocks: list[np.ndarray] = []
    scales: list[float] = []
    wrists: list[np.ndarray] = []
    for arr in valid:
        block, scale = _normalise_hand(arr)
        if block is None:
            continue
        blocks.append(block)
        scales.append(scale)
        wrists.append(arr[0])
        if len(blocks) == NUM_HANDS:
            break
    if not blocks:
        return None

    vector = np.zeros(FEATURE_DIM, dtype=np.float64)
    for slot, block in enumerate(blocks):
        vector[slot * PER_HAND_DIM:(slot + 1) * PER_HAND_DIM] = block
    flags_start = NUM_HANDS * PER_HAND_DIM
    for slot in range(len(blocks)):
        vector[flags_start + slot] = 1.0
    if len(blocks) == 2:
        offset = (wrists[1] - wrists[0]) / max(max(scales), _EPS)
        vector[flags_start + NUM_HANDS:flags_start + NUM_HANDS + 3] = offset
    return vector.astype(np.float32)
