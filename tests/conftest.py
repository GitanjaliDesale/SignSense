"""Shared fixtures. Synthetic hands are used ONLY for tests - never for reported metrics."""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.feature_extraction import build_feature_vector  # noqa: E402

# A rough hand skeleton in a flat plane: wrist at origin, five fingers fanning out.
def make_hand(pose: int = 0, offset=(300.0, 300.0), scale: float = 1.0, rng=None) -> np.ndarray:
    pts = np.zeros((21, 3))
    angles = np.deg2rad(np.linspace(-60, 60, 5)) + pose * 0.15
    lengths = np.array([0.8, 1.0, 1.1, 1.0, 0.8]) * (1 + 0.12 * (pose % 4))
    pts[1:5, :2] = 0  # placeholder
    for f in range(5):
        base = 1 + f * 4
        for j in range(4):
            r = lengths[f] * (0.35 + 0.2 * j) * 100
            pts[base + j] = [r * np.sin(angles[f]), -r * np.cos(angles[f]), -0.5 * j]
    pts *= scale
    if rng is not None:
        pts += rng.normal(0, 1.0, pts.shape)
    pts[:, :2] += np.asarray(offset)
    return pts


@pytest.fixture
def synthetic_hand():
    return make_hand()


@pytest.fixture
def synthetic_dataset():
    """(X, y_str) with 5 well-separated pseudo-classes x 40 samples."""
    rng = np.random.default_rng(0)
    X, y = [], []
    for cls, name in enumerate("ABCDE"):
        for _ in range(40):
            X.append(build_feature_vector([make_hand(pose=cls * 3, rng=rng)]))
            y.append(name)
    return np.vstack(X), np.asarray(y)


def png_bytes(size=(64, 48), colour=(120, 160, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, colour).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def valid_png():
    return png_bytes()
