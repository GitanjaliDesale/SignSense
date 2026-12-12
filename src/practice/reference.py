"""Reference poses for practice mode, derived from the real training data.

For each class we store the *medoid* training sample (the real sample closest to the class
average) as a 149-number feature vector in ``reference_poses.json`` next to the model. The
practice page draws it as a landmark skeleton. It is a picture of what the model learned for
that label, NOT an authoritative ISL chart, and the UI says so.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from src.config import NUM_LANDMARKS, REFERENCE_POSES_FILE
from src.data.feature_extraction import FEATURE_DIM, PER_HAND_DIM
from src.vision.hand_detector import HAND_CONNECTIONS


def build_reference_poses(X: np.ndarray, labels: np.ndarray) -> Dict[str, list]:
    """Medoid feature vector per class label."""
    poses: Dict[str, list] = {}
    for label in sorted(set(labels.tolist())):
        members = X[labels == label]
        centroid = members.mean(axis=0)
        medoid = members[np.argmin(np.linalg.norm(members - centroid, axis=1))]
        poses[str(label)] = [round(float(v), 5) for v in medoid]
    return poses


def save_reference_poses(poses: Dict[str, list], models_dir: Path) -> Path:
    path = Path(models_dir) / REFERENCE_POSES_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(poses), encoding="utf-8")
    return path


def load_reference_poses(models_dir: Path) -> Dict[str, list]:
    path = Path(models_dir) / REFERENCE_POSES_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if len(v) == FEATURE_DIM}


def _hands_from_vector(vec: np.ndarray) -> list[np.ndarray]:
    """Rebuild approximate (21, 2) hand shapes (second hand offset by the stored wrist offset)."""
    flags = vec[2 * PER_HAND_DIM:2 * PER_HAND_DIM + 2]
    offset = vec[2 * PER_HAND_DIM + 2:2 * PER_HAND_DIM + 5][:2]
    hands = []
    for slot in range(2):
        if flags[slot] < 0.5:
            continue
        block = vec[slot * PER_HAND_DIM: slot * PER_HAND_DIM + NUM_LANDMARKS * 3].reshape(NUM_LANDMARKS, 3)[:, :2].copy()
        if slot == 1:
            block = block + offset
        hands.append(block)
    return hands


def pose_to_svg(vector: list, size: int = 240) -> Optional[str]:
    """SVG skeleton of a stored pose (colours come from CSS classes so both themes work)."""
    vec = np.asarray(vector, dtype=np.float64)
    if vec.shape != (FEATURE_DIM,):
        return None
    hands = _hands_from_vector(vec)
    if not hands:
        return None
    pts = np.vstack(hands)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    span = max(float((hi - lo).max()), 1e-6)
    pad = 0.12 * size
    scale = (size - 2 * pad) / span
    offset_xy = (size - (hi - lo) * scale) / 2 - lo * scale
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}">']
    for hand in hands:
        xy = hand * scale + offset_xy
        for a, b in HAND_CONNECTIONS:
            parts.append(f'<line class="bone" x1="{xy[a,0]:.1f}" y1="{xy[a,1]:.1f}" x2="{xy[b,0]:.1f}" y2="{xy[b,1]:.1f}" '
                         'stroke-width="3" stroke-linecap="round"/>')
        for x, y in xy:
            parts.append(f'<circle class="joint" cx="{x:.1f}" cy="{y:.1f}" r="4"/>')
    parts.append("</svg>")
    return "".join(parts)
