"""Label encoding, de-duplication and reproducible train/val/test splitting."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import LabelEncoder

from src.config import RANDOM_SEED, TEST_FRACTION, TRAIN_FRACTION, VAL_FRACTION


def encode_labels(labels) -> Tuple[LabelEncoder, np.ndarray]:
    encoder = LabelEncoder()
    return encoder, encoder.fit_transform(np.asarray(labels))


def deduplicate_features(X: np.ndarray, y: np.ndarray, decimals: int = 4) -> np.ndarray:
    """Indices of rows to keep after dropping identical feature vectors.

    Exact (rounded) duplicates are typically the same image stored twice and
    would leak between train and test if kept.
    """
    seen: set = set()
    keep = []
    rounded = np.round(X, decimals)
    for i in range(len(X)):
        key = (int(y[i]), rounded[i].tobytes())
        if key in seen:
            continue
        seen.add(key)
        keep.append(i)
    return np.asarray(keep, dtype=np.int64)


def split_dataset(y: np.ndarray, groups: Optional[np.ndarray] = None, seed: int = RANDOM_SEED) -> Dict[str, np.ndarray]:
    """Return index arrays for train / val / test.

    * With ``groups`` (e.g. person or session ids) whole groups stay in one
      split, preventing identity leakage.
    * Otherwise a stratified split keeps class proportions.
    The test split is created first and never used for tuning.
    """
    if abs(TRAIN_FRACTION + VAL_FRACTION + TEST_FRACTION - 1.0) > 1e-9:
        raise ValueError("Split fractions must sum to 1")
    idx = np.arange(len(y))
    if groups is not None:
        outer = GroupShuffleSplit(n_splits=1, test_size=TEST_FRACTION, random_state=seed)
        trainval, test = next(outer.split(idx, y, groups))
        inner = GroupShuffleSplit(n_splits=1, test_size=VAL_FRACTION / (1 - TEST_FRACTION), random_state=seed)
        tr, va = next(inner.split(trainval, y[trainval], groups[trainval]))
        return {"train": trainval[tr], "val": trainval[va], "test": test}

    counts = np.bincount(y)
    if counts.min() < 3:
        raise ValueError(
            "Every class needs at least 3 samples for a stratified train/val/test split "
            f"(smallest class has {counts.min()})."
        )
    trainval, test = train_test_split(idx, test_size=TEST_FRACTION, stratify=y, random_state=seed)
    train, val = train_test_split(
        trainval, test_size=VAL_FRACTION / (1 - TEST_FRACTION), stratify=y[trainval], random_state=seed
    )
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}
