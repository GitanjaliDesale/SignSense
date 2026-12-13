"""Turn a folder of sign images into a cached landmark-feature dataset."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

from src.config import (DATASET_SUMMARY_FILE, EXPECTED_CLASSES, FEATURES_FILE, MIN_DETECTION_RATE,
                        MIN_SAMPLES_PER_CLASS, RAW_DATASET_DIR)
from src.data.dataset_validation import DatasetNotFoundError, list_class_images
from src.data.feature_extraction import FEATURE_DIM, build_feature_vector
from src.utils.helpers import ensure_dir, get_logger, read_json, utc_now_iso, write_json
from src.vision.image_processor import ImageValidationError, load_image_file

log = get_logger("dataset")


class FeaturesNotFoundError(FileNotFoundError):
    """The processed feature file has not been generated yet."""


def extract_dataset_features(raw_dir: Path = RAW_DATASET_DIR, detector=None,
                             progress: Optional[Callable[[int, int], None]] = None) -> Dict:
    """Run hand detection + feature extraction over every image.

    ``detector`` is any object with ``detect(rgb) -> list[Hand]`` (a
    ``HandDetector`` in practice; tests inject a stub).
    Returns a dict with arrays ``X``, ``y`` (str labels), ``paths`` and an
    ``report`` describing failures per class.
    """
    classes = list_class_images(raw_dir)
    total = sum(len(v) for v in classes.values())
    X: List[np.ndarray] = []
    y: List[str] = []
    paths: List[str] = []
    report: Dict[str, Dict] = {c: {"images": len(p), "extracted": 0, "no_hand": 0, "unreadable": 0}
                               for c, p in classes.items()}
    done = 0
    for label, files in classes.items():
        for path in files:
            done += 1
            if progress and (done % 100 == 0 or done == total):
                progress(done, total)
            try:
                rgb = load_image_file(path)
            except ImageValidationError:
                report[label]["unreadable"] += 1
                continue
            vector = build_feature_vector([h.landmarks for h in detector.detect(rgb)])
            if vector is None:
                report[label]["no_hand"] += 1
                continue
            X.append(vector)
            y.append(label)
            paths.append(str(Path(path).relative_to(raw_dir)) if Path(path).is_relative_to(raw_dir) else str(path))
            report[label]["extracted"] += 1
    if not X:
        raise RuntimeError("No hands were detected in any image - check the dataset and hand model.")
    return {"X": np.vstack(X).astype(np.float32), "y": np.asarray(y), "paths": np.asarray(paths), "report": report}


def save_features(data: Dict, out_file: Path = FEATURES_FILE) -> None:
    ensure_dir(out_file.parent)
    np.savez_compressed(out_file, X=data["X"], y=data["y"], paths=data["paths"])
    write_json(out_file.with_name("extraction_report.json"),
               {"created": utc_now_iso(), "feature_dim": int(data["X"].shape[1]), "classes": data["report"]})


def load_features(path: Path = FEATURES_FILE) -> Dict[str, np.ndarray]:
    if not Path(path).exists():
        raise FeaturesNotFoundError(
            f"Feature file not found: {path}. Run: python -m training.train_all --stage extract"
        )
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in ("X", "y", "paths")}
    if data["X"].ndim != 2 or data["X"].shape[1] != FEATURE_DIM:
        raise ValueError(
            f"Feature file has dimension {data['X'].shape[-1]} but the code expects {FEATURE_DIM}. "
            "Re-run feature extraction."
        )
    return data


def build_dataset_summary(extraction_report: Dict[str, Dict], n_duplicates_removed: int,
                          split_sizes: Dict[str, int], dataset_name: str = "unspecified", expected_classes=None) -> Dict:
    """Honest per-class summary written to results/dataset_summary.json."""
    per_class = {}
    unsupported = {}
    for label, r in sorted(extraction_report.items()):
        rate = r["extracted"] / r["images"] if r["images"] else 0.0
        per_class[label] = {**r, "hand_detection_rate": round(rate, 4)}
        if r["extracted"] < MIN_SAMPLES_PER_CLASS:
            unsupported[label] = f"fewer than {MIN_SAMPLES_PER_CLASS} usable samples"
        elif rate < MIN_DETECTION_RATE:
            unsupported[label] = f"hand detected in only {rate:.0%} of images"
    missing = [c for c in (expected_classes if expected_classes is not None else EXPECTED_CLASSES) if c not in extraction_report]
    for c in missing:
        unsupported[c] = "no images in dataset"
    return {
        "created": utc_now_iso(),
        "dataset_name": dataset_name,
        "total_images": sum(r["images"] for r in extraction_report.values()),
        "total_usable_samples": sum(r["extracted"] for r in extraction_report.values()),
        "duplicates_removed": int(n_duplicates_removed),
        "n_classes": len(extraction_report),
        "per_class": per_class,
        "missing_classes": missing,
        "flagged_classes": unsupported,
        "split_sizes": split_sizes,
    }


def load_dataset_summary(path: Path = DATASET_SUMMARY_FILE) -> Dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"Dataset summary not found: {path}")
    return read_json(Path(path))


__all__ = ["extract_dataset_features", "save_features", "load_features", "build_dataset_summary",
           "load_dataset_summary", "FeaturesNotFoundError", "DatasetNotFoundError"]
