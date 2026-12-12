"""Where each recognition mode keeps its model. Alphabet and number models live in separate
folders, so training one can never overwrite the other."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from src.config import (BEST_MODEL_FILE, FEATURES_FILE, FEATURES_NUMBERS_FILE, MODE_ALPHABET, MODE_NUMBER, MODELS_DIR,
                        NUMBERS_MODELS_DIR, NUMBERS_RESULTS_DIR, PROCESSED_NUMBERS_DIR, RAW_DATASET_DIR,
                        RAW_NUMBERS_DIR, RESULTS_DIR)
from src.utils.helpers import read_json


@dataclass(frozen=True)
class ModePaths:
    mode: str
    models_dir: Path
    raw_dir: Path
    features_file: Path
    results_dir: Path


MODE_PATHS = {
    MODE_ALPHABET: ModePaths(MODE_ALPHABET, MODELS_DIR, RAW_DATASET_DIR, FEATURES_FILE, RESULTS_DIR),
    MODE_NUMBER: ModePaths(MODE_NUMBER, NUMBERS_MODELS_DIR, RAW_NUMBERS_DIR, FEATURES_NUMBERS_FILE, NUMBERS_RESULTS_DIR),
}


def paths_for(mode: str) -> ModePaths:
    try:
        return MODE_PATHS[mode]
    except KeyError as exc:
        raise ValueError(f"Unknown recognition mode: {mode}") from exc


def model_classes(mode: str) -> Optional[List[str]]:
    """Classes the trained model for ``mode`` really supports, or None if no model is trained."""
    paths = paths_for(mode)
    meta_file, model_file = paths.models_dir / "model_metadata.json", paths.models_dir / BEST_MODEL_FILE
    if not (meta_file.exists() and model_file.exists()):
        return None
    return list(read_json(meta_file).get("classes", [])) or None
