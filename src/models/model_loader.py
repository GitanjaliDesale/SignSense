"""Save and load trained model artifacts."""
from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
from sklearn.preprocessing import LabelEncoder

from src.config import (BEST_MODEL_FILE, FEATURE_CONFIG_FILE, LABEL_ENCODER_FILE, METADATA_FILE, MODEL_FILES,
                        MODELS_DIR, NUM_HANDS)
from src.data.feature_extraction import FEATURE_DIM, PER_HAND_DIM
from src.utils.helpers import read_json, utc_now_iso, write_json


class ModelNotFoundError(FileNotFoundError):
    """Trained model files are missing."""


@dataclass
class Artifacts:
    model: Any
    label_encoder: LabelEncoder
    metadata: Dict


def feature_config() -> Dict:
    return {
        "feature_dim": FEATURE_DIM,
        "num_hands": NUM_HANDS,
        "per_hand_dim": PER_HAND_DIM,
        "hand_ordering": "by wrist x position, left-most in image first",
        "normalisation": "wrist-relative coordinates divided by max landmark distance in the image plane",
    }


def save_artifacts(models: Dict[str, Any], label_encoder: LabelEncoder, best_key: str, metadata: Dict,
                   models_dir: Path = MODELS_DIR) -> None:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    for key, model in models.items():
        joblib.dump(model, models_dir / MODEL_FILES[key], compress=3)
    shutil.copyfile(models_dir / MODEL_FILES[best_key], models_dir / BEST_MODEL_FILE)
    joblib.dump(label_encoder, models_dir / LABEL_ENCODER_FILE)
    write_json(models_dir / FEATURE_CONFIG_FILE, feature_config())
    write_json(models_dir / METADATA_FILE, {**metadata, "best_model": best_key, "feature_dim": FEATURE_DIM,
                                            "classes": list(label_encoder.classes_), "saved_at": utc_now_iso()})


def load_artifacts(models_dir: Path = MODELS_DIR, model_key: Optional[str] = None) -> Artifacts:
    """Load the best model (default) or a specific one."""
    models_dir = Path(models_dir)
    file = BEST_MODEL_FILE if model_key is None else MODEL_FILES.get(model_key)
    if file is None:
        raise ValueError(f"Unknown model key: {model_key}")
    needed = [models_dir / file, models_dir / LABEL_ENCODER_FILE, models_dir / METADATA_FILE]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        raise ModelNotFoundError(
            f"Missing model files in {models_dir}: {', '.join(missing)}. Train first: python -m training.train_all"
        )
    metadata = read_json(models_dir / METADATA_FILE)
    if metadata.get("feature_dim") != FEATURE_DIM:
        raise ModelNotFoundError(
            f"Saved model expects {metadata.get('feature_dim')} features but the code produces {FEATURE_DIM}. "
            "Re-run training."
        )
    return Artifacts(joblib.load(models_dir / file), joblib.load(models_dir / LABEL_ENCODER_FILE), metadata)
