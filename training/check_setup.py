"""Print a readiness report: packages, hand model, dataset, trained models.

Usage:  python -m training.check_setup
"""
from __future__ import annotations

import importlib

from src.config import (BEST_MODEL_FILE, FEATURES_FILE, HAND_MODEL_PATH, METRICS_FILE, MODELS_DIR,
                        RAW_DATASET_DIR)

PACKAGES = ["cv2", "mediapipe", "numpy", "pandas", "sklearn", "joblib", "matplotlib", "seaborn", "PIL",
            "streamlit", "streamlit_webrtc", "plotly", "tensorflow", "pytest"]


def main() -> None:
    print("Packages")
    for name in PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"  [ok]      {name} {getattr(mod, '__version__', '')}")
        except Exception:
            note = " (only needed for training with --ann-backend keras)" if name == "tensorflow" else ""
            print(f"  [missing] {name}{note}")
    print("\nFiles")
    checks = [
        ("MediaPipe hand model", HAND_MODEL_PATH),
        ("Raw dataset folder", RAW_DATASET_DIR),
        ("Extracted features", FEATURES_FILE),
        ("Best trained model", MODELS_DIR / BEST_MODEL_FILE),
        ("Evaluation results", METRICS_FILE),
    ]
    for label, path in checks:
        print(f"  [{'ok' if path.exists() else 'missing':<7}] {label}: {path}")


if __name__ == "__main__":
    main()
