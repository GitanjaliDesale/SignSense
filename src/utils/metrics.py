"""Load saved evaluation results for the dashboard."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import pandas as pd

from src.config import METRICS_FILE, MODEL_DISPLAY_NAMES
from src.utils.helpers import read_json


class ResultsNotFoundError(FileNotFoundError):
    """No saved evaluation results (models not trained yet)."""


def load_evaluation_results(path: Path = METRICS_FILE) -> Dict:
    path = Path(path)
    if not path.exists():
        raise ResultsNotFoundError(f"No evaluation results at {path}. Train the models first.")
    data = read_json(path)
    if "models" not in data or not data["models"]:
        raise ResultsNotFoundError(f"{path} does not contain any model results.")
    return data


def results_to_dataframe(results: Dict) -> pd.DataFrame:
    rows = []
    for key, m in results["models"].items():
        rows.append({
            "Model": MODEL_DISPLAY_NAMES.get(key, key),
            "Accuracy": m["accuracy"],
            "Precision (macro)": m["precision_macro"],
            "Recall (macro)": m["recall_macro"],
            "F1 (macro)": m["f1_macro"],
            "F1 (weighted)": m["f1_weighted"],
            "Training time (s)": m["train_time_s"],
            "Inference (ms)": m["inference_ms"],
        })
    return pd.DataFrame(rows)
