"""Evaluation on the untouched test split, plus model selection."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support

from src.config import MODEL_DISPLAY_NAMES


def measure_inference_ms(model, X: np.ndarray, n: int = 200) -> float:
    """Average single-sample ``predict_proba`` latency in milliseconds."""
    n = min(n, len(X))
    model.predict_proba(X[:1])  # warm-up
    start = time.perf_counter()
    for i in range(n):
        model.predict_proba(X[i:i + 1])
    return (time.perf_counter() - start) / n * 1000.0


def evaluate_model(model, X: np.ndarray, y: np.ndarray, label_names: Sequence[str], train_time_s: float,
                   best_params: Dict, extra: Dict | None = None) -> Dict:
    """Compute all reported metrics for one model on (X, y)."""
    y_pred = model.predict(X)
    labels = list(range(len(label_names)))
    p_macro, r_macro, f_macro, _ = precision_recall_fscore_support(y, y_pred, average="macro", zero_division=0)
    _, _, f_weighted, _ = precision_recall_fscore_support(y, y_pred, average="weighted", zero_division=0)
    per_class = classification_report(y, y_pred, labels=labels, target_names=list(label_names),
                                      output_dict=True, zero_division=0)
    per_class = {k: v for k, v in per_class.items() if k in label_names}
    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f_macro),
        "f1_weighted": float(f_weighted),
        "train_time_s": float(train_time_s),
        "inference_ms": float(measure_inference_ms(model, X)),
        "n_eval_samples": int(len(y)),
        "best_params": best_params,
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y, y_pred, labels=labels).tolist(),
        **(extra or {}),
    }


def select_best_model(val_f1: Dict[str, float], inference_ms: Dict[str, float], tolerance: float = 0.005) -> Dict:
    """Pick the model with the best *validation* macro-F1.

    Models within ``tolerance`` of the top score are treated as tied and the
    fastest at inference wins. The test split plays no part in selection.
    """
    top = max(val_f1.values())
    contenders = [k for k, v in val_f1.items() if top - v <= tolerance]
    best = min(contenders, key=lambda k: inference_ms[k])
    return {
        "best_model": best,
        "criterion": (f"highest validation macro-F1; models within {tolerance} of the top score are "
                      "tied and the lowest inference latency wins"),
        "val_f1_macro": val_f1,
        "tied_models": contenders,
    }


def save_confusion_matrix_png(matrix: List[List[int]], label_names: Sequence[str], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    path.parent.mkdir(parents=True, exist_ok=True)
    size = max(6, len(label_names) * 0.45)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    sns.heatmap(np.asarray(matrix), annot=len(label_names) <= 30, fmt="d", cmap="Greens", cbar=False,
                xticklabels=label_names, yticklabels=label_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def display_name(key: str) -> str:
    return MODEL_DISPLAY_NAMES.get(key, key)
