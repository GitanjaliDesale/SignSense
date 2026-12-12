"""SVM (RBF kernel) with feature scaling; grid search on the training split only."""
from __future__ import annotations

import time

import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import CV_FOLDS, RANDOM_SEED
from src.models.common import TrainResult

GRID = {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 0.01]}
FAST_GRID = {"svc__C": [10], "svc__gamma": ["scale"]}


def train(X_train: np.ndarray, y_train: np.ndarray, seed: int = RANDOM_SEED, fast: bool = False) -> TrainResult:
    start = time.perf_counter()
    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("svc", SVC(kernel="rbf", probability=True, random_state=seed)),  # probability -> confidence scores
    ])
    search = GridSearchCV(pipeline, FAST_GRID if fast else GRID, cv=CV_FOLDS, scoring="f1_macro", n_jobs=-1)
    search.fit(X_train, y_train)
    return TrainResult(search.best_estimator_, search.best_params_, time.perf_counter() - start,
                       {"cv_f1_macro": float(search.best_score_)})
