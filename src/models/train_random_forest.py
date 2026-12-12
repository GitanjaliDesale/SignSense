"""Random Forest: grid search on the training split only."""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from src.config import CV_FOLDS, RANDOM_SEED
from src.models.common import TrainResult

# Kept modest on purpose: forest size drives the saved file size.
GRID = {"n_estimators": [100, 200], "max_depth": [None, 25], "min_samples_leaf": [1, 2]}
FAST_GRID = {"n_estimators": [30], "max_depth": [None], "min_samples_leaf": [1]}


def train(X_train: np.ndarray, y_train: np.ndarray, seed: int = RANDOM_SEED, fast: bool = False) -> TrainResult:
    start = time.perf_counter()
    search = GridSearchCV(
        RandomForestClassifier(random_state=seed, n_jobs=-1),
        FAST_GRID if fast else GRID, cv=CV_FOLDS, scoring="f1_macro", n_jobs=1,
    )
    search.fit(X_train, y_train)
    return TrainResult(search.best_estimator_, search.best_params_, time.perf_counter() - start,
                       {"cv_f1_macro": float(search.best_score_)})
