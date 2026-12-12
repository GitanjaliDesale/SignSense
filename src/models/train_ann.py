"""Artificial neural network (MLP).

Default backend is TensorFlow/Keras. ``backend="sklearn"`` uses scikit-learn's
``MLPClassifier`` and exists only so the pipeline can run where TensorFlow is
not installed; the chosen backend is recorded in the model metadata.

Hyper-parameters are chosen on the validation split (the test split is never
touched). The trained network is exported to ``NumpyMLP`` for inference.
"""
from __future__ import annotations

import time

import numpy as np
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED
from src.models.common import NumpyMLP, TrainResult

# (hidden layer sizes, dropout / L2 strength)
KERAS_CONFIGS = [((128, 64), 0.2), ((256, 128), 0.3)]
FAST_KERAS_CONFIGS = [((32,), 0.1)]
SKLEARN_CONFIGS = [((128, 64), 1e-4), ((256, 128), 1e-3)]
FAST_SKLEARN_CONFIGS = [((32,), 1e-4)]


def train(X_train, y_train, X_val, y_val, n_classes: int, seed: int = RANDOM_SEED, fast: bool = False,
          backend: str = "keras") -> TrainResult:
    if backend == "keras":
        return _train_keras(X_train, y_train, X_val, y_val, n_classes, seed, fast)
    if backend == "sklearn":
        return _train_sklearn(X_train, y_train, X_val, y_val, n_classes, seed, fast)
    raise ValueError("backend must be 'keras' or 'sklearn'")


def _train_keras(X_train, y_train, X_val, y_val, n_classes, seed, fast) -> TrainResult:
    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError("TensorFlow is not installed. Install requirements-train.txt, "
                          "or use --ann-backend sklearn.") from exc
    tf.keras.utils.set_random_seed(seed)
    start = time.perf_counter()
    scaler = StandardScaler().fit(X_train)
    Xt, Xv = scaler.transform(X_train), scaler.transform(X_val)

    best = None
    for hidden, dropout in (FAST_KERAS_CONFIGS if fast else KERAS_CONFIGS):
        layers = [tf.keras.layers.Input(shape=(Xt.shape[1],))]
        for units in hidden:
            layers += [tf.keras.layers.Dense(units, activation="relu"), tf.keras.layers.Dropout(dropout)]
        layers.append(tf.keras.layers.Dense(n_classes, activation="softmax"))
        model = tf.keras.Sequential(layers)
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy",
                      metrics=["accuracy"])
        stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=15, restore_best_weights=True)
        hist = model.fit(Xt, y_train, validation_data=(Xv, y_val), epochs=5 if fast else 200, batch_size=64,
                         callbacks=[stop], verbose=0)
        val_f1 = f1_score(y_val, np.argmax(model.predict(Xv, verbose=0), axis=1), average="macro")
        if best is None or val_f1 > best["val_f1"]:
            best = {"model": model, "val_f1": float(val_f1), "hidden": hidden, "dropout": dropout,
                    "epochs": len(hist.history["loss"])}

    dense = [l for l in best["model"].layers if isinstance(l, tf.keras.layers.Dense)]
    weights = [tuple(l.get_weights()) for l in dense]
    mlp = NumpyMLP(weights, scaler.mean_, scaler.scale_, np.arange(n_classes))
    parity = float(np.abs(mlp.predict_proba(X_val) - best["model"].predict(Xv, verbose=0)).max())
    if parity > 1e-3:
        raise RuntimeError(f"NumPy export does not match Keras output (max diff {parity:.2e})")
    return TrainResult(mlp, {"hidden_layers": list(best["hidden"]), "dropout": best["dropout"],
                             "epochs_run": best["epochs"]},
                       time.perf_counter() - start,
                       {"val_f1_macro": best["val_f1"], "backend": "keras", "keras_model": best["model"]})


def _train_sklearn(X_train, y_train, X_val, y_val, n_classes, seed, fast) -> TrainResult:
    from sklearn.neural_network import MLPClassifier

    start = time.perf_counter()
    scaler = StandardScaler().fit(X_train)
    Xt, Xv = scaler.transform(X_train), scaler.transform(X_val)
    best = None
    for hidden, alpha in (FAST_SKLEARN_CONFIGS if fast else SKLEARN_CONFIGS):
        clf = MLPClassifier(hidden_layer_sizes=hidden, alpha=alpha, max_iter=300 if fast else 400,
                            early_stopping=not fast, random_state=seed)
        clf.fit(Xt, y_train)
        val_f1 = f1_score(y_val, clf.predict(Xv), average="macro")
        if best is None or val_f1 > best["val_f1"]:
            best = {"clf": clf, "val_f1": float(val_f1), "hidden": hidden, "alpha": alpha}
    clf = best["clf"]
    mlp = NumpyMLP(list(zip(clf.coefs_, clf.intercepts_)), scaler.mean_, scaler.scale_, clf.classes_)
    return TrainResult(mlp, {"hidden_layers": list(best["hidden"]), "alpha": best["alpha"]},
                       time.perf_counter() - start, {"val_f1_macro": best["val_f1"], "backend": "sklearn"})
