import json

import numpy as np
import pytest

from conftest import make_hand
from src.data.feature_extraction import FEATURE_DIM, build_feature_vector
from src.data.preprocessing import encode_labels
from src.models import train_ann, train_random_forest, train_svm
from src.models.common import NumpyMLP
from src.models.evaluate import evaluate_model, select_best_model
from src.models.model_loader import ModelNotFoundError, load_artifacts, save_artifacts
from src.models.predict import STATUS_CONFIRMED, STATUS_NO_HAND, STATUS_UNCERTAIN, Predictor
from src.services.recognition_service import AutoCapture, PredictionSmoother, RecognitionService
from src.utils.metrics import ResultsNotFoundError, load_evaluation_results, results_to_dataframe
from training.train_all import run_training
from src.data.dataset_loader import save_features


@pytest.fixture
def trained(synthetic_dataset):
    X, y_str = synthetic_dataset
    enc, y = encode_labels(y_str)
    res = train_random_forest.train(X, y, fast=True)
    return Predictor(res.model, enc, threshold=0.6), enc, res, X, y


def test_prediction_output_format_and_confidence_range(trained):
    predictor, _, _, X, _ = trained
    r = predictor.predict(X[0])
    assert r.label in list("ABCDE")
    assert 0.0 <= r.confidence <= 1.0
    assert r.status in (STATUS_CONFIRMED, STATUS_UNCERTAIN)
    assert len(r.top_k) == 3 and all(0 <= c <= 1 for _, c in r.top_k)
    assert r.top_k[0][1] >= r.top_k[1][1] >= r.top_k[2][1]
    assert r.top_k[0][0] == r.label


def test_missing_hand_gives_no_hand_status(trained):
    r = trained[0].predict(None)
    assert r.status == STATUS_NO_HAND and r.label is None and r.confidence == 0.0 and r.accepted_label is None


def test_threshold_controls_status(trained):
    predictor, _, _, X, _ = trained
    assert predictor.predict(X[0], threshold=0.0).status == STATUS_CONFIRMED
    assert predictor.predict(X[0], threshold=1.01).status == STATUS_UNCERTAIN
    assert predictor.predict(X[0], threshold=1.01).accepted_label is None


def test_wrong_feature_dimension_rejected(trained):
    with pytest.raises(ValueError, match="149"):
        trained[0].predict(np.zeros(10))


def test_models_reach_high_accuracy_on_separable_synthetic_data(synthetic_dataset):
    """Sanity check of the training code path only - NOT a real-world accuracy claim."""
    X, y_str = synthetic_dataset
    enc, y = encode_labels(y_str)
    for res in (train_random_forest.train(X, y, fast=True), train_svm.train(X, y, fast=True),
                train_ann.train(X, y, X, y, 5, fast=True, backend="sklearn")):
        assert (res.model.predict(X) == y).mean() > 0.9


def test_numpy_mlp_probabilities_sum_to_one_and_match_manual_forward():
    rng = np.random.default_rng(1)
    w1, b1, w2, b2 = rng.normal(size=(4, 3)), rng.normal(size=3), rng.normal(size=(3, 2)), rng.normal(size=2)
    mean, scale = rng.normal(size=4), rng.uniform(0.5, 2, size=4)
    mlp = NumpyMLP([(w1, b1), (w2, b2)], mean, scale, np.array([0, 1]))
    X = rng.normal(size=(5, 4))
    z = np.maximum(((X - mean) / scale) @ w1 + b1, 0) @ w2 + b2
    expected = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    np.testing.assert_allclose(mlp.predict_proba(X), expected, atol=1e-5)
    np.testing.assert_allclose(mlp.predict_proba(X).sum(1), 1, atol=1e-6)


def test_keras_backend_without_tensorflow_gives_clear_error(synthetic_dataset):
    pytest.importorskip("numpy")
    try:
        import tensorflow  # noqa: F401
        pytest.skip("TensorFlow is installed; error path not applicable")
    except ImportError:
        X, y_str = synthetic_dataset
        _, y = encode_labels(y_str)
        with pytest.raises(ImportError, match="TensorFlow"):
            train_ann.train(X, y, X, y, 5, fast=True, backend="keras")


def test_keras_ann_trains_and_numpy_export_matches(synthetic_dataset):
    pytest.importorskip("tensorflow")
    X, y_str = synthetic_dataset
    _, y = encode_labels(y_str)
    res = train_ann.train(X, y, X, y, 5, fast=True, backend="keras")
    assert res.extra["backend"] == "keras" and (res.model.predict(X) == y).mean() > 0.8


def test_model_save_and_load_roundtrip(trained, tmp_path):
    predictor, enc, res, X, _ = trained
    save_artifacts({"random_forest": res.model, "svm": res.model, "ann": res.model}, enc, "random_forest",
                   {"seed": 1}, tmp_path)
    art = load_artifacts(tmp_path)
    assert art.metadata["best_model"] == "random_forest" and art.metadata["feature_dim"] == FEATURE_DIM
    np.testing.assert_allclose(art.model.predict_proba(X[:3]), res.model.predict_proba(X[:3]))
    assert load_artifacts(tmp_path, "svm").model is not None
    with pytest.raises(ValueError):
        load_artifacts(tmp_path, "bogus")


def test_missing_model_raises_helpful_error(tmp_path):
    with pytest.raises(ModelNotFoundError, match="train_all"):
        load_artifacts(tmp_path)


def test_feature_dim_mismatch_detected(trained, tmp_path):
    _, enc, res, _, _ = trained
    save_artifacts({"random_forest": res.model, "svm": res.model, "ann": res.model}, enc, "svm", {}, tmp_path)
    meta = json.loads((tmp_path / "model_metadata.json").read_text())
    meta["feature_dim"] = 7
    (tmp_path / "model_metadata.json").write_text(json.dumps(meta))
    with pytest.raises(ModelNotFoundError, match="Re-run training"):
        load_artifacts(tmp_path)


def test_model_selection_uses_validation_and_breaks_ties_by_speed():
    sel = select_best_model({"a": 0.90, "b": 0.903, "c": 0.80}, {"a": 5.0, "b": 9.0, "c": 1.0})
    assert sel["best_model"] == "a" and set(sel["tied_models"]) == {"a", "b"}
    assert select_best_model({"a": 0.9, "b": 0.95}, {"a": 1, "b": 9})["best_model"] == "b"


def test_evaluate_model_reports_all_metrics(trained):
    _, enc, res, X, y = trained
    m = evaluate_model(res.model, X, y, list(enc.classes_), 1.5, {"p": 1})
    for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "train_time_s",
              "inference_ms", "confusion_matrix", "per_class"):
        assert k in m
    assert np.asarray(m["confusion_matrix"]).shape == (5, 5) and m["inference_ms"] > 0
    assert set(m["per_class"]) == set("ABCDE")


def test_full_training_pipeline_writes_loadable_artifacts(synthetic_dataset, tmp_path):
    """Integration: features -> 3 models -> evaluation files -> loadable best model (synthetic data, tmp dir)."""
    X, y_str = synthetic_dataset
    features = tmp_path / "features.npz"
    save_features({"X": X, "y": y_str, "paths": np.asarray([f"{i}.png" for i in range(len(X))]), "report": {}},
                  features)
    results = run_training(features, tmp_path / "models", tmp_path / "results", fast=True, ann_backend="sklearn")
    assert set(results["models"]) == {"random_forest", "svm", "ann"}
    assert results["best_model"] in results["models"]
    loaded = load_evaluation_results(tmp_path / "results" / "metrics.json")
    assert loaded["best_model"] == results["best_model"]
    assert len(results_to_dataframe(loaded)) == 3
    art = load_artifacts(tmp_path / "models")
    assert art.model.predict_proba(X[:2]).shape == (2, 5)
    assert (tmp_path / "results" / "confusion_matrix_svm.png").exists()


def test_results_loading_missing_and_empty(tmp_path):
    with pytest.raises(ResultsNotFoundError):
        load_evaluation_results(tmp_path / "metrics.json")
    (tmp_path / "metrics.json").write_text('{"models": {}}')
    with pytest.raises(ResultsNotFoundError):
        load_evaluation_results(tmp_path / "metrics.json")


# ---------------------------------------------------------------- recognition service
class _Detector:
    def __init__(self, hands): self.hands = hands
    def detect(self, rgb): return self.hands


def test_service_reports_no_hand_without_predicting(trained):
    predictor = trained[0]
    out = RecognitionService(_Detector([]), predictor).recognize(np.zeros((50, 50, 3), np.uint8))
    assert out.prediction.status == STATUS_NO_HAND and out.hands == []


def test_service_end_to_end_with_stub_detector(trained):
    from src.vision.hand_detector import Hand
    predictor = trained[0]
    lm = make_hand(pose=0)
    out = RecognitionService(_Detector([Hand(lm, np.clip(lm[:, :2] / 640, 0, 1), "Right", .9)]),
                             predictor).recognize(np.zeros((480, 640, 3), np.uint8), threshold=0.0)
    assert out.prediction.label == "A" and out.annotated.shape == (480, 640, 3)


def _result(label, conf=0.9, status=STATUS_CONFIRMED):
    from src.models.predict import PredictionResult
    return PredictionResult(label, conf, status)


def test_smoother_ignores_single_frame_flicker():
    s = PredictionSmoother(window=7, agreement=0.7)
    outs = [s.update(_result("A")) for _ in range(5)]
    assert outs[-1][0] == "A"
    assert s.update(_result("B"))[0] == "A"  # one stray frame does not flip the output


def test_smoother_requires_agreement_and_confidence():
    s = PredictionSmoother(window=6, agreement=0.7)
    for lab in "ABABAB":
        out = s.update(_result(lab))
    assert out[0] is None
    s2 = PredictionSmoother()
    for _ in range(8):
        out = s2.update(_result("A", 0.3, STATUS_UNCERTAIN))
    assert out[0] is None


def test_smoother_resets_when_hand_disappears():
    s = PredictionSmoother()
    for _ in range(8):
        s.update(_result("A"))
    assert s.update(_result(None, 0, STATUS_NO_HAND)) == (None, 0.0)
    assert s.update(_result("A"))[0] is None  # needs to re-accumulate


def test_auto_capture_fires_once_per_hold_and_needs_release():
    t = [0.0]
    cap = AutoCapture(hold_seconds=1.0, cooldown_seconds=0.5, clock=lambda: t[0])
    fired = []
    for step in range(40):
        t[0] = step * 0.1
        r = cap.update("A")
        if r: fired.append((round(t[0], 1), r))
    assert fired == [(1.0, "A")]          # held 4 s -> exactly one letter
    cap.update(None); t[0] += 0.6          # hand removed
    cap.update("A"); t[0] += 1.1
    assert cap.update("A") == "A"          # same letter allowed again after release


def test_auto_capture_respects_cooldown_and_letter_change():
    t = [0.0]
    cap = AutoCapture(hold_seconds=0.2, cooldown_seconds=2.0, clock=lambda: t[0])
    cap.update("A"); t[0] = 0.3
    assert cap.update("A") == "A"
    cap.update("B"); t[0] = 0.6
    assert cap.update("B") is None        # still inside cooldown
    t[0] = 2.5
    assert cap.update("B") == "B"
