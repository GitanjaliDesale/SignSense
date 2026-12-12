"""Number mode must be a separate pipeline that can never touch the alphabet model."""
import json

import numpy as np
import pytest

from conftest import make_hand
from src import config
from src.data.dataset_loader import save_features
from src.data.dataset_validation import validate_raw_dataset
from src.data.feature_extraction import build_feature_vector
from src.models.model_loader import load_artifacts
from src.models.registry import MODE_PATHS, model_classes, paths_for
from training.train_all import run_training


def test_number_and_alphabet_paths_never_overlap():
    a, n = paths_for("alphabet"), paths_for("number")
    assert n.models_dir != a.models_dir and a.models_dir in n.models_dir.parents
    assert n.features_file != a.features_file and n.raw_dir != a.raw_dir and n.results_dir != a.results_dir
    assert a.models_dir == config.MODELS_DIR and a.features_file == config.FEATURES_FILE   # alphabet unchanged
    with pytest.raises(ValueError):
        paths_for("emoji")


def test_model_classes_reports_none_when_not_trained(monkeypatch, tmp_path):
    monkeypatch.setitem(MODE_PATHS, "number", MODE_PATHS["number"].__class__("number", tmp_path, tmp_path, tmp_path / "f.npz", tmp_path))
    assert model_classes("number") is None


@pytest.fixture
def digit_features(tmp_path):
    rng = np.random.default_rng(3)
    X, y = [], []
    for cls, name in enumerate("012"):
        for _ in range(40):
            X.append(build_feature_vector([make_hand(pose=cls * 3, rng=rng)]))
            y.append(name)
    path = tmp_path / "processed_numbers" / "features.npz"
    save_features({"X": np.vstack(X), "y": np.asarray(y), "paths": np.asarray([f"{i}.png" for i in range(len(y))]), "report": {}}, path)
    return path


def test_number_training_writes_only_to_its_own_folder_and_builds_reference_poses(digit_features, tmp_path):
    alphabet_dir = tmp_path / "models"
    alphabet_dir.mkdir()
    sentinel = alphabet_dir / "best_model.joblib"
    sentinel.write_bytes(b"existing alphabet model")
    run_training(digit_features, alphabet_dir / "numbers", tmp_path / "results" / "numbers", fast=True,
                 ann_backend="sklearn", expected_classes=config.NUMBER_CLASSES, overwrite=True)
    assert sentinel.read_bytes() == b"existing alphabet model"                 # untouched
    assert (alphabet_dir / "numbers" / "best_model.joblib").exists()
    meta = json.loads((alphabet_dir / "numbers" / "model_metadata.json").read_text())
    assert meta["classes"] == ["0", "1", "2"]                                   # only the digits actually in the data
    assert set(json.loads((alphabet_dir / "numbers" / "reference_poses.json").read_text())) == {"0", "1", "2"}
    assert load_artifacts(alphabet_dir / "numbers").model.predict_proba(np.zeros((1, 149), np.float32)).shape == (1, 3)


def test_training_refuses_to_overwrite_an_existing_model_unless_told(digit_features, tmp_path):
    models = tmp_path / "m"
    run_training(digit_features, models, tmp_path / "r", fast=True, ann_backend="sklearn")
    before = (models / "best_model.joblib").read_bytes()
    with pytest.raises(FileExistsError, match="--overwrite"):
        run_training(digit_features, models, tmp_path / "r", fast=True, ann_backend="sklearn", overwrite=False)
    assert (models / "best_model.joblib").read_bytes() == before


def test_dataset_validation_uses_digit_classes_for_numbers(tmp_path):
    from conftest import png_bytes
    for d in "0123456789"[:7]:
        (tmp_path / d).mkdir()
        (tmp_path / d / "a.png").write_bytes(png_bytes())
    r = validate_raw_dataset(tmp_path, config.NUMBER_CLASSES)
    assert r.missing_classes == ["7", "8", "9"] and not r.extra_classes     # missing digits are reported, not assumed
    assert "A" in validate_raw_dataset(tmp_path).missing_classes            # default (alphabet) behaviour unchanged
