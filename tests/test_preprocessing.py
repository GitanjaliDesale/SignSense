import numpy as np
import pytest

from conftest import make_hand, png_bytes
from src.data.dataset_loader import (FeaturesNotFoundError, build_dataset_summary, extract_dataset_features,
                                     load_features, save_features)
from src.data.dataset_validation import DatasetNotFoundError, validate_raw_dataset
from src.data.feature_extraction import FEATURE_DIM
from src.data.preprocessing import deduplicate_features, encode_labels, split_dataset
from src.vision.hand_detector import Hand


class StubDetector:
    """Returns one hand for images with a non-white top-left pixel, else none."""
    def detect(self, rgb):
        if rgb[0, 0].sum() == 765:
            return []
        lm = make_hand()
        return [Hand(lm, lm[:, :2] / 640, "Right", 0.9)]


def _make_dataset(root, classes=("A", "B"), per_class=4, blank=0):
    for c in classes:
        (root / c).mkdir(parents=True)
        for i in range(per_class):
            (root / c / f"{i}.png").write_bytes(png_bytes(colour=(10 * i, 50, 50)))
        for i in range(blank):
            (root / c / f"blank{i}.png").write_bytes(png_bytes(colour=(255, 255, 255)))


def test_missing_dataset_raises_helpful_error(tmp_path):
    with pytest.raises(DatasetNotFoundError, match="README"):
        validate_raw_dataset(tmp_path / "nothing")


def test_empty_dataset_folder_raises(tmp_path):
    (tmp_path / "raw").mkdir()
    with pytest.raises(DatasetNotFoundError):
        validate_raw_dataset(tmp_path / "raw")


def test_valid_dataset_is_counted_and_missing_classes_reported(tmp_path):
    _make_dataset(tmp_path / "raw")
    rep = validate_raw_dataset(tmp_path / "raw")
    assert rep.class_counts == {"A": 4, "B": 4} and rep.total_images == 8
    assert "C" in rep.missing_classes and "A" not in rep.missing_classes
    assert rep.low_sample_classes == ["A", "B"]  # below MIN_SAMPLES_PER_CLASS


def test_extraction_handles_no_hand_images(tmp_path):
    _make_dataset(tmp_path / "raw", per_class=3, blank=2)
    data = extract_dataset_features(tmp_path / "raw", StubDetector())
    assert data["X"].shape == (6, FEATURE_DIM)
    assert data["report"]["A"] == {"images": 5, "extracted": 3, "no_hand": 2, "unreadable": 0}


def test_extraction_counts_unreadable_files(tmp_path):
    _make_dataset(tmp_path / "raw", per_class=2)
    (tmp_path / "raw" / "A" / "bad.jpg").write_bytes(b"garbage")
    data = extract_dataset_features(tmp_path / "raw", StubDetector())
    assert data["report"]["A"]["unreadable"] == 1


def test_features_roundtrip_and_missing_file(tmp_path):
    _make_dataset(tmp_path / "raw")
    data = extract_dataset_features(tmp_path / "raw", StubDetector())
    save_features(data, tmp_path / "p" / "features.npz")
    loaded = load_features(tmp_path / "p" / "features.npz")
    np.testing.assert_array_equal(loaded["X"], data["X"])
    with pytest.raises(FeaturesNotFoundError):
        load_features(tmp_path / "missing.npz")


def test_summary_flags_low_detection_and_missing(tmp_path):
    report = {"A": {"images": 100, "extracted": 90, "no_hand": 10, "unreadable": 0},
              "B": {"images": 100, "extracted": 40, "no_hand": 60, "unreadable": 0}}
    s = build_dataset_summary(report, 0, {"train": 1})
    assert "B" in s["flagged_classes"] and "A" not in s["flagged_classes"]
    assert "C" in s["missing_classes"] and s["total_usable_samples"] == 130


def test_label_encoding_roundtrip():
    enc, y = encode_labels(["B", "A", "B", "C"])
    assert list(enc.classes_) == ["A", "B", "C"]
    assert list(enc.inverse_transform(y)) == ["B", "A", "B", "C"]


def test_deduplicate_features():
    X = np.array([[1, 2], [1, 2], [3, 4], [1, 2]], dtype=np.float32)
    y = np.array([0, 0, 1, 1])
    keep = deduplicate_features(X, y)
    assert list(keep) == [0, 2, 3]  # same vector with a different label is kept


def test_split_is_stratified_disjoint_and_reproducible():
    y = np.repeat(np.arange(5), 40)
    a, b = split_dataset(y, seed=1), split_dataset(y, seed=1)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    all_idx = np.concatenate([a["train"], a["val"], a["test"]])
    assert len(set(all_idx)) == len(y) == len(all_idx)
    for k in a:  # stratified: every class appears, with counts within 1 of each other
        counts = np.bincount(y[a[k]], minlength=5)
        assert counts.min() > 0 and counts.max() - counts.min() <= 1
    assert len(a["test"]) == 30 and abs(len(a["val"]) - 30) <= 1


def test_split_with_groups_keeps_groups_together():
    y = np.repeat(np.arange(3), 40)
    groups = np.repeat(np.arange(30), 4)
    s = split_dataset(y, groups=groups)
    sets = {k: set(groups[v]) for k, v in s.items()}
    assert not (sets["train"] & sets["test"]) and not (sets["train"] & sets["val"]) and not (sets["val"] & sets["test"])


def test_split_rejects_tiny_class():
    with pytest.raises(ValueError, match="at least 3"):
        split_dataset(np.array([0, 0, 0, 0, 1]))
