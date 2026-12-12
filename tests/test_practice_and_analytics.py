import random
import xml.dom.minidom
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from conftest import make_hand
from src.analytics import analytics_service as an
from src.data.feature_extraction import FEATURE_DIM, build_feature_vector
from src.practice import practice_logic as logic
from src.practice.reference import build_reference_poses, load_reference_poses, pose_to_svg, save_reference_poses


# ---------------------------------------------------------------- practice logic
def test_queue_has_requested_length_and_uses_every_class_before_repeating():
    q = logic.build_question_queue(list("ABCDE"), 5, random.Random(1))
    assert len(q) == 5 and set(q) == set("ABCDE")


def test_queue_longer_than_pool_has_no_immediate_repeat():
    q = logic.build_question_queue(list("AB"), 10, random.Random(2))
    assert len(q) == 10 and all(a != b for a, b in zip(q, q[1:]))


def test_queue_needs_classes():
    with pytest.raises(ValueError):
        logic.build_question_queue([], 5)


def test_evaluation_uses_actual_prediction_only():
    ok = logic.evaluate_attempt("B", "B", 0.9)
    bad = logic.evaluate_attempt("B", "C", 0.8)
    none = logic.evaluate_attempt("B", None, 0.0)
    assert ok.correct and not bad.correct and not none.correct
    assert "C" in bad.message and none.predicted is None


def test_summary():
    attempts = [logic.evaluate_attempt("A", "A", .9), logic.evaluate_attempt("B", "C", .9)]
    assert logic.summarise(attempts) == {"attempted": 2, "correct": 1, "accuracy": 0.5}
    assert logic.summarise([])["accuracy"] == 0.0


# ---------------------------------------------------------------- reference poses
@pytest.fixture
def poses(synthetic_dataset):
    X, y = synthetic_dataset
    return build_reference_poses(X, y), X, y


def test_reference_pose_is_a_real_training_sample_per_class(poses):
    p, X, y = poses
    assert set(p) == set("ABCDE") and all(len(v) == FEATURE_DIM for v in p.values())
    for label, vec in p.items():
        members = X[y == label]
        assert np.min(np.abs(members - np.asarray(vec, dtype=np.float32)).max(axis=1)) < 1e-4   # a member, not an average


def test_reference_poses_roundtrip_and_ignore_wrong_size(poses, tmp_path):
    p, _, _ = poses
    save_reference_poses(p, tmp_path)
    assert load_reference_poses(tmp_path).keys() == p.keys()
    assert load_reference_poses(tmp_path / "missing") == {}
    save_reference_poses({"Z": [1, 2, 3]}, tmp_path)
    assert load_reference_poses(tmp_path) == {}


def test_pose_svg_is_valid_for_one_and_two_hands(poses):
    p, _, _ = poses
    svg = pose_to_svg(p["A"])
    xml.dom.minidom.parseString(svg)
    assert svg.count("<circle") == 21 and svg.count("<line") == 21
    two = build_feature_vector([make_hand(pose=1, offset=(100, 300)), make_hand(pose=4, offset=(500, 300))])
    assert pose_to_svg(list(two)).count("<circle") == 42
    assert pose_to_svg([1, 2]) is None and pose_to_svg([0.0] * FEATURE_DIM) is None


# ---------------------------------------------------------------- analytics (real frames in, no fabricated data)
def _frames():
    now = datetime(2026, 12, 10, 12)
    rec = pd.DataFrame({"mode": ["alphabet", "alphabet", "number", "alphabet"], "label": ["A", "A", "3", "B"],
                        "confidence": [.9, .8, .7, .95], "source": ["live"] * 4,
                        "created_at": [now - timedelta(days=d) for d in (0, 0, 1, 40)]})
    prac = pd.DataFrame({"session_id": [1] * 4, "mode": ["alphabet"] * 4, "target": ["A", "A", "B", "B"],
                         "predicted": ["A", "C", "B", "B"], "confidence": [.9, .5, .8, .9],
                         "correct": [True, False, True, True], "created_at": [now - timedelta(days=d) for d in (0, 0, 1, 1)]})
    return rec, prac


def test_summary_and_empty_inputs():
    rec, prac = _frames()
    s = an.summary(rec, prac)
    assert s["total_recognitions"] == 4 and s["practice_attempts"] == 4 and s["correct_attempts"] == 3
    assert s["practice_accuracy"] == 0.75 and list(s["top_signs"].index)[0] == "A"
    empty = an.summary(rec.iloc[0:0], prac.iloc[0:0])
    assert empty["total_recognitions"] == 0 and empty["practice_accuracy"] is None


def test_series_builders():
    rec, prac = _frames()
    assert an.activity_over_time(rec)["count"].sum() == 4
    trend = an.accuracy_trend(prac)
    assert list(trend["attempts"]) == [2, 2] and list(trend["accuracy"]) == [100.0, 50.0]
    assert dict(zip(an.mode_split(rec)["mode"], an.mode_split(rec)["count"])) == {"alphabet": 3, "number": 1}
    weakest = an.practice_by_sign(prac).iloc[0]
    assert weakest["target"] == "A" and weakest["accuracy"] == 50.0
    assert an.recent_activity(rec).iloc[0]["sign"] in ("A", "3")
    for fn in (an.activity_over_time, an.mode_split, an.sign_frequency, an.recent_activity):
        assert fn(rec.iloc[0:0]).empty
    assert an.accuracy_trend(prac.iloc[0:0]).empty and an.practice_by_sign(prac.iloc[0:0]).empty


def test_period_filters():
    now = datetime(2026, 12, 10)
    assert an.period_start(7, now) == now - timedelta(days=7) and an.period_start(None, now) is None
    assert set(an.PERIODS) == {"Last 7 days", "Last 30 days", "All time"}
