import numpy as np

from conftest import make_hand
from src.data.feature_extraction import FEATURE_DIM, PER_HAND_DIM, build_feature_vector


def test_feature_vector_dimension(synthetic_hand):
    vec = build_feature_vector([synthetic_hand])
    assert vec.shape == (FEATURE_DIM,) and vec.dtype == np.float32
    assert FEATURE_DIM == 149


def test_no_hand_returns_none():
    assert build_feature_vector([]) is None


def test_invalid_shapes_and_nan_are_ignored(synthetic_hand):
    bad = np.full((21, 3), np.nan)
    assert build_feature_vector([bad]) is None
    assert build_feature_vector([np.zeros((5, 3))]) is None
    assert build_feature_vector([np.zeros((21, 3))]) is None  # degenerate: all points identical
    assert build_feature_vector([bad, synthetic_hand]) is not None


def test_translation_and_scale_invariance(synthetic_hand):
    a = build_feature_vector([make_hand(offset=(100, 100))])
    b = build_feature_vector([make_hand(offset=(500, 250), scale=2.5)])
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_single_hand_sets_presence_flags(synthetic_hand):
    vec = build_feature_vector([synthetic_hand])
    flags = vec[2 * PER_HAND_DIM:2 * PER_HAND_DIM + 2]
    assert list(flags) == [1.0, 0.0]
    assert not vec[PER_HAND_DIM:2 * PER_HAND_DIM].any()


def test_two_hands_order_independent_of_input_order():
    left, right = make_hand(pose=1, offset=(100, 300)), make_hand(pose=5, offset=(500, 320))
    v1 = build_feature_vector([left, right])
    v2 = build_feature_vector([right, left])
    np.testing.assert_allclose(v1, v2)
    assert list(v1[2 * PER_HAND_DIM:2 * PER_HAND_DIM + 2]) == [1.0, 1.0]


def test_more_than_two_hands_are_truncated():
    hands = [make_hand(offset=(x, 300)) for x in (100, 300, 500)]
    assert build_feature_vector(hands).shape == (FEATURE_DIM,)
