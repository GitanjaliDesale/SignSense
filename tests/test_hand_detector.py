from types import SimpleNamespace

import numpy as np
import pytest

from src.vision.hand_detector import Hand, HandDetector, HandModelMissingError, _convert_result, draw_hands


def _fake_result(n_hands):
    pts = [SimpleNamespace(x=0.1 + 0.03 * i, y=0.2 + 0.02 * i, z=0.0) for i in range(21)]
    cat = SimpleNamespace(category_name="Right", score=0.97)
    return SimpleNamespace(hand_landmarks=[pts] * n_hands, handedness=[[cat]] * n_hands)


def test_missing_model_file_raises_clear_error(tmp_path):
    with pytest.raises(HandModelMissingError) as exc:
        HandDetector(model_path=tmp_path / "nope.task")
    assert "download_hand_model" in str(exc.value)


def test_convert_result_scales_coordinates():
    hands = _convert_result(_fake_result(1), width=200, height=100)
    assert len(hands) == 1 and hands[0].landmarks.shape == (21, 3)
    assert hands[0].landmarks[0, 0] == pytest.approx(0.1 * 200)
    assert hands[0].landmarks[0, 1] == pytest.approx(0.2 * 100)
    assert hands[0].handedness == "Right"


def test_convert_result_no_hands():
    empty = SimpleNamespace(hand_landmarks=[], handedness=[])
    assert _convert_result(empty, 100, 100) == []


def test_draw_hands_changes_pixels_and_keeps_shape():
    pytest.importorskip("cv2")
    img = np.full((120, 160, 3), 255, np.uint8)
    hand = _convert_result(_fake_result(1), 160, 120)[0]
    out = draw_hands(img, [hand])
    assert out.shape == img.shape and (out != img).any() and (img == 255).all()
