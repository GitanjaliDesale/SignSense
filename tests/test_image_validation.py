import pytest

from src.vision.image_processor import ImageValidationError, decode_image, resize_max_side, validate_upload
from conftest import png_bytes
import numpy as np


def test_valid_png_decodes_to_rgb(valid_png):
    validate_upload("hand.png", valid_png)
    rgb = decode_image(valid_png)
    assert rgb.shape == (48, 64, 3) and rgb.dtype == np.uint8


@pytest.mark.parametrize("name", ["hand.gif", "hand.txt", "hand", "hand.pdf"])
def test_unsupported_extension_rejected(name, valid_png):
    with pytest.raises(ImageValidationError, match="Unsupported"):
        validate_upload(name, valid_png)


def test_empty_file_rejected():
    with pytest.raises(ImageValidationError):
        validate_upload("a.jpg", b"")
    with pytest.raises(ImageValidationError):
        decode_image(b"")


def test_corrupt_image_rejected():
    with pytest.raises(ImageValidationError, match="corrupt|could not"):
        decode_image(b"this is definitely not an image")


def test_truncated_png_rejected(valid_png):
    with pytest.raises(ImageValidationError):
        decode_image(valid_png[:30])


def test_oversized_upload_rejected(monkeypatch):
    monkeypatch.setattr("src.vision.image_processor.MAX_UPLOAD_MB", 0)
    with pytest.raises(ImageValidationError, match="larger"):
        validate_upload("a.png", b"x" * 10)


def test_large_image_is_downscaled_not_upscaled():
    big = np.zeros((2000, 1000, 3), np.uint8)
    out = resize_max_side(big, 500)
    assert max(out.shape[:2]) == 500
    small = np.zeros((10, 10, 3), np.uint8)
    assert resize_max_side(small, 500).shape == (10, 10, 3)
