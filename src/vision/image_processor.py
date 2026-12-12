"""Image validation and decoding shared by uploads, snapshots and training."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import IMAGE_EXTENSIONS, MAX_IMAGE_PIXELS, MAX_IMAGE_SIDE, MAX_UPLOAD_MB


class ImageValidationError(ValueError):
    """The supplied file is not a usable image."""


def validate_upload(filename: str, data: bytes) -> None:
    """Raise ImageValidationError with a user-friendly message if unusable."""
    ext = Path(filename or "").suffix.lower()
    if ext not in IMAGE_EXTENSIONS:
        allowed = ", ".join(sorted(e.lstrip(".") for e in IMAGE_EXTENSIONS))
        raise ImageValidationError(f"Unsupported file type '{ext or 'unknown'}'. Please upload: {allowed}.")
    if not data:
        raise ImageValidationError("The file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ImageValidationError(f"The file is larger than {MAX_UPLOAD_MB} MB.")


def resize_max_side(rgb: np.ndarray, max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    """Down-scale so the longest side is at most ``max_side`` (never up-scales)."""
    h, w = rgb.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return rgb
    import cv2

    ratio = max_side / longest
    return cv2.resize(rgb, (max(1, int(w * ratio)), max(1, int(h * ratio))), interpolation=cv2.INTER_AREA)


def decode_image(data: bytes, max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    """Decode bytes into an RGB uint8 array; raises ImageValidationError if corrupt."""
    if not data:
        raise ImageValidationError("The file is empty.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()  # cheap integrity check
        with Image.open(io.BytesIO(data)) as img:
            if img.width * img.height > MAX_IMAGE_PIXELS:
                raise ImageValidationError("The image has too many pixels to process safely.")
            img = ImageOps.exif_transpose(img).convert("RGB")
            rgb = np.asarray(img, dtype=np.uint8)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError("The file could not be read as an image (it may be corrupt).") from exc
    return resize_max_side(rgb, max_side)


def load_image_file(path: Path | str, max_side: int = MAX_IMAGE_SIDE) -> np.ndarray:
    """Read an image from disk as RGB."""
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ImageValidationError(f"Cannot read {path}: {exc}") from exc
    return decode_image(data, max_side)
