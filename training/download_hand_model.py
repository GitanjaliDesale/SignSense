"""Download MediaPipe's hand_landmarker.task into models/.

Usage:  python -m training.download_hand_model
"""
from __future__ import annotations

import sys
import urllib.request

from src.config import HAND_MODEL_PATH, HAND_MODEL_URL


def main() -> int:
    if HAND_MODEL_PATH.exists():
        print(f"Already present: {HAND_MODEL_PATH} ({HAND_MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
        return 0
    HAND_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {HAND_MODEL_URL}")
    try:
        urllib.request.urlretrieve(HAND_MODEL_URL, HAND_MODEL_PATH)
    except Exception as exc:
        HAND_MODEL_PATH.unlink(missing_ok=True)
        print(f"Download failed: {exc}\nDownload the file manually from the URL above and save it as\n"
              f"{HAND_MODEL_PATH}")
        return 1
    print(f"Saved {HAND_MODEL_PATH} ({HAND_MODEL_PATH.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
