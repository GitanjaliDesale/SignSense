"""Inspect an image dataset BEFORE training: folders, labels, counts, unreadable files, and how
often MediaPipe finds a hand in a random sample.

    python -m training.inspect_dataset --domain number
    python -m training.inspect_dataset --path "C:\\data\\my_numbers" --sample 20
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from src.config import MODE_ALPHABET, MODE_NUMBER, NUMBER_CLASSES
from src.data.dataset_validation import DatasetNotFoundError, list_class_images, validate_raw_dataset
from src.models.registry import paths_for
from src.vision.image_processor import ImageValidationError, load_image_file


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=[MODE_ALPHABET, MODE_NUMBER], default=MODE_NUMBER)
    parser.add_argument("--path", type=Path, help="dataset folder (default: the domain's raw folder)")
    parser.add_argument("--sample", type=int, default=10, help="images per class to test for hand detection")
    args = parser.parse_args(argv)
    root = args.path or paths_for(args.domain).raw_dir
    expected = NUMBER_CLASSES if args.domain == MODE_NUMBER else None
    try:
        report = validate_raw_dataset(root, expected)
        classes = list_class_images(root)
    except DatasetNotFoundError as exc:
        print(exc)
        return 1
    print(f"Dataset folder: {root}\nTotal images: {report.total_images}\n\nClass  Images")
    for name, count in report.class_counts.items():
        print(f"  {name:<6}{count}")
    print("\nMissing classes :", report.missing_classes or "none")
    print("Extra classes   :", report.extra_classes or "none")
    print("Low-sample      :", report.low_sample_classes or "none")
    for w in report.warnings:
        print("WARNING:", w)

    try:
        from src.vision.hand_detector import HandDetector
        detector = HandDetector(mode="image")
    except Exception as exc:
        print(f"\nHand-detection check skipped: {exc}")
        return 0
    rng, unreadable = random.Random(0), 0
    print(f"\nHand detection on up to {args.sample} random images per class:")
    for name, files in classes.items():
        picked, found = rng.sample(files, min(args.sample, len(files))), 0
        for f in picked:
            try:
                found += bool(detector.detect(load_image_file(f)))
            except ImageValidationError:
                unreadable += 1
        print(f"  {name:<6}{found}/{len(picked)} hands found")
    print(f"Unreadable images in sample: {unreadable}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
