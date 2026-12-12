"""Create reference_poses.json for practice mode from an already-extracted feature file.

Reads features only; it never trains or touches a model file.

    python -m training.build_reference_poses                  # alphabet (models/reference_poses.json)
    python -m training.build_reference_poses --domain number  # models/numbers/reference_poses.json
"""
from __future__ import annotations

import argparse
import sys

from src.config import MODE_ALPHABET, MODE_NUMBER
from src.data.dataset_loader import FeaturesNotFoundError, load_features
from src.models.registry import paths_for
from src.practice.reference import build_reference_poses, save_reference_poses


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=[MODE_ALPHABET, MODE_NUMBER], default=MODE_ALPHABET)
    args = parser.parse_args(argv)
    paths = paths_for(args.domain)
    try:
        data = load_features(paths.features_file)
    except FeaturesNotFoundError as exc:
        print(exc)
        return 1
    poses = build_reference_poses(data["X"], data["y"])
    out = save_reference_poses(poses, paths.models_dir)
    print(f"Saved {len(poses)} reference poses to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
