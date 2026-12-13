"""Check that a raw dataset folder is usable before any expensive processing.

Expected layout (one sub-folder per class)::

    dataset/raw/A/*.jpg
    dataset/raw/B/*.jpg
    ...
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from src.config import EXPECTED_CLASSES, IMAGE_EXTENSIONS, MIN_SAMPLES_PER_CLASS


class DatasetNotFoundError(FileNotFoundError):
    """The raw dataset folder is missing or contains no class folders."""


@dataclass
class DatasetReport:
    root: Path
    class_counts: Dict[str, int] = field(default_factory=dict)
    missing_classes: List[str] = field(default_factory=list)
    extra_classes: List[str] = field(default_factory=list)
    low_sample_classes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def total_images(self) -> int:
        return sum(self.class_counts.values())

    @property
    def ok(self) -> bool:
        return self.total_images > 0 and not self.low_sample_classes


def list_class_images(root: Path) -> Dict[str, List[Path]]:
    """Map class name -> sorted image paths. Class names are upper-cased."""
    root = Path(root)
    if not root.is_dir():
        raise DatasetNotFoundError(
            f"Dataset folder not found: {root}. See dataset/README.md for download and layout instructions."
        )
    classes: Dict[str, List[Path]] = {}
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        images = sorted(p for p in sub.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if images:
            classes.setdefault(sub.name.strip(), []).extend(images)
    if not classes:
        raise DatasetNotFoundError(
            f"No class folders with images found in {root}. Expected e.g. {root / 'A' / 'img001.jpg'}."
        )
    return classes


def validate_raw_dataset(root: Path, expected_classes=None) -> DatasetReport:
    expected = list(expected_classes) if expected_classes is not None else EXPECTED_CLASSES
    classes = list_class_images(root)
    report = DatasetReport(root=Path(root))
    report.class_counts = {name: len(paths) for name, paths in sorted(classes.items())}
    report.missing_classes = [c for c in expected if c not in classes]
    report.extra_classes = [c for c in classes if c not in expected]
    report.low_sample_classes = [c for c, n in report.class_counts.items() if n < MIN_SAMPLES_PER_CLASS]
    if report.missing_classes:
        report.warnings.append(
            "Classes missing from the dataset (will be unsupported): " + ", ".join(report.missing_classes)
        )
    if report.extra_classes:
        report.warnings.append("Unexpected extra classes present: " + ", ".join(report.extra_classes))
    if report.low_sample_classes:
        report.warnings.append(
            f"Classes with fewer than {MIN_SAMPLES_PER_CLASS} images: " + ", ".join(report.low_sample_classes)
        )
    return report
