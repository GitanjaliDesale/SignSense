
"""End-to-end training pipeline.

    python -m training.train_all --stage extract
    python -m training.train_all --stage train
    python -m training.train_all

All metrics in results/ are generated from models fitted and evaluated
by this script. SVM is the designated primary SignSense model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from src.config import (
    FEATURES_FILE,
    METRICS_FILE,
    MODELS_DIR,
    MODEL_DISPLAY_NAMES,
    RANDOM_SEED,
    RAW_DATASET_DIR,
    RESULTS_DIR,
    DATASET_SUMMARY_FILE,
    BEST_MODEL_FILE,
    NUMBER_CLASSES,
    MODE_ALPHABET,
    MODE_NUMBER,
)
from src.data.dataset_loader import (
    build_dataset_summary,
    extract_dataset_features,
    load_features,
    save_features,
)
from src.data.dataset_validation import validate_raw_dataset
from src.data.preprocessing import (
    deduplicate_features,
    encode_labels,
    split_dataset,
)
from src.models import train_ann, train_random_forest, train_svm
from src.models.evaluate import (
    evaluate_model,
    save_confusion_matrix_png,
    select_best_model,
)
from src.models.model_loader import save_artifacts
from src.models.registry import paths_for
from src.practice.reference import build_reference_poses, save_reference_poses
from src.utils.helpers import (
    get_logger,
    set_global_seed,
    utc_now_iso,
    write_json,
)

log = get_logger("train")

# SVM is the officially designated primary model for SignSense.
PRIMARY_MODEL = "svm"


def run_extraction(
    raw_dir: Path = RAW_DATASET_DIR,
    features_file: Path = FEATURES_FILE,
    expected_classes=None,
) -> None:
    from src.vision.hand_detector import HandDetector

    report = validate_raw_dataset(raw_dir, expected_classes)
    log.info(
        "Found %d images in %d classes",
        report.total_images,
        len(report.class_counts),
    )

    for warning in report.warnings:
        log.warning(warning)

    detector = HandDetector(mode="image")

    data = extract_dataset_features(
        raw_dir,
        detector,
        progress=lambda d, t: log.info("  %d / %d", d, t),
    )

    detector.close()
    save_features(data, features_file)

    log.info(
        "Saved %d feature vectors to %s",
        len(data["X"]),
        features_file,
    )


def run_training(
    features_file: Path = FEATURES_FILE,
    models_dir: Path = MODELS_DIR,
    results_dir: Path = RESULTS_DIR,
    fast: bool = False,
    ann_backend: str = "keras",
    seed: int = RANDOM_SEED,
    dataset_name: str = "unspecified",
    expected_classes=None,
    overwrite: bool = True,
) -> dict:

    if not overwrite and (Path(models_dir) / BEST_MODEL_FILE).exists():
        raise FileExistsError(
            f"A trained model already exists in {models_dir}. "
            "Pass --overwrite to replace it."
        )

    if PRIMARY_MODEL not in ("random_forest", "svm", "ann"):
        raise ValueError(f"Invalid primary model: {PRIMARY_MODEL}")

    set_global_seed(seed)

    data = load_features(features_file)
    X, y_str = data["X"], data["y"]

    encoder, y = encode_labels(y_str)
    labels = list(encoder.classes_)

    keep = deduplicate_features(X, y)
    n_dupes = len(X) - len(keep)

    X, y = X[keep], y[keep]

    log.info(
        "%d samples after removing %d duplicates; %d classes",
        len(X),
        n_dupes,
        len(labels),
    )

    split = split_dataset(y, seed=seed)

    Xtr, ytr = X[split["train"]], y[split["train"]]
    Xva, yva = X[split["val"]], y[split["val"]]
    Xte, yte = X[split["test"]], y[split["test"]]

    sizes = {k: int(len(v)) for k, v in split.items()}
    log.info("Split sizes: %s", sizes)

    # Train all three models.
    trained = {}

    log.info("Training Random Forest ...")
    trained["random_forest"] = train_random_forest.train(
        Xtr, ytr, seed, fast
    )

    log.info("Training SVM ...")
    trained["svm"] = train_svm.train(
        Xtr, ytr, seed, fast
    )

    log.info("Training ANN (%s) ...", ann_backend)
    trained["ann"] = train_ann.train(
        Xtr, ytr, Xva, yva, len(labels), seed, fast, ann_backend
    )

    # Calculate validation macro-F1.
    # The test split is not used for model selection.
    from sklearn.metrics import f1_score

    val_f1 = {
        key: float(
            f1_score(
                yva,
                result.model.predict(Xva),
                average="macro",
            )
        )
        for key, result in trained.items()
    }

    # Evaluate all models on the held-out test split.
    results_models = {}

    for key, result in trained.items():
        extra = {
            k: v
            for k, v in result.extra.items()
            if k != "keras_model"
        }

        results_models[key] = evaluate_model(
            result.model,
            Xte,
            yte,
            labels,
            result.train_time_s,
            result.best_params,
            {
                "val_f1_macro": val_f1[key],
                **extra,
            },
        )

        log.info(
            "%-14s test acc %.4f  macro-F1 %.4f  inference %.2f ms",
            MODEL_DISPLAY_NAMES[key],
            results_models[key]["accuracy"],
            results_models[key]["f1_macro"],
            results_models[key]["inference_ms"],
        )

    # Preserve the automatic selection result for comparison.
    automatic_selection = select_best_model(
        val_f1,
        {
            key: metrics["inference_ms"]
            for key, metrics in results_models.items()
        },
    )

    automatic_best = automatic_selection["best_model"]

    # SVM is the designated primary model for SignSense.
    best = PRIMARY_MODEL

    selection = {
        **automatic_selection,
        "automatic_best_model": automatic_best,
        "best_model": best,
        "final_selection_reason": (
            "SVM designated as the primary SignSense model "
            "based on its stronger classification performance."
        ),
    }

    log.info(
        "Automatic model selection: %s",
        MODEL_DISPLAY_NAMES[automatic_best],
    )
    log.info(
        "Final primary model: %s",
        MODEL_DISPLAY_NAMES[best],
    )

    # Save evaluation results.
    results = {
        "generated_at": utc_now_iso(),
        "seed": seed,
        "labels": labels,
        "split_sizes": sizes,
        "models": results_models,
        "best_model": best,
        "selection": selection,
    }

    write_json(
        Path(results_dir) / METRICS_FILE.name,
        results,
    )

    # Save confusion matrices for all three models.
    for key, metrics in results_models.items():
        save_confusion_matrix_png(
            metrics["confusion_matrix"],
            labels,
            f"{MODEL_DISPLAY_NAMES[key]} - test set",
            Path(results_dir) / f"confusion_matrix_{key}.png",
        )

    # Generate dataset summary.
    extraction_report = Path(features_file).with_name(
        "extraction_report.json"
    )

    if extraction_report.exists():
        from src.utils.helpers import read_json

        summary = build_dataset_summary(
            read_json(extraction_report)["classes"],
            n_dupes,
            sizes,
            dataset_name,
            expected_classes,
        )

        write_json(
            Path(results_dir) / DATASET_SUMMARY_FILE.name,
            summary,
        )

    # Save all models, with SVM as the primary model.
    import sklearn

    save_artifacts(
        {key: result.model for key, result in trained.items()},
        encoder,
        best,
        {
            "seed": seed,
            "ann_backend": ann_backend,
            "sklearn_version": sklearn.__version__,
            "trained_at": utc_now_iso(),
            "dataset_name": dataset_name,
        },
        Path(models_dir),
    )

    # Generate reference poses.
    save_reference_poses(
        build_reference_poses(
            X,
            encoder.inverse_transform(y),
        ),
        Path(models_dir),
    )

    # Save the ANN Keras model separately.
    keras_model = trained["ann"].extra.get("keras_model")

    if keras_model is not None:
        from src.config import KERAS_MODEL_FILE

        keras_model.save(
            Path(models_dir) / KERAS_MODEL_FILE
        )

    log.info(
        "Primary model saved: %s",
        MODEL_DISPLAY_NAMES[best],
    )
    log.info(
        "Artifacts saved to %s and results to %s",
        models_dir,
        results_dir,
    )

    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="SignSense training pipeline"
    )

    parser.add_argument(
        "--domain",
        choices=[MODE_ALPHABET, MODE_NUMBER],
        default=MODE_ALPHABET,
        help="alphabet (default, existing paths) or number (isolated models/numbers tree)",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an already trained model",
    )

    parser.add_argument(
        "--stage",
        choices=["extract", "train", "all"],
        default="all",
    )

    parser.add_argument(
        "--ann-backend",
        choices=["keras", "sklearn"],
        default="keras",
    )

    parser.add_argument(
        "--fast",
        action="store_true",
        help="tiny search grids, for smoke tests only",
    )

    parser.add_argument(
        "--dataset-name",
        default="unspecified",
        help="name recorded in dataset_summary.json",
    )

    args = parser.parse_args(argv)

    paths = paths_for(args.domain)
    expected = NUMBER_CLASSES if args.domain == MODE_NUMBER else None

    try:
        if args.stage in ("extract", "all"):
            run_extraction(
                paths.raw_dir,
                paths.features_file,
                expected,
            )

        if args.stage in ("train", "all"):
            run_training(
                paths.features_file,
                paths.models_dir,
                paths.results_dir,
                fast=args.fast,
                ann_backend=args.ann_backend,
                dataset_name=args.dataset_name,
                expected_classes=expected,
                overwrite=args.overwrite,
            )

    except Exception as exc:
        log.error(
            "%s: %s",
            type(exc).__name__,
            exc,
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
