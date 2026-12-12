
"""Central configuration for SignSense.

All paths are derived from the repository root, so the project works on
Windows, macOS and Linux without any hard-coded absolute paths.
"""

from __future__ import annotations

import os as _os

from pathlib import Path
from string import ascii_uppercase


# ---------------------------------------------------------------------
# Application
# ---------------------------------------------------------------------

APP_NAME = "SignSense"
APP_TAGLINE = "Indian Sign Language alphabet recognition"


# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT_DIR / "dataset"
RAW_DATASET_DIR = DATASET_DIR / "raw"
PROCESSED_DIR = DATASET_DIR / "processed"

FEATURES_FILE = PROCESSED_DIR / "features.npz"
EXTRACTION_REPORT_FILE = PROCESSED_DIR / "extraction_report.json"

MODELS_DIR = ROOT_DIR / "models"
RESULTS_DIR = ROOT_DIR / "results"

METRICS_FILE = RESULTS_DIR / "metrics.json"
DATASET_SUMMARY_FILE = RESULTS_DIR / "dataset_summary.json"

ASSETS_DIR = ROOT_DIR / "assets"

DATA_DIR = ROOT_DIR / "data"

CSS_DIR = ASSETS_DIR / "css"
JS_DIR = ASSETS_DIR / "js"
HTML_DIR = ASSETS_DIR / "html"

DATABASE_URL = _os.environ.get(
    "SIGNSENSE_DATABASE_URL",
    f"sqlite:///{(DATA_DIR / 'signsense.db').as_posix()}",
)


# ---------------------------------------------------------------------
# Hand detection model
# ---------------------------------------------------------------------

HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"

HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

NUM_HANDS = 2
NUM_LANDMARKS = 21
MIN_DETECTION_CONFIDENCE = 0.5


# ---------------------------------------------------------------------
# Alphabet dataset
# ---------------------------------------------------------------------

EXPECTED_CLASSES = list(ascii_uppercase)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

MIN_SAMPLES_PER_CLASS = 30
MIN_DETECTION_RATE = 0.5

MAX_UPLOAD_MB = 8
MAX_IMAGE_SIDE = 1280
MAX_IMAGE_PIXELS = 50_000_000


# ---------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------

RANDOM_SEED = 42

TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15

CV_FOLDS = 3

MODEL_KEYS = ("random_forest", "svm", "ann")

MODEL_DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "svm": "SVM",
    "ann": "ANN (MLP)",
}

MODEL_FILES = {
    "random_forest": "random_forest.joblib",
    "svm": "svm.joblib",
    "ann": "ann.joblib",
}

BEST_MODEL_FILE = "best_model.joblib"
LABEL_ENCODER_FILE = "label_encoder.joblib"
FEATURE_CONFIG_FILE = "feature_config.json"
METADATA_FILE = "model_metadata.json"
KERAS_MODEL_FILE = "ann.keras"


# ---------------------------------------------------------------------
# Live recognition
# ---------------------------------------------------------------------

CONFIDENCE_THRESHOLD = 0.60
SMOOTHING_WINDOW = 7
SMOOTHING_AGREEMENT = 0.70

AUTO_CAPTURE_HOLD_SECONDS = 1.2
AUTO_CAPTURE_COOLDOWN_SECONDS = 1.0


# ---------------------------------------------------------------------
# Number recognition mode
# ---------------------------------------------------------------------

NUMBER_CLASSES = [
    "0", "1", "2", "3", "4",
    "5", "6", "7", "8", "9a", "9b",
]

RAW_NUMBERS_DIR = DATASET_DIR / "raw_numbers"
PROCESSED_NUMBERS_DIR = DATASET_DIR / "processed_numbers"

FEATURES_NUMBERS_FILE = PROCESSED_NUMBERS_DIR / "features.npz"

NUMBERS_MODELS_DIR = MODELS_DIR / "numbers"
NUMBERS_RESULTS_DIR = RESULTS_DIR / "numbers"

REFERENCE_POSES_FILE = "reference_poses.json"


# ---------------------------------------------------------------------
# Recognition modes
# ---------------------------------------------------------------------

MODE_ALPHABET = "alphabet"
MODE_NUMBER = "number"

MODES = (MODE_ALPHABET, MODE_NUMBER)

MODE_LABELS = {
    MODE_ALPHABET: "Alphabet Mode",
    MODE_NUMBER: "Number Mode",
}


# ---------------------------------------------------------------------
# Authentication
# ---------------------------------------------------------------------

PASSWORD_MIN_LENGTH = 8
PASSWORD_MAX_BYTES = 72

USERNAME_PATTERN = r"^[A-Za-z0-9_.-]{3,30}$"

MAX_FAILED_LOGINS = 5
LOCKOUT_MINUTES = 5

REMEMBER_ME_DAYS = 30
REMEMBER_COOKIE = "signsense_remember"


# ---------------------------------------------------------------------
# User settings
# ---------------------------------------------------------------------

LANGUAGES = {
    "English (India)": "en-IN",
    "English (US)": "en-US",
    "English (UK)": "en-GB",
    "Hindi": "hi-IN",
    "Marathi": "mr-IN",
}

DEFAULT_SETTINGS = {
    "language": "English (India)",
    "speech_enabled": True,
    "speech_rate": 0.9,
    "default_mode": MODE_ALPHABET,
    "practice_questions": 10,
    "practice_show_reference": True,
    "save_history": True,
    "theme": "light",
}

PRACTICE_QUESTION_CHOICES = (5, 10, 15, 20)

THEMES = ("light", "dark")
