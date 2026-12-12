"""Cached heavy resources (models, MediaPipe) and per-session state, per recognition mode."""
from __future__ import annotations

from typing import Optional, Tuple

import streamlit as st

from src.models.model_loader import ModelNotFoundError, load_artifacts
from src.models.predict import Predictor
from src.models.registry import paths_for
from src.services.recognition_service import RecognitionService
from src.services.sentence_service import SentenceBuilder
from src.vision.hand_detector import HandDetector, HandModelMissingError


@st.cache_resource(show_spinner="Loading trained model...")
def _load_predictor(mode: str) -> Tuple[Predictor, dict]:
    art = load_artifacts(
    paths_for(mode).models_dir,
    model_key="svm" if mode == "alphabet" else None
    )
    return Predictor(art.model, art.label_encoder), art.metadata


@st.cache_resource(show_spinner="Starting hand tracking...")
def _image_service(mode: str) -> RecognitionService:
    predictor, _ = _load_predictor(mode)
    return RecognitionService(HandDetector(mode="image"), predictor)


def get_predictor(mode: str = "alphabet") -> Tuple[Optional[Predictor], dict, Optional[str]]:
    """(predictor, metadata, error_message). Never raises for setup problems."""
    try:
        predictor, meta = _load_predictor(mode)
        return predictor, meta, None
    except ModelNotFoundError as exc:
        return None, {}, str(exc)


def get_image_service(mode: str = "alphabet") -> Tuple[Optional[RecognitionService], Optional[str]]:
    try:
        return _image_service(mode), None
    except (ModelNotFoundError, HandModelMissingError) as exc:
        return None, str(exc)


def get_builder() -> SentenceBuilder:
    if "builder" not in st.session_state:
        st.session_state["builder"] = SentenceBuilder()
    return st.session_state["builder"]


def setup_commands(mode: str) -> list[str]:
    if mode == "number":
        return ["python -m training.inspect_dataset --domain number",
                "python -m training.train_all --domain number --dataset-name \"YOUR NUMBER DATASET\""]
    return ["python -m training.download_hand_model", "python -m training.train_all"]
