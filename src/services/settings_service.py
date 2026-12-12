"""Per-user settings persisted in the database. Every setting has a real effect in the app."""
from __future__ import annotations

from typing import Any, Dict

from sqlalchemy import select

from src.config import (DEFAULT_SETTINGS, LANGUAGES, MODES, PRACTICE_QUESTION_CHOICES, THEMES)
from src.db.database import Database
from src.db.models import UserSettings

_COLUMNS = tuple(DEFAULT_SETTINGS)


def validate_settings(changes: Dict[str, Any]) -> Dict[str, Any]:
    """Return a cleaned copy or raise ValueError. Unknown keys are rejected."""
    clean: Dict[str, Any] = {}
    for key, value in changes.items():
        if key not in DEFAULT_SETTINGS:
            raise ValueError(f"Unknown setting: {key}")
        if key == "language" and value not in LANGUAGES:
            raise ValueError("Unsupported language.")
        if key == "default_mode" and value not in MODES:
            raise ValueError("Unknown recognition mode.")
        if key == "theme" and value not in THEMES:
            raise ValueError("Theme must be light or dark.")
        if key == "practice_questions" and value not in PRACTICE_QUESTION_CHOICES:
            raise ValueError("Unsupported number of practice questions.")
        if key == "speech_rate":
            value = float(value)
            if not 0.5 <= value <= 1.5:
                raise ValueError("Speech speed must be between 0.5 and 1.5.")
        if key in ("speech_enabled", "practice_show_reference", "save_history"):
            value = bool(value)
        clean[key] = value
    return clean


def get_settings(db: Database, user_id: int) -> Dict[str, Any]:
    """Stored settings merged over defaults (a missing row yields defaults)."""
    with db.session() as s:
        row = s.get(UserSettings, user_id)
        if row is None:
            return dict(DEFAULT_SETTINGS)
        return {k: getattr(row, k) for k in _COLUMNS}


def update_settings(db: Database, user_id: int, **changes: Any) -> Dict[str, Any]:
    clean = validate_settings(changes)
    with db.session() as s:
        row = s.get(UserSettings, user_id)
        if row is None:
            row = UserSettings(user_id=user_id, **DEFAULT_SETTINGS)
            s.add(row)
        for key, value in clean.items():
            setattr(row, key, value)
        s.flush()
        return {k: getattr(row, k) for k in _COLUMNS}


def speech_language(settings: Dict[str, Any]) -> str:
    return LANGUAGES.get(settings.get("language", ""), "en-IN")
