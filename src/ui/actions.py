"""UI actions that touch several services (sentence + history)."""
from __future__ import annotations

import streamlit as st

from src.services import history_service
from src.ui import session
from src.ui.resources import get_builder


def add_recognised(label: str, confidence: float, mode: str, source: str) -> bool:
    """Append a recognised sign to the sentence and (if enabled) store it in the user's history."""
    added = get_builder().add_letter(label)
    if added:
        try:
            history_service.record_recognition(session.get_db(), st.session_state["user"].id, mode, label,
                                               confidence, source)
        except Exception:
            st.toast("The sign was added, but your history could not be saved.")
    return added
