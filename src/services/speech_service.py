"""Text-to-speech and clipboard via the browser.

Streamlit runs on a server, so Python-side TTS would play on the *server*. Instead a small
HTML component (assets/html/speech_controls.html + assets/js/speech.js) calls the browser's
``speechSynthesis`` API on the user's own device. Nothing is sent to a third party.
"""
from __future__ import annotations

import json
from typing import Optional

from src.ui.assets import Raw, read_js, render_template

MAX_SPEECH_CHARS = 500


class EmptyTextError(ValueError):
    """There is nothing to speak."""


def prepare_speech_text(text: Optional[str]) -> str:
    """Clean text for speech; raises EmptyTextError if nothing speakable."""
    cleaned = " ".join((text or "").split())
    if not cleaned:
        raise EmptyTextError("There is no text to speak yet.")
    return cleaned[:MAX_SPEECH_CHARS]


def _json_for_script(data: dict) -> str:
    """JSON that is safe inside <script type="application/json"> (no tag breakout)."""
    return json.dumps(data).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def build_speech_component(text: Optional[str], rate: float = 0.9, lang: Optional[str] = None,
                           theme: str = "light") -> str:
    """HTML for Speak / Stop / Copy buttons acting on ``text`` in the browser.

    Raises EmptyTextError for empty input so callers can show a message.
    """
    spoken = prepare_speech_text(text)
    rate = max(0.5, min(1.5, float(rate)))
    dark = theme == "dark"
    return render_template(
        "speech_controls",
        config_json=Raw(_json_for_script({"text": spoken, "rate": rate, "lang": lang or ""})),
        script=Raw(read_js("speech")),
        btn_bg="#D6AE65" if dark else "#0F766E", btn_fg="#2C1A14" if dark else "#FFFFFF",
        text="#FAF2EA" if dark else "#2C1A14", border="#765F54" if dark else "#DCC9BC",
        muted="#D7C2B5" if dark else "#765F54",
    )
