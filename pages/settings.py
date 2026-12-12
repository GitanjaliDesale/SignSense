"""Application preferences and stored recognition data settings."""
import streamlit as st

from src.config import LANGUAGES, MODE_LABELS, MODES, PRACTICE_QUESTION_CHOICES
from src.services import history_service
from src.ui import session


def _settings(user, settings: dict) -> None:
    st.markdown('<div class="ss-eyebrow">Personalise your workspace</div>', unsafe_allow_html=True)
    st.title("Settings")
    st.markdown('<p class="ss-lead">Choose how SignSense behaves during recognition and practice.</p>', unsafe_allow_html=True)

    with st.form("settings_form"):
        left, right = st.columns(2, gap="large")
        language = left.selectbox(
            "Preferred language",
            list(LANGUAGES),
            index=list(LANGUAGES).index(settings["language"]),
            help="Sets the voice used for text-to-speech. Available voices depend on your device.",
        )
        mode = right.radio(
            "Default recognition mode",
            MODES,
            index=MODES.index(settings["default_mode"]),
            horizontal=True,
            format_func=lambda value: MODE_LABELS[value],
        )
        speech = left.toggle(
            "Speech output",
            value=settings["speech_enabled"],
            help="Shows the Speak controls when enabled.",
        )
        rate = right.slider("Speech speed", 0.5, 1.5, float(settings["speech_rate"]), 0.1)
        questions = left.select_slider(
            "Questions per practice session",
            PRACTICE_QUESTION_CHOICES,
            value=settings["practice_questions"],
        )
        reference = right.toggle(
            "Show reference pose in practice",
            value=settings["practice_show_reference"],
        )
        history = left.toggle(
            "Save recognition history",
            value=settings["save_history"],
            help="When off, new recognitions are not stored and will not appear in Analytics.",
        )

        if st.form_submit_button("Save settings", type="primary"):
            session.refresh_settings(
                language=language,
                default_mode=mode,
                speech_enabled=speech,
                speech_rate=rate,
                practice_questions=questions,
                practice_show_reference=reference,
                save_history=history,
            )
            st.success("Settings saved.")
            st.rerun()

    st.subheader("Manage your data")
    with st.container(border=True):
        st.caption("Delete every stored recognition record for your account. Practice progress is kept.")
        understood = st.checkbox("I understand this cannot be undone", key="confirm_delete_history")
        if st.button("Delete recognition history", disabled=not understood, type="secondary"):
            count = history_service.clear_recognition_history(session.get_db(), user.id)
            st.success(f"Deleted {count} record(s).")


def main() -> None:
    _settings(st.session_state["user"], session.current_settings())


main()
