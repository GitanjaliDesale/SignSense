import streamlit as st
import streamlit.components.v1 as components

from src.services.settings_service import speech_language
from src.services.speech_service import EmptyTextError, build_speech_component
from src.ui import session
from src.ui.components import notice
from src.ui.resources import get_builder


def main():
    st.title("Sentence Builder")
    st.markdown('<p class="ss-lead">Signs you add appear here. Edit freely, then listen to the result.</p>',
                unsafe_allow_html=True)
    b, settings = get_builder(), session.current_settings()
    st.session_state["sentence_editor"] = b.text  # keep the box in sync with captured signs

    def _on_edit():
        b.set_text(st.session_state["sentence_editor"])

    st.text_area("Sentence", key="sentence_editor", height=140, on_change=_on_edit,
                 help="You can type here directly to correct any letter.")
    c1, c2, c3, _ = st.columns([1, 1, 1, 2])
    c1.button("Add space", on_click=b.add_space, use_container_width=True, icon=":material/space_bar:")
    c2.button("Undo", on_click=b.delete_last, use_container_width=True, icon=":material/undo:")
    c3.button("Clear all", on_click=b.clear, use_container_width=True, icon=":material/delete:")

    st.markdown("### Listen or copy")
    if settings["speech_enabled"]:
        try:
            components.html(build_speech_component(b.text, settings["speech_rate"], speech_language(settings),
                                                   settings["theme"]), height=64)
        except EmptyTextError:
            st.caption("Add or type some text to enable speech.")
        st.caption("Speech uses your browser's built-in voices, so it plays on your own device. "
                   "Voice, speed and on/off are set in Profile & Settings.")
    else:
        st.caption("Speech output is turned off. Enable it in Profile & Settings.")

    st.markdown("### Added signs")
    if b.history:
        st.markdown("".join(f'<span class="ss-chip">{c}</span>' for c in b.history[-60:]), unsafe_allow_html=True)
    else:
        st.caption("Nothing added yet.")


main()
