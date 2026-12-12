import streamlit as st

from src.config import MODE_ALPHABET, MODE_LABELS, MODE_NUMBER
from src.models.registry import model_classes
from src.ui import session
from src.ui.assets import render_template

CARDS = {
    MODE_ALPHABET: ("A-Z", "Recognizes English alphabets A-Z"),
    MODE_NUMBER: ("0-9", "Recognizes numbers 0-9"),
}


def main():
    st.title("Recognition Mode")
    st.markdown('<p class="ss-lead">Choose what you want to recognize.</p>', unsafe_allow_html=True)
    default = session.current_settings()["default_mode"]
    cols = st.columns(2, gap="large")
    for col, mode in zip(cols, (MODE_ALPHABET, MODE_NUMBER)):
        classes = model_classes(mode)
        badge, desc = CARDS[mode]
        if classes:
            tag, tag_class = f"{len(classes)} signs available", "ready"
        else:
            tag, tag_class = "Model not trained yet", ""
        with col:
            st.markdown(render_template("mode_card", badge=badge, title=MODE_LABELS[mode], description=desc,
                                        tag=tag, tag_class=tag_class), unsafe_allow_html=True)
            label = "Select Mode" + (" (your default)" if mode == default else "")
            if st.button(label, key=f"mode_{mode}", use_container_width=True,
                         type="primary" if mode == default else "secondary"):
                st.session_state["mode"] = mode
                st.switch_page("pages/live_recognition.py")


main()
