import streamlit as st

from src.analytics import analytics_service as an
from src.services import history_service
from src.ui import session
from src.ui.assets import render_template
from src.ui.components import stat_tile

FEATURES = [
    ("videocam", "Start Recognition", "Recognize Indian Sign Language alphabets and numbers using your webcam.",
     "Start", "pages/recognition_mode.py"),
    ("school", "Practice & Learn", "Improve your sign language recognition skills through interactive exercises.",
     "Practice", "pages/practice.py"),
    ("monitoring", "View Analytics", "Track your recognition activity, accuracy and learning progress.",
     "View", "pages/analytics.py"),
    ("account_circle", "My Profile", "Manage your personal details and account security.",
     "Open", "pages/profile.py"),
]


def main():
    user = st.session_state["user"]
    st.markdown(render_template("welcome", username=user.username), unsafe_allow_html=True)
    st.write("")
    cols = st.columns(4, gap="medium")
    for col, (icon, title, desc, button, page) in zip(cols, FEATURES):
        with col:
            st.markdown(render_template("feature_card", icon=icon, title=title, description=desc),
                        unsafe_allow_html=True)
            if st.button(button, key=f"home_{icon}", use_container_width=True,
                         type="primary" if icon == "videocam" else "secondary"):
                st.switch_page(page)

    db = session.get_db()
    recognitions = history_service.recognition_frame(db, user.id)
    practice = history_service.practice_frame(db, user.id)
    stats = an.summary(recognitions, practice)
    st.write("")
    if stats["total_recognitions"] or stats["practice_attempts"]:
        tiles = [(f"{stats['total_recognitions']:,}", "Signs recognised")]
        if stats["practice_accuracy"] is not None:
            tiles.append((f"{stats['practice_accuracy']:.0%}", "Practice accuracy"))
        tiles.append((str(history_service.count_sessions(db, user.id)), "Practice sessions"))
        for col, (value, label) in zip(st.columns(len(tiles) + 1), tiles):
            col.markdown(stat_tile(value, label), unsafe_allow_html=True)
    else:
        st.caption("Your activity will appear here after your first recognition or practice session.")


main()
