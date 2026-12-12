
"""Account profile and password management."""
import streamlit as st

from src.auth import service as auth
from src.auth.validation import ValidationError
from src.ui import session


def _profile(user) -> None:
    st.markdown(
        '<div class="ss-eyebrow">Your account</div>',
        unsafe_allow_html=True,
    )
    st.title("Profile")
    st.markdown(
        '<p class="ss-lead">Manage your personal information and account security.</p>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        first, second = st.columns(2, gap="large")
        first.markdown(f"**Full name**  \n{user.full_name}")
        second.markdown(f"**Username**  \n{user.username}")

        first, second = st.columns(2, gap="large")
        first.markdown(f"**Email**  \n{user.email}")
        second.markdown(f"**Member since**  \n{user.created_at:%d %B %Y}")

    st.subheader("Personal information")

    with st.form("edit_profile"):
        name = st.text_input("Full name", value=user.full_name)
        email = st.text_input("Email address", value=user.email)

        if st.form_submit_button("Save profile", type="primary"):
            try:
                st.session_state["user"] = auth.update_profile(
                    session.get_db(), user.id, name, email
                )
            except ValidationError as exc:
                for message in exc.errors.values():
                    st.error(message)
            else:
                st.success("Profile updated successfully.")
                st.rerun()

    st.markdown('<div class="ss-password-section">', unsafe_allow_html=True)
    st.subheader("Password and security")

    with st.form("change_password"):
        current = st.text_input("Current password", type="password")
        new = st.text_input("New password", type="password")
        confirm = st.text_input("Confirm new password", type="password")

        if st.form_submit_button("Change password"):
            try:
                auth.change_password(
                    session.get_db(), user.id, current, new, confirm
                )
            except ValidationError as exc:
                for message in exc.errors.values():
                    st.error(message)
            else:
                st.success(
                    "Password changed. Remembered devices were signed out."
                )

    st.markdown("</div>", unsafe_allow_html=True)


def main() -> None:
    _profile(st.session_state["user"])


main()
