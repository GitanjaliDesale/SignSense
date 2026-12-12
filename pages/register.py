import streamlit as st

from src.auth.service import register_user
from src.auth.validation import ValidationError
from src.config import ASSETS_DIR
from src.ui import session
from src.ui.assets import Raw, data_uri, render_template


def main():
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown(render_template(
            "auth_brand", logo_src=data_uri(ASSETS_DIR / "images" / "signsense_logo.svg"), title="Register",
            subtitle="Create your SignSense account."), unsafe_allow_html=True)
        with st.form("register_form"):
            full_name = st.text_input("Full name", autocomplete="name")
            username = st.text_input("Username", autocomplete="username")
            email = st.text_input("Email", autocomplete="email")
            password = st.text_input("Password", type="password", autocomplete="new-password",
                                     help="At least 8 characters with a letter and a number.")
            confirm = st.text_input("Confirm password", type="password", autocomplete="new-password")
            submitted = st.form_submit_button("Register", type="primary", use_container_width=True)
        if submitted:
            try:
                register_user(session.get_db(), full_name, username, email, password, confirm)
            except ValidationError as exc:
                for message in exc.errors.values():
                    st.error(message)
            except Exception:
                st.error("Could not create the account right now. Please try again.")
            else:
                st.session_state["registered_notice"] = "Account created. Please log in."
                st.switch_page("pages/login.py")
        st.markdown('<div class="auth-foot">Already have an account?</div>', unsafe_allow_html=True)
        st.page_link("pages/login.py", label="Back to login")
    with right:
        svg = (ASSETS_DIR / "images" / "login_illustration.svg").read_text(encoding="utf-8")
        st.markdown(render_template("auth_visual", svg=Raw(svg)), unsafe_allow_html=True)


main()
