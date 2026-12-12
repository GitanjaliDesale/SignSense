import streamlit as st

from src.auth.service import AuthError, authenticate
from src.config import ASSETS_DIR
from src.ui import session
from src.ui.assets import Raw, data_uri, render_template


def main():
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown(render_template(
            "auth_brand", logo_src=data_uri(ASSETS_DIR / "images" / "signsense_logo.svg"), title="Login",
            subtitle="Welcome back. Sign in to continue."), unsafe_allow_html=True)
        if (notice := st.session_state.pop("registered_notice", None)):
            st.success(notice)
        with st.form("login_form"):
            identifier = st.text_input("Email or username", autocomplete="username")
            password = st.text_input("Password", type="password", autocomplete="current-password")
            remember = st.checkbox("Remember me on this device")
            submitted = st.form_submit_button("Login", type="primary", use_container_width=True)
        if submitted:
            try:
                user = authenticate(session.get_db(), identifier, password)
            except AuthError as exc:
                st.error(str(exc))
            except Exception:
                st.error("Something went wrong while signing in. Please try again.")
            else:
                session.login(user, remember)
                st.rerun()
        st.markdown('<div class="auth-foot">Don\'t have an account?</div>', unsafe_allow_html=True)
        st.page_link("pages/register.py", label="Register for free")
    with right:
        svg = (ASSETS_DIR / "images" / "login_illustration.svg").read_text(encoding="utf-8")
        st.markdown(render_template("auth_visual", svg=Raw(svg)), unsafe_allow_html=True)


main()
