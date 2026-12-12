
"""SignSense entry point: streamlit run app.py."""

from __future__ import annotations

import streamlit as st

from src.config import APP_NAME, ASSETS_DIR

st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/sign_language:",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get help": None,
        "Report a bug": None,
        "About": None,
    },
)

from src.ui import session  # noqa: E402
from src.ui.assets import data_uri  # noqa: E402
from src.ui.theme import inject_auth_css, inject_css  # noqa: E402


SIDEBAR_NAV = [
    ("Home", "home", "pages/home.py"),
    ("Recognition", "videocam", "pages/recognition_mode.py"),
    ("Image Upload", "image", "pages/image_recognition.py"),
    ("Sentence Builder", "edit_note", "pages/sentence_builder.py"),
    ("Practice", "school", "pages/practice.py"),
    ("Analytics", "monitoring", "pages/analytics.py"),
    ("Settings", "settings", "pages/settings.py"),
    ("Profile", "account_circle", "pages/profile.py"),
]


def _on_theme_toggle() -> None:
    """Save the selected appearance preference."""
    selected_theme = (
        "dark"
        if st.session_state.get("theme_toggle", False)
        else "light"
    )

    session.refresh_settings(theme=selected_theme)


def _sidebar(active_title: str) -> None:
    """Render the SignSense sidebar with branding and navigation."""

    user = st.session_state["user"]
    settings = session.current_settings()

    # Synchronize the toggle with the saved appearance preference.
    st.session_state["theme_toggle"] = settings["theme"] == "dark"

    # Use the same logo asset in both appearance modes.
    logo_path = ASSETS_DIR / "images" / "signsense_logo.svg"
    logo_uri = data_uri(logo_path) if logo_path.exists() else ""

    with st.sidebar:

        # ---------------------------------------------------------
        # Brand
        # ---------------------------------------------------------

        if logo_uri:
            st.markdown(
                f"""
                <div class="ss-sidebar-brand">
                    <img src="{logo_uri}" alt="SignSense logo">
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown("## SignSense")

        # ---------------------------------------------------------
        # Main navigation
        # ---------------------------------------------------------

        st.markdown(
            '<p class="ss-sidebar-label">MAIN MENU</p>',
            unsafe_allow_html=True,
        )

        for label, icon, path in SIDEBAR_NAV:

            is_active = active_title == label or (
                label == "Recognition"
                and active_title == "Live Recognition"
            )

            if st.button(
                label,
                key=f"sidebar_nav_{label.lower().replace(' ', '_')}",
                icon=f":material/{icon}:",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.switch_page(path)

        st.divider()

        # ---------------------------------------------------------
        # Appearance
        # ---------------------------------------------------------

        st.markdown(
            '<p class="ss-sidebar-label">APPEARANCE</p>',
            unsafe_allow_html=True,
        )

        st.toggle(
            "Dark mode",
            key="theme_toggle",
            on_change=_on_theme_toggle,
            help="Switch between light and dark appearance.",
        )

        st.divider()

        # ---------------------------------------------------------
        # Account
        # ---------------------------------------------------------

        st.markdown(
            '<p class="ss-sidebar-label">ACCOUNT</p>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="ss-userchip">
                <span>Signed in as</span>
                <b>{user.username}</b>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button(
            "Logout",
            key="sidebar_logout",
            icon=":material/logout:",
            type="secondary",
            use_container_width=True,
        ):
            session.logout()
            st.rerun()


# ---------------------------------------------------------------------
# Application routing
# ---------------------------------------------------------------------

user = session.current_user()

if user is None:

    inject_auth_css()
    session.render_cookie_action()

    st.navigation(
        [
            st.Page(
                "pages/login.py",
                title="Login",
                default=True,
            ),
            st.Page(
                "pages/register.py",
                title="Register",
            ),
        ],
        position="hidden",
    ).run()

else:

    # Apply the user's saved theme.
    inject_css(session.current_settings()["theme"])
    session.render_cookie_action()

    # Register application pages.
    page = st.navigation(
        [
            st.Page(
                "pages/home.py",
                title="Home",
                default=True,
            ),
            st.Page(
                "pages/recognition_mode.py",
                title="Recognition",
            ),
            st.Page(
                "pages/live_recognition.py",
                title="Live Recognition",
            ),
            st.Page(
                "pages/image_recognition.py",
                title="Image Upload",
            ),
            st.Page(
                "pages/sentence_builder.py",
                title="Sentence Builder",
            ),
            st.Page(
                "pages/practice.py",
                title="Practice",
            ),
            st.Page(
                "pages/analytics.py",
                title="Analytics",
            ),
            st.Page(
                "pages/profile.py",
                title="Profile",
            ),
            st.Page(
                "pages/settings.py",
                title="Settings",
            ),
        ],
        position="hidden",
    )

    # Stop an active live camera when navigating away.
    if page.title != "Live Recognition":
        for state_key in tuple(st.session_state.keys()):
            if state_key.startswith("live_camera_running_"):
                st.session_state[state_key] = False

    # Render the sidebar and selected page.
    _sidebar(page.title)

    page.run()
