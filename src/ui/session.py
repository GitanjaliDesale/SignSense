"""Login session handling for Streamlit: who is signed in, their settings, remember-me cookie."""
from __future__ import annotations

import json
from typing import Any, Dict, Optional

import streamlit as st
import streamlit.components.v1 as components

from src.auth import service as auth
from src.auth.service import AuthUser
from src.config import REMEMBER_COOKIE, REMEMBER_ME_DAYS
from src.db.database import get_database
from src.services import settings_service
from src.ui.assets import Raw, read_js, render_template
from src.services.speech_service import _json_for_script


@st.cache_resource(show_spinner=False)
def get_db():
    """One database object per server process (tables are created on first use)."""
    return get_database()


def _cookie_token() -> Optional[str]:
    try:
        return st.context.cookies.get(REMEMBER_COOKIE)
    except Exception:       # st.context.cookies needs Streamlit >= 1.37
        return None


def _start_session(user: AuthUser) -> None:
    st.session_state["user"] = user
    st.session_state["settings"] = settings_service.get_settings(get_db(), user.id)



def current_user() -> Optional[AuthUser]:
    """Restore the signed-in user and ensure their settings are initialized."""
    user = st.session_state.get("user")

    if user is not None:
        if "settings" not in st.session_state:
            _start_session(user)
        return user

    token = _cookie_token()

    if token:
        user = auth.user_for_token(get_db(), token)
        if user is not None:
            _start_session(user)
            return user

    return None



def login(user: AuthUser, remember: bool) -> None:
    _start_session(user)
    if remember:
        token = auth.issue_remember_token(get_db(), user.id)
        st.session_state["cookie_action"] = {"action": "set", "token": token, "name": REMEMBER_COOKIE,
                                             "max_age": REMEMBER_ME_DAYS * 86400}


def logout() -> None:
    token = _cookie_token()
    if token:
        auth.revoke_token(get_db(), token)
    st.session_state.clear()           # also drops the sentence, practice state, camera choices
    st.session_state["cookie_action"] = {"action": "clear", "name": REMEMBER_COOKIE}


def render_cookie_action() -> None:
    """Emit the one-off JavaScript that sets/clears the remember-me cookie (invisible)."""
    action = st.session_state.pop("cookie_action", None)
    if action:
        html = render_template("cookie_script", config_json=Raw(_json_for_script(action)),
                               script=Raw(read_js("remember_cookie")))
        components.html(html, height=0)


def current_settings() -> Dict[str, Any]:
    return st.session_state["settings"]


def refresh_settings(**changes: Any) -> Dict[str, Any]:
    user = st.session_state["user"]
    st.session_state["settings"] = settings_service.update_settings(get_db(), user.id, **changes)
    return st.session_state["settings"]
