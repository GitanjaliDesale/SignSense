"""Theme application and shared Plotly styling for SignSense."""
from __future__ import annotations

import streamlit as st

from src.config import THEMES
from src.ui.assets import read_css


BRAND = {
    "cream": "#FAF2EA",
    "espresso": "#2C1A14",
    "terracotta": "#C25B3E",
    "teal": "#0F766E",
    "emerald": "#23866A",
    "champagne": "#D6AE65",
}


def inject_css(theme: str = "light") -> None:
    """Load shared component styles followed by the selected theme tokens."""
    theme = theme if theme in THEMES else "light"
    st.markdown(
        f"<style>{read_css('base', f'theme-{theme}')}</style>",
        unsafe_allow_html=True,
    )


def inject_auth_css() -> None:
    """Load the warm, light authentication theme."""
    st.markdown(f"<style>{read_css('auth')}</style>", unsafe_allow_html=True)


def plotly_layout(theme: str = "light") -> dict:
    """Return consistent chart styling for both SignSense themes."""
    dark = theme == "dark"
    text = BRAND["cream"] if dark else BRAND["espresso"]
    muted = "#D7C2B5" if dark else "#765F54"
    grid = "rgba(250, 242, 234, 0.13)" if dark else "rgba(44, 26, 20, 0.11)"

    if dark:
        colors = ["#23866A", "#E17A59", "#D6AE65", "#43B38E", "#FAF2EA", "#0F766E"]
        hover_bg = "#452B20"
    else:
        colors = ["#0F766E", "#C25B3E", "#B8863C", "#23866A", "#2C1A14", "#8C604B"]
        hover_bg = "#FFFCF8"

    return {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Manrope, sans-serif", "color": text, "size": 12},
        "margin": {"l": 10, "r": 10, "t": 40, "b": 10},
        "xaxis": {
            "gridcolor": grid,
            "zerolinecolor": grid,
            "tickfont": {"color": muted, "size": 11},
            "linecolor": grid,
        },
        "yaxis": {
            "gridcolor": grid,
            "zerolinecolor": grid,
            "tickfont": {"color": muted, "size": 11},
            "linecolor": grid,
        },
        "colorway": colors,
        "legend": {
            "orientation": "h",
            "y": -0.2,
            "font": {"color": muted, "size": 11},
        },
        "hoverlabel": {
            "bgcolor": hover_bg,
            "font": {"color": text, "family": "Manrope, sans-serif"},
        },
    }
