"""Reusable UI pieces. Markup lives in assets/html/; these functions only fill templates."""
from __future__ import annotations

from typing import Optional

import streamlit as st

from src.ui.assets import Raw, render_template

_STATUS = {"confirmed": ("Confirmed", "ok"), "uncertain": ("Low confidence", "warn"),
           "no_hand": ("No hand detected", "err"), "idle": ("Waiting", "")}


def page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    if eyebrow:
        st.markdown(f'<div class="ss-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.markdown(f'<p class="ss-lead">{subtitle}</p>', unsafe_allow_html=True)


def meter_html(value: float, low: bool = False) -> str:
    return render_template("meter", low_class="low" if low else "", percent=f"{max(0.0, min(1.0, value)) * 100:.0f}")


def prediction_card(label: Optional[str], confidence: float, status: str, caption: str = "",
                    title: str = "Predicted sign") -> None:
    """Large letter/digit + confidence meter + status pill."""
    text, kind = _STATUS.get(status, _STATUS["idle"])
    shown = label if label and status != "no_hand" else "–"
    st.markdown(render_template(
        "prediction_card", title=title, label=shown, idle_class="" if status == "confirmed" else "idle",
        pill_kind=kind, pill_text=text, confidence_text=f"{confidence:.0%}",
        meter=Raw(meter_html(confidence, status != "confirmed")), caption=caption), unsafe_allow_html=True)


def sentence_preview(text: str) -> None:
    import html
    content = html.escape(text) if text else '<span class="ss-empty">Your text appears here</span>'
    st.markdown(render_template("sentence_preview", content=Raw(content)), unsafe_allow_html=True)


def empty_state(title: str, body: str, commands: Optional[list[str]] = None) -> None:
    import html
    extra = ""
    if commands:
        extra = "<pre style='text-align:left;display:inline-block'>" + html.escape("\n".join(commands)) + "</pre>"
    st.markdown(render_template("empty_state", title=title, body=body, extra=Raw(extra)), unsafe_allow_html=True)


def notice(text: str) -> None:
    import html
    st.markdown(f'<div class="ss-notice">{html.escape(text)}</div>', unsafe_allow_html=True)


def stat_tile(value: str, label: str) -> str:
    return render_template("stat_tile", value=value, label=label)


def feedback(kind: str, headline: str, detail: str = "") -> None:
    st.markdown(render_template("feedback", kind=kind, headline=headline, detail=detail), unsafe_allow_html=True)


def html_table(df) -> None:
    """Theme-aware table (st.dataframe cannot follow the custom dark theme)."""
    import html
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in df.itertuples(index=False))
    st.markdown(f'<table class="ss-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>',
                unsafe_allow_html=True)
