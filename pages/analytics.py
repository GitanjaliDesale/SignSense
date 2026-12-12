import plotly.graph_objects as go
import streamlit as st

from src.analytics import analytics_service as an
from src.services import history_service
from src.ui import session
from src.ui.components import empty_state, html_table, stat_tile
from src.ui.theme import plotly_layout


def _fig(fig, theme, height=320):
    layout = plotly_layout(theme)

    layout.update(
        height=height,
        title=dict(
            font=dict(size=16, family="DM Sans, sans-serif"),
            x=0,
            xanchor="left",
        ),
        hoverlabel=dict(
            font=dict(family="Inter, sans-serif", size=12),
            bordercolor="rgba(128, 128, 128, 0.25)",
        ),
        bargap=0.38,
        margin=dict(l=12, r=12, t=55, b=35),
    )

    fig.update_layout(**layout)
    return fig

def _chart_colors(theme):
    if theme == "dark":
        return {
            "emerald": "#43B38E",
            "terracotta": "#E17A59",
            "champagne": "#D6AE65",
            "teal": "#37A79D",
            "muted": "#D7C2B5",
            "pie": ["#23866A", "#E17A59", "#D6AE65", "#43B38E", "#FAF2EA", "#0F766E"],
        }

    return {
        "emerald": "#23866A",
        "terracotta": "#C25B3E",
        "champagne": "#B8863C",
        "teal": "#0F766E",
        "muted": "#765F54",
        "pie": ["#0F766E", "#C25B3E", "#D6AE65", "#23866A", "#8C604B", "#6C9B89"],
    }


def main():
    st.title("Analytics")

    user, settings = st.session_state["user"], session.current_settings()

    period = st.radio(
        "Period",
        list(an.PERIODS),
        horizontal=True,
        label_visibility="collapsed",
    )

    since = an.period_start(an.PERIODS[period])
    db = session.get_db()

    rec = history_service.recognition_frame(db, user.id, since)
    prac = history_service.practice_frame(db, user.id, since)

    if rec.empty and prac.empty:
        saving = (
            ""
            if settings["save_history"]
            else " Recognition history is currently switched off in Profile & Settings."
        )
        empty_state(
            "No activity yet",
            "Recognise some signs in Live Recognition or complete a practice session, "
            "and your progress will be shown here." + saving,
        )
        return

    stats = an.summary(rec, prac)

    tiles = [
        (f"{stats['total_recognitions']:,}", "Total recognitions"),
        (
            f"{stats['correct_attempts']} / {stats['practice_attempts']}",
            "Correct practice attempts",
        ),
        (
            f"{stats['practice_accuracy']:.0%}"
            if stats["practice_accuracy"] is not None
            else "n/a",
            "Practice accuracy",
        ),
        (
            ", ".join(stats["top_signs"].index[:3]) or "n/a",
            "Most recognised signs",
        ),
    ]

    for col, (value, label) in zip(st.columns(4), tiles):
        col.markdown(stat_tile(value, label), unsafe_allow_html=True)

    st.write("")

    theme = settings["theme"]
    colors = _chart_colors(theme)

    # Recognition activity
    a, b = st.columns(2, gap="large")

    activity = an.activity_over_time(rec)

    if not activity.empty:
        activity_fig = go.Figure(
            go.Bar(
                x=activity["date"],
                y=activity["count"],
                marker=dict(
                    color=colors["emerald"],
                    line=dict(width=0),
                    cornerradius=6,
                ),
                hovertemplate="%{x}<br><b>%{y}</b> recognitions<extra></extra>",
            )
        ).update_layout(
            title="Recognition activity",
            xaxis_title=None,
            yaxis_title="Recognitions",
        )

        a.plotly_chart(
            _fig(activity_fig, theme),
            use_container_width=True,
        )

    # Practice accuracy trend
    trend = an.accuracy_trend(prac)

    if not trend.empty:
        trend_fig = go.Figure(
            go.Scatter(
                x=trend["date"],
                y=trend["accuracy"],
                mode="lines+markers",
                line=dict(
                    color=colors["terracotta"],
                    width=3,
                    shape="spline",
                ),
                marker=dict(
                    size=8,
                    color=colors["terracotta"],
                    line=dict(width=2, color=colors["champagne"]),
                ),
                fill="tozeroy",
                fillcolor=(
                    "rgba(225, 122, 89, 0.20)"
                    if theme == "dark"
                    else "rgba(194, 91, 62, 0.16)"
                ),
                customdata=trend["attempts"],
                hovertemplate=(
                    "%{x}<br><b>%{y:.0f}%</b> accuracy"
                    "<br>%{customdata} attempts<extra></extra>"
                ),
            )
        ).update_layout(
            title="Practice accuracy trend",
            xaxis_title=None,
            yaxis_title="Accuracy (%)",
            yaxis_range=[0, 100],
        )

        b.plotly_chart(
            _fig(trend_fig, theme),
            use_container_width=True,
        )

    # Recognition mode distribution and sign frequency
    c, d = st.columns(2, gap="large")

    split = an.mode_split(rec)

    if not split.empty:
        pie_fig = go.Figure(
            go.Pie(
                labels=split["mode"].str.title(),
                values=split["count"],
                hole=0.62,
                sort=False,
                marker=dict(
                    colors=colors["pie"][:len(split)],
                    line=dict(
                        color="#38231B" if theme == "dark" else "#FFFCF8",
                        width=3,
                    ),
                ),
                textinfo="label+percent",
                textposition="outside",
                hovertemplate=(
                    "<b>%{label}</b><br>"
                    "%{value} recognitions (%{percent})<extra></extra>"
                ),
            )
        ).update_layout(
            title="Alphabet vs number",
            showlegend=False,
            uniformtext=dict(minsize=11, mode="hide"),
        )

        c.plotly_chart(
            _fig(pie_fig, theme),
            use_container_width=True,
        )

    freq = an.sign_frequency(rec)

    if not freq.empty:
        frequency_fig = go.Figure(
            go.Bar(
                x=freq["label"],
                y=freq["count"],
                marker=dict(
                    color=colors["champagne"],
                    line=dict(width=0),
                    cornerradius=6,
                ),
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "%{y} recognitions<extra></extra>"
                ),
            )
        ).update_layout(
            title="Most frequently recognised signs",
            xaxis_title=None,
            yaxis_title="Recognitions",
        )

        d.plotly_chart(
            _fig(frequency_fig, theme),
            use_container_width=True,
        )

    # Practice performance by sign
    by_sign = an.practice_by_sign(prac)

    if not by_sign.empty:
        performance_colors = [
            (
                colors["terracotta"]
                if value < 50
                else colors["champagne"]
                if value < 75
                else colors["emerald"]
            )
            for value in by_sign["accuracy"]
        ]

        performance_fig = go.Figure(
            go.Bar(
                x=by_sign["target"],
                y=by_sign["accuracy"],
                marker=dict(
                    color=performance_colors,
                    line=dict(width=0),
                    cornerradius=6,
                ),
                customdata=by_sign["attempts"],
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "%{y:.0f}% accuracy"
                    "<br>%{customdata} attempts<extra></extra>"
                ),
            )
        ).update_layout(
            title="Practice performance by sign",
            xaxis_title=None,
            yaxis_title="Accuracy (%)",
            yaxis_range=[0, 100],
            showlegend=False,
        )

        st.plotly_chart(
            _fig(performance_fig, theme, height=380),
            use_container_width=True,
        )

    # Recent activity
    recent = an.recent_activity(rec)

    if not recent.empty:
        st.subheader("Recent activity")
        html_table(recent)


main()
