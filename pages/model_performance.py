import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.config import DATASET_SUMMARY_FILE, MODEL_DISPLAY_NAMES
from src.ui import session
from src.ui.components import empty_state, notice, page_header
from src.ui.resources import SETUP_STEPS
from src.utils.helpers import read_json
from src.utils.metrics import ResultsNotFoundError, load_evaluation_results, results_to_dataframe

def _colours(theme: str) -> list[str]:
    if theme == "dark":
        return ["#43B38E", "#E17A59", "#D6AE65", "#FAF2EA", "#0F766E"]
    return ["#23866A", "#C25B3E", "#B8863C", "#2C1A14", "#0F766E"]


def style(fig, theme: str, height=340):
    dark = theme == "dark"
    text = "#FAF2EA" if dark else "#2C1A14"
    grid = "rgba(250, 242, 234, 0.13)" if dark else "rgba(44, 26, 20, 0.11)"
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=38, b=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Manrope, sans-serif", color=text),
        legend=dict(orientation="h", y=-0.2),
        colorway=_colours(theme),
    )
    fig.update_xaxes(gridcolor=grid, tickfont=dict(color=text))
    fig.update_yaxes(gridcolor=grid, tickfont=dict(color=text))
    return fig



def main():
    theme = session.current_settings()["theme"]
    colours = _colours(theme)
    page_header("Model performance", "Measured results from the saved evaluation of all three models on the "
                "held-out test set.", eyebrow="Evaluation")
    try:
        results = load_evaluation_results()
    except ResultsNotFoundError as exc:
        empty_state("No evaluation results yet", f"{exc} The dashboard only shows measured numbers.", SETUP_STEPS)
        return

    df = results_to_dataframe(results)
    labels = results["labels"]
    best = results["best_model"]
    sizes = results.get("split_sizes", {})
    summary = read_json(DATASET_SUMMARY_FILE) if DATASET_SUMMARY_FILE.exists() else {}

    c = st.columns(4)
    c[0].metric("Samples used", f"{sum(sizes.values()):,}" if sizes else "n/a")
    c[1].metric("Classes", len(labels))
    c[2].metric("Models trained", len(df))
    c[3].metric("Best model", MODEL_DISPLAY_NAMES.get(best, best))

    st.markdown("### Comparison")
    st.dataframe(df.style.format({col: "{:.3f}" for col in df.columns if col != "Model"}), hide_index=True,
                 use_container_width=True)

    metric_cols = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "F1 (weighted)"]
    fig = go.Figure([go.Bar(name=m, x=df["Model"], y=df[m], text=df[m].map("{:.3f}".format)) for m in metric_cols])
    fig.update_layout(barmode="group", title="Quality metrics (test set)", yaxis=dict(range=[0, 1.05]))
    st.plotly_chart(style(fig, theme, 380), use_container_width=True)

    t1, t2 = st.columns(2)
    f1 = go.Figure(go.Bar(x=df["Model"], y=df["Training time (s)"], marker_color=colours[0]))
    f1.update_layout(title="Training time incl. tuning (s)")
    t1.plotly_chart(style(f1, theme), use_container_width=True)
    f2 = go.Figure(go.Bar(x=df["Model"], y=df["Inference (ms)"], marker_color=colours[1]))
    f2.update_layout(title="Inference per sample (ms)")
    t2.plotly_chart(style(f2, theme), use_container_width=True)

    st.markdown("### Confusion matrix")
    keys = list(results["models"])
    key = st.selectbox("Model", keys, index=keys.index(best), format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k))
    model = results["models"][key]
    cm = np.asarray(model["confusion_matrix"])
    heat = go.Figure(go.Heatmap(z=cm, x=labels, y=labels, colorscale=[[0, "#FAF2EA" if theme == "light" else "#38231B"], [1, "#0F766E"]],
                                hovertemplate="Actual %{y}<br>Predicted %{x}<br>Count %{z}<extra></extra>"))
    heat.update_layout(xaxis_title="Predicted", yaxis_title="Actual", yaxis_autorange="reversed")
    heat.update_xaxes(type="category")
    heat.update_yaxes(type="category")
    st.plotly_chart(style(heat, theme, 520), use_container_width=True)

    st.markdown("### Per-class F1")
    per = model["per_class"]
    pf = go.Figure(go.Bar(x=list(per), y=[v["f1-score"] for v in per.values()], marker_color=colours[2]))
    pf.update_layout(yaxis=dict(range=[0, 1.05]))
    st.plotly_chart(style(pf, theme, 300), use_container_width=True)

    st.markdown("### How the best model was chosen")
    sel = results.get("selection", {})
    st.markdown(f"**{MODEL_DISPLAY_NAMES.get(best, best)}** was selected. Rule: {sel.get('criterion', 'n/a')}. "
                "Selection used the validation split; the test results above were never used to choose.")
    if sel.get("val_f1_macro"):
        st.dataframe({"Model": [MODEL_DISPLAY_NAMES.get(k, k) for k in sel["val_f1_macro"]],
                      "Validation macro-F1": [round(v, 4) for v in sel["val_f1_macro"].values()]},
                     hide_index=True)

    st.markdown("### Dataset")
    if summary:
        st.markdown(f"Dataset: **{summary.get('dataset_name', 'unspecified')}** Â· images: "
                    f"{summary.get('total_images', 'n/a'):,} Â· usable samples: "
                    f"{summary.get('total_usable_samples', 'n/a'):,} Â· duplicates removed: "
                    f"{summary.get('duplicates_removed', 'n/a')}")
        if summary.get("flagged_classes"):
            notice("Flagged classes: " + "; ".join(f"{k}: {v}" for k, v in summary["flagged_classes"].items()))
        st.bar_chart({k: v["extracted"] for k, v in summary.get("per_class", {}).items()}, color=colours[0])
    else:
        st.caption("dataset_summary.json not found; run extraction and training to generate it.")
    st.caption(f"Split sizes: {sizes}. Random seed: {results.get('seed')}. Generated: {results.get('generated_at')}.")
    notice("Many public sign datasets contain near-identical augmented copies of the same photo. If yours does, "
           "test accuracy can look higher than real-world accuracy.")


main()
