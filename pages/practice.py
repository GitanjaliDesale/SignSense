import random

import streamlit as st

from src.config import MODE_LABELS, MODES
from src.practice import practice_logic as logic
from src.practice.reference import load_reference_poses, pose_to_svg
from src.models.registry import model_classes, paths_for
from src.services import history_service
from src.ui import session
from src.ui.assets import Raw, render_template
from src.ui.camera import start_camera
from src.ui.components import empty_state, feedback, prediction_card
from src.ui.resources import get_predictor, setup_commands

KEY = "practice"


def _start(mode: str, classes: list, settings: dict) -> None:
    n = settings["practice_questions"]
    db, user = session.get_db(), st.session_state["user"]
    st.session_state[KEY] = {
        "mode": mode, "queue": logic.build_question_queue(classes, n, random.Random()), "index": 0, "attempts": [],
        "session_id": history_service.start_practice_session(db, user.id, mode, n), "last": None, "finished": False}


def _check(state: dict, snap) -> None:
    """Compare what the model really recognised with the target, and store the attempt once."""
    target = state["queue"][state["index"]]
    predicted = snap.stable_label if snap else None
    result = logic.evaluate_attempt(target, predicted, snap.stable_confidence if snap else 0.0)
    history_service.record_practice_attempt(session.get_db(), st.session_state["user"].id, state["session_id"],
                                            target, result.predicted, result.confidence, result.correct)
    state["attempts"].append(result)
    state["last"] = result


def _next(state: dict) -> None:
    state["index"] += 1
    state["last"] = None
    if state["index"] >= len(state["queue"]):
        state["finished"] = True
        history_service.finish_practice_session(session.get_db(), st.session_state["user"].id, state["session_id"])


def _setup_screen(settings: dict) -> None:
    st.markdown('<p class="ss-lead">Pick a mode, then show the sign shown on screen. Your answers are checked by '
                'the same recognition model used in Live Recognition.</p>', unsafe_allow_html=True)
    mode = st.radio("Practice mode", MODES, index=MODES.index(settings["default_mode"]), horizontal=True,
                    format_func=lambda m: MODE_LABELS[m].replace("Mode", "Practice"))
    classes = model_classes(mode)
    if not classes:
        empty_state(f"{MODE_LABELS[mode].replace(' Mode', '')} practice needs a trained model",
                    "Practice uses the recognition model to check your signs, so it is unavailable until one is trained.",
                    setup_commands(mode))
        return
    st.caption(f"{settings['practice_questions']} questions Â· {len(classes)} signs available "
               "(change the length in Settings)")
    if st.button("Start practice", type="primary", icon=":material/play_arrow:"):
        _start(mode, classes, settings)
        st.rerun()


def _summary_screen(state: dict) -> None:
    s = logic.summarise(state["attempts"])
    st.subheader("Session summary")
    c = st.columns(3)
    c[0].metric("Attempts", s["attempted"])
    c[1].metric("Correct", s["correct"])
    c[2].metric("Accuracy", f"{s['accuracy']:.0%}")
    missed = sorted({a.target for a in state["attempts"] if not a.correct})
    if missed:
        st.markdown("Signs to review: " + "".join(f'<span class="ss-chip">{m}</span>' for m in missed),
                    unsafe_allow_html=True)
    if st.button("Start a new session", type="primary"):
        del st.session_state[KEY]
        st.rerun()


def _question_screen(state: dict, settings: dict) -> None:
    mode, total = state["mode"], len(state["queue"])
    target = state["queue"][state["index"]]
    predictor, _, error = get_predictor(mode)
    if predictor is None:
        st.error(error)
        return
    st.progress(state["index"] / total, text=f"Question {state['index'] + 1} of {total}")
    left, right = st.columns([3, 2], gap="large")
    with right:
        st.markdown(render_template("practice_target", target=target), unsafe_allow_html=True)
        poses = load_reference_poses(paths_for(mode).models_dir) if settings["practice_show_reference"] else {}
        svg = pose_to_svg(poses[target]) if target in poses else None
        if svg:
            st.markdown(render_template(
                "reference_pose", alt=f"Landmark pose the model learned for {target}", svg=Raw(svg),
                caption=f"Landmark pose from a representative training sample labelled {target}. "
                        "This is what the model learned, not a verified ISL chart."), unsafe_allow_html=True)
        elif settings["practice_show_reference"]:
            st.caption("No reference pose is available yet. Run: python -m training.build_reference_poses"
                       + (" --domain number" if mode == "number" else ""))
    with left:
        ctx = start_camera(f"signsense-practice-{mode}", predictor)
    snap = ctx.video_processor.snapshot() if ctx and ctx.video_processor else None
    with right:
        if snap and snap.stable_label:
            prediction_card(snap.stable_label, snap.stable_confidence, "confirmed", "What the model sees now",
                            title="Recognised")
        last = state["last"]
        if last is None:
            if st.button("Check my sign", type="primary", icon=":material/check:", use_container_width=True,
                         disabled=not (ctx and ctx.state.playing)):
                _check(state, ctx.video_processor.snapshot())
                st.rerun()
            st.caption("Hold your sign steady until the recognised letter appears, then press Check.")
        else:
            if last.correct:
                feedback("ok", "Correct! Great job.", f"You showed {last.target} ({last.confidence:.0%} confidence).")
            else:
                feedback("bad", "Not quite. Try again.", f"Expected {last.target}; recognised "
                         f"{last.predicted or 'no sign'}." )
            c1, c2 = st.columns(2)
            if not last.correct and c1.button("Try again", use_container_width=True):
                state["last"] = None
                st.rerun()
            if c2.button("Next question" if state["index"] + 1 < total else "Finish", type="primary",
                         use_container_width=True):
                _next(state)
                st.rerun()


def main():
    st.title("Practice & Learn")
    settings, state = session.current_settings(), st.session_state.get(KEY)
    if state is None:
        _setup_screen(settings)
    elif state["finished"]:
        _summary_screen(state)
    else:
        _question_screen(state, settings)


main()
