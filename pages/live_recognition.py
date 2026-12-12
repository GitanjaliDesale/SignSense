
"""Live and snapshot sign recognition."""
import streamlit as st
import streamlit.components.v1 as components

from src.config import AUTO_CAPTURE_HOLD_SECONDS, CONFIDENCE_THRESHOLD, MODE_LABELS
from src.services.speech_service import EmptyTextError, build_speech_component
from src.services.settings_service import speech_language
from src.ui import session
from src.ui.actions import add_recognised
from src.ui.camera import start_camera
from src.ui.components import empty_state, prediction_card, sentence_preview
from src.ui.resources import get_builder, get_image_service, get_predictor, setup_commands
from src.vision.image_processor import ImageValidationError, decode_image


def speech_controls(text: str, settings: dict) -> None:
    if not settings["speech_enabled"]:
        return

    try:
        components.html(
            build_speech_component(
                text,
                settings["speech_rate"],
                speech_language(settings),
                settings["theme"],
            ),
            height=64,
        )
    except EmptyTextError:
        st.caption("Speech controls appear once there is text.")


def _camera_state_key(mode: str, facing: str) -> str:
    return f"live_camera_running_{mode}_{facing}"


def live_tab(mode, predictor, builder, settings):
    with st.expander("Recognition settings"):
        threshold = st.slider(
            "Confidence threshold",
            0.30,
            0.95,
            CONFIDENCE_THRESHOLD,
            0.05,
            help="Predictions below this are shown as low confidence and never captured.",
        )

        first, second = st.columns(2)

        facing_label = first.selectbox(
            "Camera",
            ["Front camera", "Rear camera (phones)"],
            help="Changing this setting selects a different camera. Stop and start the camera again.",
        )

        mirror = second.checkbox(
            "Mirror camera",
            value=False,
            help="Flip the image before recognition. Use only if your training images were mirrored.",
        )

        auto = st.checkbox(
            "Auto-add a sign when I hold it steady",
            value=False,
        )

        hold = st.slider(
            "Hold time (seconds)",
            0.5,
            3.0,
            AUTO_CAPTURE_HOLD_SECONDS,
            0.1,
            disabled=not auto,
        )

    facing = "user" if facing_label.startswith("Front") else "environment"

    state_key = _camera_state_key(mode, facing)
    previous_facing_key = f"live_camera_facing_{mode}"
    previous_facing = st.session_state.get(previous_facing_key)

    # Reset both camera states when the selected camera changes.
    if previous_facing is not None and previous_facing != facing:
        previous_state_key = _camera_state_key(mode, previous_facing)
        st.session_state[previous_state_key] = False
        st.session_state[state_key] = False

    st.session_state[previous_facing_key] = facing

    if state_key not in st.session_state:
        st.session_state[state_key] = False

    camera_col, result_col = st.columns(
        [3, 2],
        gap="large",
    )

    with camera_col:
        st.markdown("### Live camera")

        with st.container(key="ss-camera-controls"):
            start_col, stop_col = st.columns(
                2,
                gap="small",
            )

            running = st.session_state[state_key]

            with start_col:
                if st.button(
                    "Start Camera",
                    key=f"start_live_{mode}_{facing}",
                    type="primary",
                    icon=":material/videocam:",
                    use_container_width=True,
                    disabled=running,
                ):
                    st.session_state[state_key] = True
                    running = True

            with stop_col:
                if st.button(
                    "Stop Camera",
                    key=f"stop_live_{mode}_{facing}",
                    type="secondary",
                    icon=":material/videocam_off:",
                    use_container_width=True,
                    disabled=not running,
                ):
                    st.session_state[state_key] = False
                    running = False

        ctx = start_camera(
            f"signsense-live-{mode}-{facing}",
            predictor,
            facing,
            desired_playing_state=running,
            show_controls=False,
        )

        if ctx is None:
            return

        if ctx.video_processor:
            ctx.video_processor.update_settings(
                threshold,
                mirror,
                auto,
                hold,
            )

        if not running:
            st.info(
                "Camera is off. Press **Start Camera** when you're ready."
            )
        elif not ctx.state.playing:
            st.warning(
                "Camera is starting. Allow browser camera access if prompted."
            )
        else:
            st.success(
                "Camera is on and ready for sign recognition."
            )

    @st.fragment(run_every=0.4 if ctx.state.playing else None)
    def results_panel():
        processor = ctx.video_processor
        snapshot = processor.snapshot() if processor else None

        if processor:
            while not processor.captured.empty():
                label, confidence = processor.captured.get_nowait()
                add_recognised(
                    label,
                    confidence,
                    mode,
                    "live",
                )

        with camera_col:
            if snapshot:
                hands = (
                    f"{snapshot.n_hands} hand{'s' if snapshot.n_hands != 1 else ''} tracked"
                    if snapshot.n_hands
                    else "No hand detected. Bring your hand into the frame."
                )

                hold_note = (
                    f" · hold {snapshot.hold_progress:.0%}"
                    if auto and snapshot.stable_label
                    else ""
                )

                st.caption(hands + hold_note)

        with result_col:
            st.markdown("### Recognition result")

            if not running:
                prediction_card(
                    None,
                    0.0,
                    "idle",
                    "Camera is off. Start the camera to recognise a sign.",
                )

            elif snapshot and snapshot.stable_label:
                prediction_card(
                    snapshot.stable_label,
                    snapshot.stable_confidence,
                    "confirmed",
                    "Stable over recent frames",
                )

            elif snapshot and snapshot.status == "no_hand":
                prediction_card(
                    None,
                    0.0,
                    "no_hand",
                    "Bring your hand into the frame",
                )

            elif snapshot:
                prediction_card(
                    snapshot.raw_label,
                    snapshot.raw_confidence,
                    "uncertain",
                    "Hold the sign steady",
                )

            else:
                prediction_card(
                    None,
                    0.0,
                    "idle",
                    "Press Start Camera to begin",
                )

            if st.button(
                "Add to sentence",
                type="primary",
                icon=":material/add:",
                key="cap_live",
                disabled=not (
                    snapshot
                    and snapshot.stable_label
                    and ctx.state.playing
                ),
                use_container_width=True,
            ):
                add_recognised(
                    snapshot.stable_label,
                    snapshot.stable_confidence,
                    mode,
                    "live",
                )

            sentence_preview(builder.text)

            space_col, undo_col, clear_col = st.columns(3)

            if space_col.button(
                "Space",
                use_container_width=True,
                key="sp_live",
            ):
                builder.add_space()

            if undo_col.button(
                "Undo",
                use_container_width=True,
                key="del_live",
            ):
                builder.delete_last()

            if clear_col.button(
                "Clear",
                use_container_width=True,
                key="clr_live",
            ):
                builder.clear()

            speech_controls(builder.text, settings)

    results_panel()


def snapshot_tab(mode, builder):
    st.caption(
        "Take a photo and recognise it. Uses the same pipeline and works where live video cannot connect."
    )

    service, error = get_image_service(mode)

    if service is None:
        st.error(error)
        return

    shot = st.camera_input("Take a photo of your sign")

    if not shot:
        return

    try:
        rgb = decode_image(shot.getvalue())
    except ImageValidationError as exc:
        st.error(str(exc))
        return

    output = service.recognize(rgb)

    image_col, result_col = st.columns(
        2,
        gap="large",
    )

    image_col.image(
        output.annotated,
        caption="Detected landmarks",
        use_container_width=True,
    )

    with result_col:
        prediction = output.prediction

        prediction_card(
            prediction.label,
            prediction.confidence,
            prediction.status,
            "Make sure your hand is fully visible and well lit."
            if prediction.status == "no_hand"
            else "",
        )

        if prediction.accepted_label and st.button(
            "Add to sentence",
            icon=":material/add:",
            key="add_snap",
        ):
            add_recognised(
                prediction.accepted_label,
                prediction.confidence,
                mode,
                "snapshot",
            )

            st.toast(f"Added {prediction.accepted_label}")

        sentence_preview(builder.text)


def main():
    settings = session.current_settings()
    mode = st.session_state.get(
        "mode",
        settings["default_mode"],
    )

    heading, back = st.columns([4, 1])

    heading.title("Live Recognition")

    heading.markdown(
        f'<span class="ss-mode-chip">{MODE_LABELS[mode]}</span>',
        unsafe_allow_html=True,
    )

    if back.button(
        "Change mode",
        icon=":material/arrow_back:",
        use_container_width=True,
    ):
        st.switch_page("pages/recognition_mode.py")

    predictor, _, error = get_predictor(mode)

    if predictor is None:
        what = "number" if mode == "number" else "alphabet"

        detail = (
            (error or "")
            + " Number recognition is only available once a numeral model has been trained on your dataset."
            if mode == "number"
            else (error or "")
        )

        empty_state(
            f"The {what} model is not trained yet",
            detail,
            setup_commands(mode),
        )
        return

    builder = get_builder()

    live_tab_view, snapshot_tab_view = st.tabs(
        ["Live stream", "Snapshot mode"]
    )

    with live_tab_view:
        live_tab(
            mode,
            predictor,
            builder,
            settings,
        )

    with snapshot_tab_view:
        snapshot_tab(
            mode,
            builder,
        )


main()
