"""Shared webcam (WebRTC) setup used by Live Recognition and Practice."""
from __future__ import annotations

import streamlit as st


def rtc_configuration() -> dict:
    """Return STUN configuration plus an optional TURN server from Streamlit secrets."""
    servers = [{"urls": ["stun:stun.l.google.com:19302"]}]
    try:
        turn = st.secrets.get("turn")
        if turn:
            servers.append(
                {
                    "urls": [turn["urls"]],
                    "username": turn["username"],
                    "credential": turn["credential"],
                }
            )
    except Exception:
        pass
    return {"iceServers": servers}


def start_camera(
    key: str,
    predictor,
    facing: str = "user",
    desired_playing_state=None,
    show_controls: bool = True,
):
    """Render the WebRTC camera and return its context.

    Live Recognition supplies ``desired_playing_state`` and renders its own
    Start/Stop buttons. Practice leaves it unset and keeps the library controls.
    Setting the desired state to False stops the WebRTC session and releases the
    browser's active camera track through the component's normal shutdown path.
    """
    try:
        from streamlit_webrtc import WebRtcMode, webrtc_streamer
        from src.vision.webcam import SignSenseProcessor
    except ImportError:
        st.error("The camera component is not installed. Run: pip install -r requirements.txt")
        return None

    context = webrtc_streamer(
        key=key,
        mode=WebRtcMode.SENDRECV,
        rtc_configuration=rtc_configuration(),
        media_stream_constraints={
            "video": {
                "width": {"ideal": 640},
                "height": {"ideal": 480},
                "facingMode": {"ideal": facing},
            },
            "audio": False,
        },
        video_processor_factory=lambda: SignSenseProcessor(predictor),
        async_processing=True,
        desired_playing_state=desired_playing_state,
        media_toggle_controls=show_controls,
        video_html_attrs={
            "style": {"width": "100%", "borderRadius": "14px"},
            "controls": False,
            "autoPlay": True,
            "muted": True,
            "playsInline": True,
        },
    )

    # Do not show a startup warning before the user has pressed Start in Live Recognition.
    if not context.state.playing and desired_playing_state is not False:
        with st.expander("Camera not starting?"):
            st.markdown(
                "- Press **START** and allow camera access when prompted.\n"
                "- Camera access requires HTTPS or localhost.\n"
                "- Close other applications using the camera.\n"
                "- Check camera permissions in your browser.\n"
                "- Some networks block live video; try Snapshot mode."
            )
    return context
