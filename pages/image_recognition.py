import streamlit as st

from src.config import MAX_UPLOAD_MB, MODE_LABELS, MODES
from src.ui import session
from src.ui.actions import add_recognised
from src.ui.components import empty_state, notice, prediction_card
from src.ui.resources import get_image_service, get_predictor, setup_commands
from src.vision.image_processor import ImageValidationError, decode_image, validate_upload


def main():
    st.title("Image Upload")
    st.markdown('<p class="ss-lead">Upload a photo of a single sign to see the detected hand and prediction.</p>',
                unsafe_allow_html=True)
    default = session.current_settings()["default_mode"]
    mode = st.radio("Recognition mode", MODES, index=MODES.index(default), horizontal=True,
                    format_func=lambda m: MODE_LABELS[m])
    predictor, _, error = get_predictor(mode)
    if predictor is None:
        empty_state(f"The {mode} model is not trained yet", error or "", setup_commands(mode))
        return
    service, svc_error = get_image_service(mode)
    if service is None:
        empty_state("Hand tracking model missing", svc_error or "", setup_commands("alphabet")[:1])
        return

    upload = st.file_uploader(f"Drop a JPG or PNG here (max {MAX_UPLOAD_MB} MB)", type=["jpg", "jpeg", "png"])
    if upload is None:
        notice("Tip: use a clear, well-lit photo with the whole hand in frame against a plain background.")
        return
    data = upload.getvalue()
    try:
        validate_upload(upload.name, data)
        rgb = decode_image(data)
    except ImageValidationError as exc:
        st.error(str(exc))
        return

    left, right = st.columns(2, gap="large")
    left.image(rgb, caption="Uploaded image", use_container_width=True)
    if not st.button("Recognize sign", type="primary", icon=":material/search:"):
        st.caption("Press the button to run recognition.")
        return
    with st.spinner("Analysing image..."):
        out = service.recognize(rgb)
    right.image(out.annotated, caption=f"{len(out.hands)} hand(s) detected", use_container_width=True)
    p = out.prediction
    if p.status == "no_hand":
        st.warning("No hand was detected. Try a closer, brighter photo with the hand fully visible.")
    prediction_card(p.label, p.confidence, p.status)
    if p.status != "no_hand":
        st.caption("Top guesses: " + ", ".join(f"{l} {c:.0%}" for l, c in p.top_k))
    if p.accepted_label and st.button("Add to sentence", icon=":material/add:"):
        add_recognised(p.accepted_label, p.confidence, mode, "upload")
        st.toast(f"Added {p.accepted_label}")


main()
