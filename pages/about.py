import streamlit as st

from src.ui.components import footer, page_header


def main():
    page_header("About SignSense", "An academic project on recognising Indian Sign Language alphabet signs.",
                eyebrow="Project")
    st.markdown("""
### Problem statement
Many deaf and hard-of-hearing people sign, but most hearing people do not read signs. SignSense explores how
far a lightweight, camera-only machine-learning system can go in recognising isolated ISL alphabet signs.

### Objectives
- Detect hands in real time and extract 21 landmarks per hand.
- Classify landmark features with three algorithms and compare them honestly.
- Let a user build words from captured letters and hear them spoken.
- Make results reproducible: one command trains, evaluates and saves everything.

### Technology
Python, MediaPipe Hand Landmarker, OpenCV, NumPy, pandas, scikit-learn (Random Forest, SVM), TensorFlow/Keras
(ANN), Streamlit, streamlit-webrtc, Plotly, Pillow, pytest.

### Architecture
Camera frame → hand detector → landmarks → `build_feature_vector` → model → prediction with confidence →
smoothing → capture → sentence → browser speech. The same feature function is used in training, upload and
live recognition, so the model always sees identical inputs.

### Methodology
1. Images from a verified ISL dataset are converted to landmark features (149 numbers per sample).
2. Exact duplicates are removed, then a stratified 70/15/15 train/validation/test split is made (fixed seed).
3. Each model is tuned on the training data only; the validation split picks the best model; the test split
   is used once for the reported numbers.
4. The ANN is trained in Keras and exported to NumPy so the web app runs without TensorFlow.

### Limitations
- Recognises isolated, static alphabet signs. It does not translate sentences or understand ISL grammar.
- Signs that depend on motion cannot be recognised reliably from a single frame.
- Accuracy depends on the training dataset, lighting, camera angle and the signer; results on people and
  backgrounds unlike the training data may be much lower than the test score.
- Live streaming over the internet needs a WebRTC connection that some networks block; Snapshot mode is the fallback.

### Future scope
Word and phrase recognition with sequence models, motion-dependent letters, user calibration, more signers
and backgrounds, and a mobile-friendly offline build.
""")
    footer()


main()
