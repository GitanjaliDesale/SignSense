# Architecture

| Layer | Module | Responsibility |
|---|---|---|
| Vision | `src/vision/hand_detector.py` | MediaPipe HandLandmarker (image or video mode), landmark drawing |
| Vision | `src/vision/image_processor.py` | upload validation, safe decoding, resize |
| Vision | `src/vision/webcam.py` | `recv()` per video frame in a worker thread; thread-safe snapshot + capture queue |
| Data | `src/data/feature_extraction.py` | the **only** landmark -> feature function (149-d) |
| Data | `dataset_validation.py`, `dataset_loader.py`, `preprocessing.py` | layout checks, feature cache, dedupe, stratified split |
| Models | `train_*.py`, `evaluate.py`, `model_loader.py`, `predict.py` | train, score, persist, infer |
| Services | `recognition_service.py` | `RecognitionService`, `PredictionSmoother`, `AutoCapture` |
| Services | `sentence_service.py`, `speech_service.py` | text editing; browser speech/copy component |
| UI | `app.py`, `pages/`, `src/ui/` | navigation, pages, CSS, cached resources |

Design rules: training never runs at app start-up (models load from `models/` via `st.cache_resource`); the same
`build_feature_vector` serves training, upload, snapshot and live frames, and the saved metadata stores the feature
dimension so a mismatch fails loudly; the web app has no TensorFlow dependency.

Live data flow: browser camera -> WebRTC -> `SignSenseProcessor.recv` (thread) -> annotated frame back to the browser;
a Streamlit fragment polls `snapshot()` every 0.4 s for the letter panel and drains the auto-capture queue.
