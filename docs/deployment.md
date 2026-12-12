# Deployment (GitHub -> Streamlit Community Cloud)

Not yet deployed: no public URL exists. Steps and checks:

1. Train locally; confirm `models/` holds `best_model.joblib`, `label_encoder.joblib`, `model_metadata.json`,
   `feature_config.json`, `hand_landmarker.task`, and `results/` holds `metrics.json` (+ `dataset_summary.json`).
2. Keep every file under 100 MB (GitHub limit). Remove unused large models or use Git LFS
   (`git lfs track "models/*.joblib"`; verify Streamlit Cloud pulls LFS files, otherwise host the file externally and
   download it at start-up).
3. Never commit `dataset/raw`, `.venv`, `.streamlit/secrets.toml` or credentials (`.gitignore` covers these).
4. Push, then at https://share.streamlit.io choose repo, branch, main file `app.py`, Advanced settings -> Python 3.11.
5. `requirements.txt` installs the app; `packages.txt` adds system libraries OpenCV needs (`libgl1`, `libglib2.0-0`).
6. Webcam constraints: browsers require HTTPS (Streamlit Cloud provides it). WebRTC needs STUN; some networks need TURN.
   Add TURN credentials only via Streamlit **Secrets** (`[turn] urls/username/credential`), never in source.
7. Free-tier resources are small and shared; expect low frame rates. Snapshot mode is the reliable fallback.
8. Verify with the checklist in `docs/windows_setup.md` step 14 and record results in `docs/testing.md`.
