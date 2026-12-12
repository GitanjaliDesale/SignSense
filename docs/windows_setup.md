# SignSense - Windows setup and run guide (PowerShell + VS Code)

Follow the steps in order. Each step says **what**, **why**, the **command**, the **expected output** and **if it fails**.
All commands are for **Windows PowerShell** (the terminal inside VS Code is fine).

---
## STEP 1: Prerequisites
**What:** install Python, VS Code and Git. **Why:** Python runs the code, VS Code is the editor, Git uploads to GitHub.

| Software | Get it from | Notes |
|---|---|---|
| Python **3.11** (3.10-3.12 also fine) | https://www.python.org/downloads/windows/ | Tick **"Add python.exe to PATH"** in the installer |
| VS Code | https://code.visualstudio.com/ | Extensions: **Python** and **Pylance** (Microsoft) |
| Git | https://git-scm.com/download/win | Default options are fine |

Check them:
```powershell
python --version
git --version
code --version
```
**Expected:** `Python 3.11.x`, `git version 2.x`, a VS Code version number.
**If `python` is not recognised:** reinstall Python and tick *Add to PATH*, or try `py --version` and use `py` instead of `python` below. Close and reopen PowerShell after installing.

---
## STEP 2: Project setup
**What:** open the project folder and create a private Python environment. **Why:** keeps this project's libraries separate from everything else.
```powershell
cd C:\path\to\SignSense      # the folder that contains app.py
code .                       # opens it in VS Code (optional)
python -m venv .venv
```
**Expected:** a new `.venv` folder appears. No other output.
**If it fails:** make sure you are inside the folder (`dir` should list `app.py`).

---
## STEP 3: Activate the environment
```powershell
.\.venv\Scripts\Activate.ps1
```
**Expected:** the prompt starts with `(.venv)`. Confirm with `python -c "import sys; print(sys.prefix)"` - the path should end in `.venv`.
**If you see "running scripts is disabled on this system":**
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```
Do this activation again every time you open a new terminal.

---
## STEP 4: Install dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements-train.txt
```
**What the main libraries do:** `mediapipe` finds hands and landmarks; `scikit-learn` provides Random Forest and SVM; `tensorflow-cpu` trains the ANN; `streamlit` is the web app; `streamlit-webrtc` streams the webcam; `plotly` draws charts; `pytest` runs tests.
**Expected:** ends with `Successfully installed ...` (5-10 minutes).
**Python 3.13 note:** every package here supports 3.13 except possibly TensorFlow (needs 2.20+). 3.11 or 3.12 is the safest choice if you can install one alongside (`py -3.12 -m venv .venv`).
**If TensorFlow fails to install:** the app and the other models do not need it. Use `pip install -r requirements.txt pytest` and train the ANN with `--ann-backend sklearn` (Step 7); the report records which backend was used.
**Check everything:** `python -m training.check_setup`

---
## STEP 5: Dataset preparation
**What:** get an ISL alphabet image dataset and put one folder per letter under `dataset\raw`. **Why:** the models learn from labelled examples.

1. Read **dataset\README.md** - it explains how to choose and verify a dataset (it must be Indian Sign Language, not American; check the licence; look at real images per letter).
2. Download it (usually from Kaggle; you need a free account) and extract it.
3. Arrange it so it looks like:
```
SignSense\dataset\raw\A\img001.jpg
SignSense\dataset\raw\A\img002.jpg
SignSense\dataset\raw\B\...
```
4. Download MediaPipe's hand model (once):
```powershell
python -m training.download_hand_model
```
**Expected:** `Saved ...\models\hand_landmarker.task (7.x MB)`. If the download is blocked, open the URL printed by the script in a browser and save the file at that path.
5. Verify the dataset:
```powershell
python -c "from src.data.dataset_validation import validate_raw_dataset as v; r=v('dataset/raw'); print(r.class_counts); print(*r.warnings, sep='\n')"
```
**Expected:** a dictionary of image counts per letter. Warnings list missing letters or letters with too few images.
**Missing classes:** nothing to fix - they are automatically marked **unsupported** in the app. Do not rename other folders to fill gaps.

---
## STEP 6: Feature extraction
**What:** every image goes through MediaPipe, which returns **21 landmarks per hand** (wrist, then 4 joints per finger), each with x, y, z. We subtract the wrist position and divide by hand size so the numbers do not depend on where the hand is or how big it appears, add fingertip distances and hand-presence flags, and get **149 numbers per image** (two hand slots).
```powershell
python -m training.train_all --stage extract
```
**Expected:** progress lines like `300 / 4200`, then `Saved N feature vectors to ...\dataset\processed\features.npz`. Images where no hand is found are skipped and counted per class in `dataset\processed\extraction_report.json`.
**If it says "hand model not found":** repeat the download in Step 5. **If almost every image has no hand:** the dataset images may be too small/cropped or not hands - inspect some.

---
## STEP 7: Model training
```powershell
python -m training.train_all --stage train --dataset-name "NAME OF YOUR DATASET"
```
(Without TensorFlow add `--ann-backend sklearn`. Add `--fast` ONLY for a quick smoke test - never for real results.)

**What happens:** exact duplicates are removed -> stratified 70/15/15 train/validation/test split (seed 42) -> Random Forest and SVM are tuned with 3-fold cross-validation on the training split -> the ANN is tuned on the validation split -> the best model is chosen by validation macro-F1 -> all three are scored once on the untouched test split.
**Saved to:** `models\` (`random_forest.joblib`, `svm.joblib`, `ann.joblib`, `best_model.joblib`, `label_encoder.joblib`, `feature_config.json`, `model_metadata.json`) and `results\` (`metrics.json`, `dataset_summary.json`, `confusion_matrix_*.png`).
**Time:** minutes to an hour depending on dataset size.
**Verify:**
```powershell
dir models
python -m training.check_setup
```

---
## STEP 8: Model evaluation
Evaluation already ran in Step 7. Read the results:
```powershell
python -c "import json; r=json.load(open('results/metrics.json')); [print(k, round(m['accuracy'],4), round(m['f1_macro'],4), round(m['inference_ms'],2),'ms') for k,m in r['models'].items()]; print('best:', r['best_model'])"
```
- **Accuracy** share of test images classified correctly.
- **Precision** when the model says "B", how often it is right. **Recall** of all real "B"s, how many it found. **F1** combines both; **macro** averages letters equally, **weighted** by letter frequency.
- **Confusion matrix** rows = true letter, columns = predicted; off-diagonal cells show which letters get mixed up (open the PNGs in `results\`).
- **Training / inference time** how long fitting took, and the average time to classify one sample.
- **Best model:** highest validation macro-F1 (ties go to the faster model); explained on the Model Performance page.
**If accuracy looks suspiciously perfect (>99%):** the dataset probably contains near-identical copies of the same photos in train and test. Say so in your report; do not present it as real-world accuracy.

---
## STEP 9: Start the web application
```powershell
streamlit run app.py
```
**Expected:** `Local URL: http://localhost:8501` and your browser opens it. Stop with **Ctrl+C**.
**If the port is busy:** `streamlit run app.py --server.port 8502`. **If `streamlit` is not recognised:** the environment is not active (Step 3).

---
## STEP 10: Test the features
1. **Webcam:** *Live Recognition* -> expand nothing, press **START** -> choose **Allow** when Chrome/Edge asks for the camera. (Works on `localhost` and HTTPS only.)
2. **Predictions:** show a sign about 40-60 cm from the camera in good light. The big letter and confidence bar update; low confidence shows amber.
3. **Sentences:** press **Capture letter** for each sign, **Space** between words, **Delete** / **Clear** to fix. Optional *Auto-capture*: hold a sign ~1.2 s.
4. **Speech:** *Sentence Builder* -> **Speak** / **Stop**. Uses your browser's voices.
5. **Upload:** *Image Recognition* -> drop a JPG/PNG -> **Recognize sign**.
6. **Metrics:** *Model Performance* -> pick a model for its confusion matrix.
If the stream will not connect, use **Snapshot mode** (same model, one photo at a time).

---
## STEP 11: Automated tests
```powershell
python -m pytest -v
```
**Expected:** a list of tests ending in `68 passed, 1 skipped` (the skipped one needs TensorFlow; it runs automatically if installed). Tests use generated fixtures and never your real dataset. See `docs\testing.md`.
**If a test fails:** read the `E` lines under the failing test; they say what differed.

---
## STEP 12: GitHub
```powershell
git init
git add .
git status          # check: no .venv, no dataset\raw, no secrets
git commit -m "SignSense: ISL alphabet recognition"
git branch -M main
```
Create an empty repository named `SignSense` on https://github.com/new (no README), then:
```powershell
git remote add origin https://github.com/YOUR-USERNAME/SignSense.git
git push -u origin main
```
**Size:** GitHub rejects files over 100 MB. Check `dir models`. If `random_forest.joblib` is large, delete it from `models\` before committing (the app only needs `best_model.joblib`, `label_encoder.joblib`, `model_metadata.json`, `feature_config.json`, `hand_landmarker.task`) or use Git LFS (`git lfs install; git lfs track "models/*.joblib"`).
**If push asks for a password:** use a Personal Access Token (GitHub -> Settings -> Developer settings) or sign in through the browser prompt.

---
## STEP 13: Deployment (Streamlit Community Cloud)
1. Go to https://share.streamlit.io, sign in with GitHub.
2. **Create app** -> choose your repository, branch `main`, **Main file path: `app.py`**.
3. **Advanced settings** -> Python version **3.11**.
4. (Only if live streaming fails across networks) add TURN credentials under **Secrets**:
```toml
[turn]
urls = "turn:YOUR-TURN-SERVER:3478"
username = "..."
credential = "..."
```
5. **Deploy.** First build takes several minutes. `requirements.txt` and `packages.txt` are used automatically.
**Troubleshooting:** *ModuleNotFoundError* -> package missing in `requirements.txt`; *libGL.so.1 not found* -> `packages.txt` must contain `libgl1`; *Models are not trained yet* -> the files in `models\` were not committed; *out of memory* -> use a smaller model file.

---
## STEP 14: Verify the deployed app
Open the public URL and tick each:
- [ ] Home loads; sidebar lists 7 pages; no horizontal scroll on your phone
- [ ] Model Performance shows the same numbers as your local `results\metrics.json`
- [ ] Image Recognition: valid JPG gives a prediction; a `.gif` or corrupt file gives a clear error
- [ ] Live Recognition: START -> camera permission prompt -> video with landmarks -> letter appears
- [ ] No hand in view shows "No hand detected"
- [ ] Capture letter / Space / Delete / Clear work; holding a sign adds it once
- [ ] Speak, Stop and Copy work (on your phone too)
- [ ] Snapshot mode works even if the live stream does not
Write down anything that fails in `docs\testing.md` (manual tests M01-M11). Do not claim a feature works until you have seen it work.

---
## Common errors
| Message | Fix |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run commands from the project root, and use `python -m training.train_all`, not `python training\train_all.py` |
| `HandModelMissingError` | `python -m training.download_hand_model` |
| `ModelNotFoundError` | Run Step 7 |
| `DatasetNotFoundError` | Check the `dataset\raw\<LETTER>\` layout (Step 5) |
| Camera black / no prompt | Another app uses the camera, or permission was blocked (lock icon in address bar) |
