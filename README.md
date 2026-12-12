# SignSense
### Indian Sign Language Recognition System

SignSense is a machine-learning-based application for recognizing supported Indian Sign Language (ISL) hand signs. It combines computer vision, hand landmark detection, and trained classification models to recognize alphabet and number signs through a webcam or uploaded images.

The application provides an interactive interface for practicing signs, building sentences, viewing recognition history, and exploring model performance.

## Features

- **Alphabet Recognition:** Recognizes supported static ISL alphabet signs.
- **Number Recognition:** Provides a separate recognition mode for supported number signs.
- **Live Recognition:** Detects and classifies hand signs through a webcam.
- **Image Recognition:** Accepts uploaded hand-sign images for prediction.
- **Hand Landmark Detection:** Uses MediaPipe to detect and extract hand landmarks.
- **Sentence Builder:** Combines recognized letters into words and sentences, with editing controls.
- **Text-to-Speech:** Reads constructed text aloud.
- **Practice Module:** Provides an interface for practicing sign recognition.
- **Analytics:** Displays recognition statistics and model performance visualizations.
- **History:** Maintains records of recognition activity.
- **User Accounts:** Includes authentication, profile management, and application settings.
- **Theme Support:** Offers light and dark interface themes.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Streamlit |
| Computer Vision | MediaPipe, OpenCV |
| Machine Learning | Scikit-learn, TensorFlow/Keras |
| Data Processing | NumPy, Pandas |
| Visualization | Plotly, Matplotlib, Seaborn |
| Model Serialization | Joblib |
| Database | SQLite, SQLAlchemy |
| Authentication | Bcrypt |
| Live Camera | Streamlit-WebRTC |

## Machine Learning

SignSense uses MediaPipe Hand Landmarker to detect hand landmarks and extract numerical features for classification.

The alphabet recognition pipeline evaluates three machine-learning approaches:

- Random Forest
- Support Vector Machine (SVM)
- Artificial Neural Network (ANN)

**Selected alphabet model: SVM**

The SVM model was selected as the primary alphabet recognition model based on its strongest classification performance in the evaluated models.

### Alphabet Model Evaluation

| Model | Test Accuracy | Test Macro F1 |
|---|---:|---:|
| Random Forest | 99.00% | 99.02% |
| SVM | **99.14%** | **99.17%** |
| ANN | 98.81% | 98.86% |

These results represent the project's evaluated test split. They should not be interpreted as a guarantee of accuracy across all signers, camera conditions, backgrounds, or real-world environments.

The number recognition mode uses a separate model directory and its own trained artifacts.

## System Architecture

The recognition workflow follows this pipeline:

```text
Webcam / Uploaded Image
          |
          v
   Image Processing
          |
          v
 MediaPipe Hand Detection
          |
          v
  Landmark Extraction
          |
          v
   Feature Extraction
          |
          v
  Trained ML Classifier
          |
          v
 Prediction and Confidence
          |
          v
 Recognition Interface
          |
          v
 Sentence Builder / Speech
```

Alphabet and number recognition maintain separate model artifacts to keep their training and inference pipelines independent.

## Project Structure

```text
SignSense/
│
├── app.py
├── assets/
│   └── css/
│
├── data/
│
├── dataset/
│   ├── README.md
│   └── (local training datasets)
│
├── docs/
│
├── models/
│   ├── svm.joblib
│   ├── best_model.joblib
│   ├── label_encoder.joblib
│   ├── feature_config.json
│   ├── model_metadata.json
│   ├── hand_landmarker.task
│   └── numbers/
│       └── (number recognition models)
│
├── pages/
│
├── results/
│   └── (model evaluation results)
│
├── src/
│   ├── data/
│   ├── models/
│   ├── services/
│   ├── ui/
│   └── vision/
│
├── tests/
├── training/
│
├── .gitignore
├── packages.txt
├── requirements.txt
└── README.md
```

## Installation and Setup

### Prerequisites

- Python installed on your system
- Git
- A webcam for live recognition (optional if using image uploads)

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd SignSense
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

```text
http://localhost:8501
```

Allow camera access when prompted to use live recognition.

## Model and Dataset Information

The repository includes the trained model artifacts required for inference, including the selected alphabet model, number recognition artifacts, label encoders, model metadata, and MediaPipe hand-landmarker file.

Training datasets and intermediate processed data are kept outside the Git repository to avoid unnecessarily large uploads.

For model training or dataset preparation, refer to the scripts in `training/` and the dataset guidance in `dataset/README.md`.

## Testing

Run the test suite using:

```bash
python -m pytest -v
```

## Deployment

SignSense is designed to run using Streamlit and can be deployed through Streamlit Community Cloud.

Deployment requires:

- The GitHub repository
- `app.py` as the application entry point
- Dependencies listed in `requirements.txt`
- System packages listed in `packages.txt`
- Required trained model artifacts committed to the repository

Live webcam streaming over hosted environments may depend on WebRTC network and STUN/TURN connectivity. Image-based recognition provides an alternative when live streaming is unavailable.

## Limitations

- Recognition is limited to the static signs represented by the trained classes.
- Motion-dependent signs and continuous sign-language conversations are not supported.
- Recognition performance can vary with hand orientation, lighting, camera quality, background, and signer differences.
- Model evaluation results depend on dataset quality and the evaluation methodology.
- The application does not interpret ISL grammar or translate unrestricted conversations.

## Future Enhancements

- Recognition of motion-dependent signs using sequence-based models.
- Expansion of the dataset with more signers and environmental variations.
- Improved signer-independent recognition.
- Mobile and edge-device deployment.
- Extended sign-language vocabulary and sentence-level interpretation.

## References

- [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Streamlit-WebRTC](https://github.com/whitphx/streamlit-webrtc)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [ISLRTC – Indian Sign Language Research and Training Centre](https://islrtc.nic.in/)