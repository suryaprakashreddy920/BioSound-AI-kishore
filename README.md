# BioSound AI

**AI-Powered Biodiversity & Wildlife Sound Monitoring System**

BioSound AI is a responsive, wildlife-themed Streamlit application for exploring bird-call audio, spectrograms, experimental species classifiers, and biodiversity observations. It uses Python, Librosa, PyTorch, scikit-learn, NumPy, Pandas, Matplotlib, Plotly, and SQLite.

> **Responsible-use notice:** Predictions are acoustic hypotheses, not confirmed sightings. Automated labels can be wrong because of geography, season, overlapping calls, background noise, recording equipment, and model bias. Verify important records with a qualified local ornithologist or a validated survey protocol. This demo is not a conservation assessment.

## Features

- Ten connected sections: Home, Dashboard, Upload Audio, AI Bird Identification, Audio Spectrogram Analysis, Biodiversity Analytics, Species Explorer, Recording History, Reports, and About Project.
- Upload WAV, MP3, or FLAC recordings up to 25 MB and 120 seconds; preview playback, duration, sample rate, file size, and waveform.
- Mono conversion, finite-value validation, optional light spectral noise reduction, log-mel spectrograms, MFCC features, frequency plots, and K-Means sound-pattern grouping.
- A compact PyTorch CNN architecture and BirdCLEF training script. When a trained checkpoint is installed, the app displays model scores and top candidates.
- Honest demonstration mode when there are no compatible model weights. Demo labels and confidence scores are synthetic and are never presented as real model predictions.
- Local SQLite observation history, species cards, biodiversity charts, date filters, and CSV/text report downloads. Seeded dashboard entries are explicitly labelled synthetic demo data.
- Uploaded audio is analyzed in memory and is not stored by the app; SQLite stores recording metadata, labels, and MFCC summary vectors. The included example sound is computer-generated, not a field recording.

## Run locally

Python 3.10 or newer is recommended. A recent CPU or CUDA-capable PyTorch build can be used; the project runs its demo mode without a downloaded classifier checkpoint.

### Windows PowerShell

```powershell
cd "C:\path\to\BioSound-AI"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python utils\create_demo_audio.py
streamlit run app.py
```

### macOS / Linux

```bash
cd BioSound-AI
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python utils/create_demo_audio.py
streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). MP3 decoding may require a system FFmpeg installation, depending on the platform and Librosa/audio backend.

On Windows, if a trained-model run reports a PyTorch DLL-load error, install the Microsoft Visual C++ 2015–2022 x64 Redistributable and restart the terminal. The interface can still use its labelled demo mode when the optional trained weights or working PyTorch runtime are unavailable.

## Deploy to Streamlit Community Cloud

1. Create a private GitHub repository and upload the contents of this project folder. Keep `.gitignore`; do not upload `.venv/`, `data/biosound.sqlite3`, BirdCLEF datasets, trained model weights, or credentials. The included synthetic WAV is safe to include.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub. If the repository is private, connect the GitHub account under **Settings → Linked accounts** and authorize access to that repository.
3. Select **Create app → Yup, I have an app**, then select the repository, its `main` branch, and `app.py`.
4. In **Advanced settings**, choose Python 3.11, then deploy. Community Cloud will provide the public `*.streamlit.app` URL when startup succeeds.

The hosted app starts with synthetic demo predictions unless compatible model weights are deliberately supplied. SQLite data lives on the host and may reset when the app is restarted; do not rely on it for durable or shared observation storage. Uploaded recordings are processed in memory and are not saved by the app.

The app creates `data/biosound.sqlite3` on first launch and inserts a small synthetic sample history once. Use **Recording history** and **Reports** to inspect and export it. Delete the local SQLite file only if you intentionally want to reset local demo history.

## Train on BirdCLEF 2022 / 2024

1. Use the official [BirdCLEF 2024 Kaggle competition](https://www.kaggle.com/competitions/birdclef-2024/data) or [BirdCLEF 2022 Kaggle competition](https://www.kaggle.com/competitions/birdclef-2022/data). Review and accept the dataset's current license and competition terms.
2. Download and extract the audio and `train_metadata.csv` yourself. Kaggle credentials are not needed by the application and must not be committed.
3. Install optional training dependencies with `pip install -r requirements-training.txt`.
4. Place the extracted dataset under `data/`, for example `data/birdclef-2024/train_audio/` and `data/birdclef-2024/train_metadata.csv`.
5. Start with a smaller experiment. Training can consume significant CPU/GPU time, RAM, and disk space; feature caching can use considerable storage.

```powershell
python train_model.py `
  --metadata data\birdclef-2024\train_metadata.csv `
  --audio-dir data\birdclef-2024\train_audio `
  --epochs 12 `
  --max-classes 30 `
  --max-samples-per-class 300
```

The script filters rare classes, performs a stratified validation split, caches log-mel features in `data/feature_cache/`, and writes `models/birdcnn_v1.pt` plus `models/class_labels.json`. The app only loads a weight-only PyTorch state dictionary with `weights_only=True`. The hosted demo uses the synthetic prediction mode unless compatible weights and PyTorch are installed. Evaluate a checkpoint on held-out recordings and across locations/seasons before interpreting its scores. The sample training script is a baseline, not a claim of validated field performance.

To fine-tune the CNN feature extractor on a second BirdCLEF release or a curated local bird dataset, pass an existing compatible BioSound checkpoint:

```powershell
python train_model.py `
  --metadata data\birdclef-2022\train_metadata.csv `
  --audio-dir data\birdclef-2022\train_audio `
  --pretrained-checkpoint models\birdcnn_v1.pt `
  --epochs 8 `
  --max-classes 30
```

This reuses matching convolutional feature weights and trains a fresh species-classification head. Both train and validation examples must belong to the new dataset; compare this result against a from-scratch baseline to detect negative transfer.

BirdCLEF metadata class names depend on the competition release. The trainer uses `common_name` when available, otherwise `primary_label`; labels that remain taxonomy codes may need a taxonomy mapping before a polished deployment.

## Project layout

```text
BioSound-AI/
├── app.py
├── analytics.py
├── audio_processing.py
├── config.py
├── database.py
├── model.py
├── prediction.py
├── train_model.py
├── ui.py
├── visualization.py
├── requirements.txt
├── README.md
├── assets/
│   └── style.css
├── models/
│   └── bird_cnn.py
├── data/
│   └── synthetic_demo_chirp.wav  (generated locally)
├── pages/
│   ├── 01_Dashboard.py
│   ├── 02_Upload_Audio.py
│   ├── identification.py
│   ├── 03_Audio_Analysis.py
│   ├── 04_Biodiversity_Analytics.py
│   ├── 05_Species_Explorer.py
│   ├── 06_Recording_History.py
│   ├── 07_Reports.py
│   └── 08_About_Project.py
└── utils/
    ├── create_demo_audio.py
    └── formatting.py
```

Species-card photographs are loaded from Unsplash when online; core app functionality does not depend on those images. Add licensed local assets to `assets/` if the app must run offline.

## Database and privacy

SQLite is local to the machine running Streamlit. The database stores species metadata, recording session details, dates, durations, file sizes, prediction labels/scores, model versions, source mode, and compact MFCC summary vectors. Uploaded sound files themselves are not persisted. Protect the host and database file as you would any locally stored observation data; use only recordings you have permission to analyze.

To reset only your local demo history, stop Streamlit and remove `data/biosound.sqlite3` (and its `-wal` / `-shm` companions if present); the next start will create a fresh database.

## Deploy to Google Cloud Run

The included `Dockerfile` packages Streamlit for Cloud Run. From an authenticated Google Cloud CLI with billing enabled for the selected project:

```powershell
gcloud run deploy biosound-ai `
  --source . `
  --region asia-south1 `
  --allow-unauthenticated `
  --port 8080 `
  --memory 2Gi `
  --cpu 2 `
  --timeout 300 `
  --max 2 `
  --set-env-vars PORT=8080
```

Cloud Run prints the public HTTPS service URL after deployment. This is a public demo service; anyone with the URL can access it. The bundled SQLite database is local to a container instance and is not durable or shared across instances. Do not use the demo deployment for important recording storage unless durable storage and appropriate access controls are added. Cloud Run may incur charges; review the current Google Cloud pricing and configure budgets before deployment.

### Deploy from Google Cloud Shell without GitHub

1. Sign in to Google Cloud Console, create/select a project, enable 2-Step Verification, and enable billing for the project. Review pricing and budget alerts first.
2. Open Cloud Shell in the console and upload `BioSound-AI-cloudrun.zip` from this workspace using the Cloud Shell upload button.
3. In Cloud Shell, run:

   ```bash
   unzip -o BioSound-AI-cloudrun.zip
   cd biosound-ai
   gcloud run deploy biosound-ai --source . --region asia-south1 --allow-unauthenticated --port 8080 --memory 2Gi --cpu 2 --timeout 300 --max 2
   ```

4. Confirm any API enablement prompts. Cloud Run prints the public HTTPS URL after a successful deployment.

Unauthenticated access makes the demo publicly reachable. Do not upload private recordings, credentials, or sensitive data to this sample deployment.
