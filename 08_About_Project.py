import streamlit as st

from config import APP_SUBTITLE, MODEL_PATH
from ui import page_header

page_header(
    "PROJECT NOTES",
    "About BioSound AI",
    "A college-level prototype for exploring machine learning, soundscapes, and biodiversity monitoring.",
)

st.markdown(
    """
    ### Project purpose

    BioSound AI is an educational acoustic-monitoring prototype. It connects sound upload,
    audio feature extraction, an optional CNN classifier, and SQLite-backed biodiversity
    summaries. It is designed to teach the workflow and make model limitations visible.

    ### Processing architecture

    `Audio upload → validation → mono/resampling → light spectral noise reduction → log-mel spectrogram → CNN → top-k scores → observation history`

    Librosa also extracts MFCCs for visualization and exploratory K-Means clustering.
    The SQLite store holds metadata and prediction records, not uploaded audio payloads.
    """
)

if MODEL_PATH.is_file():
    st.success("A trained-model checkpoint is present. Uploaded audio will use the CNN.")
else:
    st.warning(
        "No trained BirdCLEF model weights are installed. Identification uses a clearly "
        "labelled deterministic demonstration result; it is not a real bird prediction."
    )

st.markdown(
    """
    ### Train a model with BirdCLEF

    1. Create an account and accept the terms for the [BirdCLEF 2024 Kaggle dataset](https://www.kaggle.com/competitions/birdclef-2024/data) or [BirdCLEF 2022](https://www.kaggle.com/competitions/birdclef-2022/data).
    2. Download the dataset yourself and extract it locally. Do not commit the audio or Kaggle credentials.
    3. Locate `train_metadata.csv` and the matching `train_audio` directory.
    4. Start with a small number of common classes on a machine with enough RAM and disk space.
    5. From the project directory, run:

       `python train_model.py --metadata data/birdclef-2024/train_metadata.csv --audio-dir data/birdclef-2024/train_audio --epochs 12 --max-classes 30`

    The trainer filters rare labels, uses a stratified validation split, saves its state
    dictionary to `models/birdcnn_v1.pt`, and writes the matching label list to
    `models/class_labels.json`. Point the app at those files only after evaluating the
    model on held-out audio. Results vary by dataset, class balance, microphone, background
    noise, location, and season.
    """
)

st.markdown(
    """
    ### Responsible use

    Acoustic predictions are hypotheses, not proof of species presence or absence.
    Background calls, overlapping species, recording conditions, geography, and model
    training bias can all affect a result. Verify important observations with an expert or
    an established local survey protocol. Do not use this demo as a substitute for
    conservation assessment.

    The included audio sample is a synthetic chirp used to exercise the upload and plotting
    pipeline. Seeded dashboard entries are explicitly marked demo data and are not field
    observations. Species-card photographs load from Unsplash when online.
    """
)
