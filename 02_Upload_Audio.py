from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import librosa
import numpy as np
import streamlit as st

from analytics import sound_clusters
from audio_processing import (
    AudioValidationError,
    extract_mfcc,
    load_audio,
    make_log_mel,
    reduce_noise,
    to_model_sample_rate,
)
from config import MAX_UPLOAD_MB, MODEL_VERSION, TARGET_SAMPLE_RATE
from database import get_recordings, save_recording
from prediction import predict_species
from ui import page_header
from utils.formatting import format_bytes, format_duration
from visualization import prediction_figure, waveform_figure

page_header(
    "FIELD RECORDING",
    "Upload audio",
    "Inspect a bird-call clip, preview its waveform, and test the acoustic classification pipeline.",
)

st.markdown(
    f'<div class="note-banner">WAV · MP3 · FLAC &nbsp; / &nbsp; {MAX_UPLOAD_MB} MB maximum &nbsp; / &nbsp; {120} seconds maximum</div>',
    unsafe_allow_html=True,
)

sample_path = Path(__file__).resolve().parents[1] / "data" / "synthetic_demo_chirp.wav"
if sample_path.is_file():
    with st.expander("Try the included synthetic sound sample"):
        st.warning("This is a computer-generated chirp for demonstrating the audio tools, not a real bird recording.")
        st.audio(sample_path.read_bytes(), format="audio/wav")

uploaded_file = st.file_uploader(
    "Choose an audio recording",
    type=["wav", "mp3", "flac"],
    max_upload_size=MAX_UPLOAD_MB,
    help="Audio is processed in this app session and not copied to a public folder.",
)
noise_reduction = st.toggle("Apply light spectral noise reduction before classification", value=True)

if uploaded_file is not None:
    audio_bytes = uploaded_file.getvalue()
    signature = hashlib.sha256(audio_bytes).hexdigest()
    try:
        original_audio, original_rate, info = load_audio(uploaded_file.name, audio_bytes)
        preview_columns = st.columns(4)
        preview_columns[0].metric("Duration", format_duration(float(info["duration_seconds"])))
        preview_columns[1].metric("Sample rate", f"{original_rate:,} Hz")
        preview_columns[2].metric("Channels", str(info["channels"]))
        preview_columns[3].metric("File size", format_bytes(int(info["file_size_bytes"])))
        st.audio(audio_bytes, format=f"audio/{uploaded_file.name.rsplit('.', 1)[-1].lower()}")
        st.pyplot(waveform_figure(original_audio, original_rate), width="stretch")
        st.caption(
            f"File: `{info['filename']}` · {original_rate:,} Hz · mono analysis channel"
        )
        if st.button("Process recording", type="primary", width="stretch"):
            with st.spinner("Reducing noise, extracting audio features, and evaluating the classifier…"):
                cleaned = reduce_noise(original_audio) if noise_reduction else original_audio
                model_audio = to_model_sample_rate(cleaned, original_rate)
                log_mel = make_log_mel(model_audio, TARGET_SAMPLE_RATE)
                mfcc = extract_mfcc(model_audio, TARGET_SAMPLE_RATE)
                prediction = predict_species(model_audio, log_mel)
                feature_vector = np.mean(mfcc, axis=1).astype(float)
                try:
                    records = get_recordings()
                    existing_features = []
                    for _, row in records.iterrows():
                        raw_features = row.get("feature_vector_json")
                        if isinstance(raw_features, str) and raw_features:
                            try:
                                existing_features.append(np.asarray(json.loads(raw_features), dtype=float))
                            except (ValueError, TypeError):
                                continue
                    all_features = existing_features + [feature_vector]
                    if len(all_features) >= 2:
                        _, cluster_labels = sound_clusters(all_features)
                        cluster = int(cluster_labels[-1])
                    else:
                        cluster = 0
                except ValueError:
                    cluster = None
                uploaded_at = datetime.now(UTC).isoformat()
                row_id = save_recording(
                    filename=uploaded_file.name,
                    uploaded_at=uploaded_at,
                    duration_seconds=float(info["duration_seconds"]),
                    sample_rate=original_rate,
                    file_size_bytes=len(audio_bytes),
                    predicted_species=prediction["predicted_species"],
                    confidence=float(prediction["confidence"]),
                    model_version=prediction["model_version"] or MODEL_VERSION,
                    prediction_mode=prediction["prediction_mode"],
                    feature_cluster=cluster,
                    feature_vector=feature_vector.tolist(),
                    notes="Automated audio label; verify before using as a wildlife observation.",
                )
                st.session_state["last_analysis"] = {
                    "signature": signature,
                    "filename": info["filename"],
                    "original_audio": original_audio,
                    "original_sample_rate": original_rate,
                    "processed_audio": model_audio,
                    "sample_rate": TARGET_SAMPLE_RATE,
                    "log_mel": log_mel,
                    "mfcc": mfcc,
                    "info": info,
                    "prediction": prediction,
                    "recording_id": row_id,
                }
        analysis = st.session_state.get("last_analysis")
        if analysis and analysis["signature"] == signature:
            prediction = analysis["prediction"]
            st.markdown("---")
            if prediction["prediction_mode"] == "demo":
                st.warning(prediction["status"])
            else:
                st.success(prediction["status"])
            result_left, result_right = st.columns([0.8, 1.2])
            with result_left:
                st.markdown(f"### {prediction['predicted_species']}")
                top_prediction = prediction["top_predictions"][0]
                if top_prediction.get("scientific_name"):
                    st.caption(f"*{top_prediction['scientific_name']}*")
                st.metric("Top candidate score", f"{prediction['confidence']:.1%}")
                st.caption(
                    f"Recording #{analysis['recording_id']} · "
                    f"{prediction['model_version']} · {prediction['prediction_mode']}"
                )
                st.info(prediction["disclaimer"])
            with result_right:
                st.plotly_chart(
                    prediction_figure(prediction["top_predictions"]),
                    width="stretch",
                    config={"displayModeBar": False},
                )
                with st.expander("View candidate names and scores"):
                    st.dataframe(
                        [
                            {
                                "Common name": item["common_name"],
                                "Scientific name": item.get("scientific_name", "Not provided"),
                                "Score": f"{item['probability']:.1%}",
                            }
                            for item in prediction["top_predictions"]
                        ],
                        width="stretch",
                        hide_index=True,
                    )
            st.markdown(
                "Read waveform, mel spectrogram, and MFCC details on the **Spectrogram analysis** page."
            )
    except AudioValidationError as exc:
        st.error(str(exc))
    except (librosa.util.exceptions.ParameterError, OSError, RuntimeError, ValueError) as exc:
        st.error(f"Audio analysis could not be completed: {exc}")
else:
    st.markdown(
        '<div class="empty-state"><div class="empty-icon">♫</div>'
        '<h3>Bring the sound into focus</h3>'
        '<p>Choose a short field recording to see its waveform and explore acoustic features.</p></div>',
        unsafe_allow_html=True,
    )
