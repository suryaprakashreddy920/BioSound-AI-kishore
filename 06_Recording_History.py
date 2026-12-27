import pandas as pd
import streamlit as st

from database import get_recordings
from ui import page_header
from utils.formatting import format_bytes, format_duration

page_header(
    "OBSERVATION ARCHIVE",
    "Recording history",
    "Search previous uploads and review their labels, confidence scores, and model source.",
)

recordings = get_recordings()
if recordings.empty:
    st.info("No recording history yet. Upload an audio clip to add the first record.")
    st.stop()

search = st.text_input("Search recordings or species", placeholder="Filename or bird name")
source = st.selectbox("Prediction source", ["All sources", "Demo", "Trained model"])
filtered = recordings.copy()
if search.strip():
    match = (
        filtered["filename"].str.contains(search.strip(), case=False, na=False)
        | filtered["predicted_species"].str.contains(search.strip(), case=False, na=False)
    )
    filtered = filtered[match]
if source == "Demo":
    filtered = filtered[filtered["prediction_mode"] == "demo"]
elif source == "Trained model":
    filtered = filtered[filtered["prediction_mode"] == "trained-model"]

st.caption(f"{len(filtered)} of {len(recordings)} recordings")
if filtered.empty:
    st.info("No recordings match these filters.")
else:
    display = filtered.copy()
    display["uploaded_at"] = pd.to_datetime(display["uploaded_at"], utc=True, errors="coerce").dt.strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    display["duration_seconds"] = display["duration_seconds"].map(format_duration)
    display["confidence"] = (display["confidence"] * 100).round(1).astype(str) + "%"
    display["file_size_bytes"] = display["file_size_bytes"].map(format_bytes)
    st.dataframe(
        display[
            [
                "uploaded_at", "filename", "duration_seconds", "sample_rate",
                "predicted_species", "confidence", "model_version",
                "prediction_mode", "file_size_bytes",
            ]
        ].rename(
            columns={
                "uploaded_at": "Uploaded",
                "filename": "Recording",
                "duration_seconds": "Duration",
                "sample_rate": "Sample rate (Hz)",
                "predicted_species": "Species label",
                "confidence": "Score",
                "model_version": "Model version",
                "prediction_mode": "Source",
                "file_size_bytes": "File size",
            }
        ),
        width="stretch",
        hide_index=True,
    )
    for _, row in filtered.head(10).iterrows():
        with st.expander(f"#{row['id']} · {row['filename']}"):
            left, right = st.columns(2)
            left.write(f"**Label:** {row['predicted_species']}")
            left.write(f"**Model:** {row['model_version']} ({row['prediction_mode']})")
            right.write(f"**Duration:** {format_duration(row['duration_seconds'])}")
            right.write(f"**Score:** {row['confidence']:.1%}")
            st.caption(row["notes"] or "No additional notes.")
