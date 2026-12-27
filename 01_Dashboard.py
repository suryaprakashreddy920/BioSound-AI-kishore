import streamlit as st

from analytics import biodiversity_metrics, observation_trend, species_counts
from database import get_recordings, get_species
from ui import page_header
from utils.formatting import format_duration
from visualization import monthly_trend_figure, species_distribution_figure, trend_figure

recordings = get_recordings()
species = get_species()
metrics = biodiversity_metrics(recordings, len(species))

page_header(
    "MONITORING OVERVIEW",
    "Biodiversity dashboard",
    "A field-station snapshot of recordings, identified labels, and observation activity.",
)

if metrics["demo_recordings"]:
    st.info(
        f"{metrics['demo_recordings']} seeded records are synthetic demonstration data. "
        "They are not confirmed field sightings."
    )

metric_columns = st.columns(4)
metric_columns[0].metric("Audio recordings", f"{metrics['total_recordings']:,}")
metric_columns[1].metric("Species observed", f"{metrics['species_observed']:,}")
metric_columns[2].metric("Total observations", f"{metrics['observations']:,}")
metric_columns[3].metric("Biodiversity index", f"{metrics['biodiversity_index']:.1f}/100")
st.caption("Scaled Shannon diversity indicator for this demo; it is not a formal conservation assessment.")

left, right = st.columns([1.15, 0.85])
with left:
    st.plotly_chart(
        species_distribution_figure(species_counts(recordings)),
        width="stretch",
        config={"displayModeBar": False},
    )
with right:
    st.plotly_chart(
        trend_figure(observation_trend(recordings, frequency="D"), period="day"),
        width="stretch",
        config={"displayModeBar": False},
    )

st.plotly_chart(
    monthly_trend_figure(observation_trend(recordings, frequency="M")),
    width="stretch",
    config={"displayModeBar": False},
)

st.markdown('<div class="panel-heading">RECENT DETECTIONS</div>', unsafe_allow_html=True)
if recordings.empty:
    st.info("No recordings yet. Upload an audio clip to get started.")
else:
    recent = recordings.head(8).copy()
    recent["duration"] = recent["duration_seconds"].map(format_duration)
    recent["confidence"] = (recent["confidence"] * 100).round(1).astype(str) + "%"
    st.dataframe(
        recent[
            ["uploaded_at", "predicted_species", "confidence", "duration", "prediction_mode", "filename"]
        ].rename(
            columns={
                "uploaded_at": "Recorded",
                "predicted_species": "Species label",
                "confidence": "Score",
                "duration": "Length",
                "prediction_mode": "Source",
                "filename": "Recording",
            }
        ),
        width="stretch",
        hide_index=True,
    )
