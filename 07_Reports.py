from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from analytics import biodiversity_metrics, species_counts
from database import get_recordings, get_species
from ui import page_header
from utils.formatting import format_duration

page_header(
    "DATA EXPORT",
    "Reports",
    "Export recording history and a concise biodiversity summary for a class presentation.",
)

recordings = get_recordings()
species = get_species()
if recordings.empty:
    st.info("There are no recordings to include yet.")
    st.stop()

metrics = biodiversity_metrics(recordings, len(species))
counts = species_counts(recordings)
demo_count = metrics["demo_recordings"]
if demo_count:
    st.warning(f"The export includes {demo_count} synthetic demo rows. Filter them out before reporting field results.")

start_date = pd.to_datetime(recordings["uploaded_at"], utc=True).min().date()
end_date = pd.to_datetime(recordings["uploaded_at"], utc=True).max().date()
date_range = st.date_input("Report date range", value=(start_date, end_date))
if isinstance(date_range, tuple) and len(date_range) == 2:
    start, end = date_range
    timestamps = pd.to_datetime(recordings["uploaded_at"], utc=True)
    report_rows = recordings[
        (timestamps.dt.date >= start) & (timestamps.dt.date <= end)
    ].copy()
else:
    report_rows = recordings.copy()

if report_rows.empty:
    st.info("No observations fall within the selected dates.")
    st.stop()

report_metrics = biodiversity_metrics(report_rows, len(species))
report_counts = species_counts(report_rows)
metric_columns = st.columns(3)
metric_columns[0].metric("Recordings in report", report_metrics["total_recordings"])
metric_columns[1].metric("Species labels", report_metrics["species_observed"])
metric_columns[2].metric("Diversity indicator", f"{report_metrics['biodiversity_index']:.1f}/100")

st.dataframe(
    report_counts.rename(
        columns={
            "predicted_species": "Species label",
            "prediction_mode": "Source",
            "observations": "Recordings",
        }
    ),
    width="stretch",
    hide_index=True,
)

download_rows = report_rows.copy()
download_rows["duration_seconds"] = download_rows["duration_seconds"].map(format_duration)
download_rows["confidence_percent"] = (download_rows["confidence"] * 100).round(2)
csv_bytes = download_rows[
    [
        "id", "filename", "uploaded_at", "duration_seconds", "sample_rate",
        "predicted_species", "confidence_percent", "model_version",
        "prediction_mode", "feature_cluster", "notes",
    ]
].to_csv(index=False).encode("utf-8-sig")

summary_text = "\n".join(
    [
        "BioSound AI — Biodiversity Observation Summary",
        f"Generated: {datetime.now(UTC).isoformat()}",
        f"Recordings: {report_metrics['total_recordings']}",
        f"Species labels: {report_metrics['species_observed']}",
        f"Normalized Shannon diversity indicator: {report_metrics['biodiversity_index']:.1f}/100",
        f"Synthetic demo records: {report_metrics['demo_recordings']}",
        "",
        "Species distribution:",
        *[
            f"- {row.predicted_species} ({row.prediction_mode}): {row.observations}"
            for row in report_counts.itertuples(index=False)
        ],
        "",
        "Caution: automated predictions and demonstration data are not verified field observations.",
    ]
)
left, right = st.columns(2)
left.download_button(
    "Download observation history (CSV)",
    data=csv_bytes,
    file_name="biosound_observations.csv",
    mime="text/csv",
    type="primary",
    width="stretch",
)
right.download_button(
    "Download recording summary",
    data=summary_text.encode("utf-8"),
    file_name="biosound_summary.txt",
    mime="text/plain",
    width="stretch",
)
