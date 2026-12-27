import json

import numpy as np
import pandas as pd
import streamlit as st

from analytics import (
    biodiversity_metrics,
    observation_change,
    observation_trend,
    rare_species,
    sound_clusters,
    species_counts,
)
from database import get_recordings, get_species
from ui import page_header
from visualization import cluster_figure, monthly_trend_figure, species_distribution_figure

page_header(
    "ECOLOGICAL TRENDS",
    "Biodiversity analytics",
    "Compare observed labels over time, explore rare detections, and group recordings by MFCC patterns.",
)

recordings = get_recordings()
species = get_species()
if recordings.empty:
    st.info("No observations are available yet. Upload a recording to begin.")
    st.stop()

include_demo = st.toggle(
    "Include seeded demonstration records",
    value=True,
    help="Demo records are synthetic examples and are not confirmed field observations.",
)
filtered = recordings if include_demo else recordings[recordings["prediction_mode"] == "trained-model"]
if filtered.empty:
    st.warning("No trained-model recordings match this filter yet.")
    st.stop()
if include_demo and (filtered["prediction_mode"] == "demo").any():
    st.warning("Synthetic demo entries are included in these charts. They are not confirmed sightings.")

metrics = biodiversity_metrics(filtered, len(species))
metric_columns = st.columns(4)
metric_columns[0].metric("Recordings", f"{metrics['total_recordings']:,}")
metric_columns[1].metric("Species labels", f"{metrics['species_observed']:,}")
metric_columns[2].metric("Diversity index", f"{metrics['biodiversity_index']:.1f}/100")

weekly = observation_change(filtered, frequency="W")
delta = int(weekly.iloc[-1]["change"]) if not weekly.empty else 0
metric_columns[3].metric("Latest weekly change", f"{delta:+d}")
st.caption("The index is a normalized Shannon-diversity indicator for this dataset, not a formal conservation status.")

left, right = st.columns([1.1, 0.9])
with left:
    st.plotly_chart(
        species_distribution_figure(species_counts(filtered)),
        width="stretch",
        config={"displayModeBar": False},
    )
with right:
    st.plotly_chart(
        monthly_trend_figure(observation_trend(filtered, frequency="M")),
        width="stretch",
        config={"displayModeBar": False},
    )

st.markdown("### Species observed infrequently")
threshold = st.slider("Rare-observation threshold", min_value=1, max_value=10, value=2)
rare = rare_species(filtered, species, max_count=threshold)
if rare.empty:
    st.success("Every catalog species has more observations than this threshold.")
else:
    st.dataframe(
        rare[["common_name", "scientific_name", "observations", "habitat"]].rename(
            columns={
                "common_name": "Common name",
                "scientific_name": "Scientific name",
                "observations": "Observations",
                "habitat": "Habitat",
            }
        ),
        width="stretch",
        hide_index=True,
    )

st.markdown("### Compare recording sound patterns")
feature_vectors: list[np.ndarray] = []
for raw_features in filtered["feature_vector_json"].dropna():
    try:
        vector = np.asarray(json.loads(raw_features), dtype=float)
        if vector.size:
            feature_vectors.append(vector)
    except (json.JSONDecodeError, TypeError, ValueError):
        continue

if len(feature_vectors) >= 2:
    cluster_count = st.slider(
        "K-Means groups",
        min_value=2,
        max_value=min(8, len(feature_vectors)),
        value=min(3, len(feature_vectors)),
    )
    try:
        points, labels = sound_clusters(feature_vectors, number_of_clusters=cluster_count)
        st.plotly_chart(
            cluster_figure(points, labels),
            width="stretch",
            config={"displayModeBar": False},
        )
        st.caption("Clusters group MFCC summary vectors. A cluster is not a species identification.")
    except (ValueError, np.linalg.LinAlgError) as exc:
        st.error(f"Sound-pattern clustering could not be completed: {exc}")
else:
    st.info("Process at least two recordings to compare MFCC feature clusters.")
