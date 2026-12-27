from __future__ import annotations

import streamlit as st

from config import SPECIES_BY_COMMON_NAME
from visualization import prediction_figure
from ui import page_header


def render() -> None:
    page_header(
        "SPECIES SCREENING",
        "AI bird identification",
        "Review the most likely species labels generated for your latest processed recording.",
    )
    analysis = st.session_state.get("last_analysis")
    if analysis is None or analysis.get("prediction") is None:
        st.info("Upload and process a recording first.")
        if st.button("Open Upload Audio", type="primary"):
            st.switch_page("pages/02_Upload_Audio.py")
        return

    result = analysis["prediction"]
    mode = result["prediction_mode"]
    style = "status-demo" if mode == "demo" else "status-model"
    st.markdown(
        f'<div class="{style}"><strong>{result["status"]}</strong><br>{result["disclaimer"]}</div>',
        unsafe_allow_html=True,
    )
    species = SPECIES_BY_COMMON_NAME.get(result["predicted_species"])
    left, right = st.columns([1, 1.25])
    with left:
        st.markdown(f"**Recording:** `{analysis['filename']}`")
        st.metric("Most likely label", result["predicted_species"])
        st.metric("Model score", f"{result['confidence']:.1%}")
        st.caption(
            f"Recording #{analysis['recording_id']} · {result['model_version']} · {mode}"
        )
        if species:
            st.caption(f"*{species['scientific_name']}*")
            st.markdown(species["description"])
    with right:
        st.plotly_chart(prediction_figure(result["top_predictions"]), width="stretch")
    st.caption("Results are saved to local recording history when processing completes. Reprocess a new recording from Upload Audio.")
