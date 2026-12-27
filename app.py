from __future__ import annotations

import streamlit as st

from config import APP_NAME, APP_SUBTITLE, ASSET_DIR
from database import get_recordings, get_species, initialize_database
from pages.identification import render as identification_page
from ui import apply_theme, page_header, sidebar_brand
from utils.formatting import format_duration
from visualization import species_distribution_figure
from analytics import biodiversity_metrics, species_counts

st.set_page_config(
    page_title=f"{APP_NAME} | Biodiversity sound monitoring",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize_database()
apply_theme()


def home_page() -> None:
    recordings = get_recordings()
    species = get_species()
    metrics = biodiversity_metrics(recordings, len(species))

    st.markdown(
        f"""
        <section class="hero">
            <div class="hero-overlay"></div>
            <div class="hero-content">
                <div class="hero-kicker"><span class="live-dot"></span> LISTEN CLOSER. CONSERVE BETTER.</div>
                <h1>Every call tells<br> a story about <em>life.</em></h1>
                <p>{APP_SUBTITLE}. Turn field recordings into a clearer picture of the ecosystems around us.</p>
                <div class="hero-note">ACOUSTIC INSIGHTS FOR A LIVING PLANET</div>
            </div>
            <div class="hero-stamp"><span>01</span><small>LISTEN<br>TO THE WILD</small></div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    primary, secondary = st.columns([1, 4])
    with primary:
        if st.button("Analyze a recording  →", type="primary", width="stretch"):
            st.switch_page("pages/02_Upload_Audio.py")
    with secondary:
        st.markdown(
            '<div class="hero-caption">An educational monitoring demo. Automated labels should be verified by a local expert.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-kicker">A LISTENING POST FOR BIODIVERSITY</div>', unsafe_allow_html=True)
    st.markdown('<h2 class="section-title">Sound is a signal.<br><em>Let’s understand it.</em></h2>', unsafe_allow_html=True)
    st.markdown(
        """
        <p class="section-lead">BioSound AI brings audio analysis, bird-call classification experiments, and biodiversity trends into one field-friendly workspace. Explore what was heard, when it was heard, and how confident a model is.</p>
        """,
        unsafe_allow_html=True,
    )
    metric_columns = st.columns(4)
    metric_columns[0].metric("Audio recordings", f"{metrics['total_recordings']:,}")
    metric_columns[1].metric("Species observed", f"{metrics['species_observed']:,}")
    metric_columns[2].metric("Observation records", f"{metrics['observations']:,}")
    metric_columns[3].metric("Diversity index", f"{metrics['biodiversity_index']:.0f}/100")
    if metrics["demo_recordings"]:
        st.caption(
            f"{metrics['demo_recordings']} seeded entries are synthetic demonstration data, "
            f"not verified wildlife observations."
        )

    st.markdown('<div class="section-kicker">EXPLORE THE WORKFLOW</div>', unsafe_allow_html=True)
    cards = st.columns(3)
    card_content = [
        ("01 / LISTEN", "Upload field audio", "Preview the clip, review its metadata, and inspect the waveform."),
        ("02 / ANALYZE", "See the sound", "Explore mel spectrograms, MFCCs, and frequency structure."),
        ("03 / MONITOR", "Follow biodiversity", "Compare observation patterns, species counts, and sound clusters."),
    ]
    for column, (number, title, text) in zip(cards, card_content, strict=True):
        with column:
            st.markdown(
                f'<div class="feature-card"><div class="card-kicker">{number}</div>'
                f"<h3>{title}</h3><p>{text}</p></div>",
                unsafe_allow_html=True,
            )

    if not recordings.empty:
        left, right = st.columns([1.25, 0.75])
        with left:
            st.plotly_chart(
                species_distribution_figure(species_counts(recordings)),
                width="stretch",
                config={"displayModeBar": False},
            )
        with right:
            st.markdown('<div class="panel-heading">LATEST FIELD NOTES</div>', unsafe_allow_html=True)
            latest = recordings.head(4)
            for _, row in latest.iterrows():
                st.markdown(
                    f'<div class="activity-row"><span class="activity-dot"></span>'
                    f'<div><strong>{row["predicted_species"]}</strong>'
                    f'<small>{row["filename"]} · {format_duration(row["duration_seconds"])}</small></div>'
                    f'<span class="activity-mode">{row["prediction_mode"].upper()}</span></div>',
                    unsafe_allow_html=True,
                )


pages = st.navigation(
    {
        "FIELD STATION": [
            st.Page(home_page, title="Home", icon=":material/forest:", default=True),
            st.Page("pages/01_Dashboard.py", title="Dashboard", icon=":material/dashboard:"),
            st.Page("pages/02_Upload_Audio.py", title="Upload audio", icon=":material/graphic_eq:"),
            st.Page(
                identification_page,
                title="AI Bird Identification",
                icon=":material/pest_control:",
                url_path="ai-bird-identification",
            ),
            st.Page("pages/03_Audio_Analysis.py", title="Spectrogram analysis", icon=":material/waves:"),
        ],
        "DISCOVER": [
            st.Page("pages/04_Biodiversity_Analytics.py", title="Biodiversity analytics", icon=":material/monitoring:"),
            st.Page("pages/05_Species_Explorer.py", title="Species explorer", icon=":material/pest_control:"),
            st.Page("pages/06_Recording_History.py", title="Recording history", icon=":material/history:"),
            st.Page("pages/07_Reports.py", title="Reports", icon=":material/description:"),
            st.Page("pages/08_About_Project.py", title="About project", icon=":material/info:"),
        ],
    }
)
sidebar_brand()
st.sidebar.markdown(
    '<div class="sidebar-status"><span class="live-dot"></span> LOCAL FIELD STATION <small>SQLite · Private to this device</small></div>',
    unsafe_allow_html=True,
)
pages.run()
