import streamlit as st

from audio_processing import AudioValidationError, extract_mfcc, load_audio, make_log_mel, reduce_noise, to_model_sample_rate
from config import TARGET_SAMPLE_RATE
from ui import page_header
from visualization import frequency_figure, mel_spectrogram_figure, mfcc_figure, waveform_figure

page_header(
    "ACOUSTIC LAB",
    "Spectrogram analysis",
    "Explore the waveform, mel-energy pattern, MFCCs, and frequency structure of a recording.",
)

analysis = st.session_state.get("last_analysis")
if analysis:
    original_audio = analysis["original_audio"]
    original_rate = analysis["original_sample_rate"]
    model_audio = analysis["processed_audio"]
    model_rate = analysis["sample_rate"]
    log_mel = analysis["log_mel"]
    mfcc = analysis["mfcc"]
    st.caption(
        f"Loaded from this session: **{analysis['filename']}** · "
        f"{original_rate:,} Hz original · {len(original_audio) / original_rate:.1f} seconds"
    )
    st.markdown("#### Original waveform")
    st.pyplot(waveform_figure(original_audio, original_rate), width="stretch")
    st.markdown("#### Log-mel spectrogram")
    st.pyplot(
        mel_spectrogram_figure(log_mel, TARGET_SAMPLE_RATE),
        width="stretch",
    )
    left, right = st.columns(2)
    with left:
        st.markdown("#### MFCC features")
        st.pyplot(mfcc_figure(mfcc, model_rate), width="stretch")
    with right:
        st.markdown("#### Frequency analysis")
        st.plotly_chart(
            frequency_figure(model_audio, model_rate),
            width="stretch",
            config={"displayModeBar": False},
        )
    st.caption(
        "The classifier uses a log-mel representation. MFCCs are shown as interpretable "
        "summary features and can be used for exploratory sound clustering."
    )
else:
    st.info("Upload and process a recording first, or inspect the included synthetic example below.")
    sample = st.file_uploader("Optional: analyze an audio file", type=["wav", "mp3", "flac"])
    if sample is not None:
        try:
            audio, sample_rate, info = load_audio(sample.name, sample.getvalue())
            cleaned = reduce_noise(audio)
            model_audio = to_model_sample_rate(cleaned, sample_rate)
            if st.button("Render audio analysis", type="primary"):
                st.session_state["last_analysis"] = {
                    "filename": info["filename"],
                    "original_audio": audio,
                    "original_sample_rate": sample_rate,
                    "processed_audio": model_audio,
                    "sample_rate": TARGET_SAMPLE_RATE,
                    "log_mel": make_log_mel(model_audio, TARGET_SAMPLE_RATE),
                    "mfcc": extract_mfcc(model_audio, TARGET_SAMPLE_RATE),
                    "info": info,
                    "prediction": None,
                    "recording_id": None,
                    "signature": None,
                }
                st.rerun()
        except AudioValidationError as exc:
            st.error(str(exc))
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"Could not analyze the selected audio: {exc}")
    if st.button("Go to upload and identify"):
        st.switch_page("pages/02_Upload_Audio.py")
