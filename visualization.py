from __future__ import annotations

import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


PLOTLY_LAYOUT = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(0,0,0,0)",
    "plot_bgcolor": "rgba(0,0,0,0)",
    "font": {"family": "Inter, sans-serif", "color": "#d8e8dc"},
    "margin": {"l": 18, "r": 18, "t": 40, "b": 20},
}


def waveform_figure(audio: np.ndarray, sample_rate: int):
    time_axis = np.arange(len(audio), dtype=np.float32) / sample_rate
    fig, ax = plt.subplots(figsize=(11, 2.6), facecolor="#101c17")
    ax.set_facecolor("#101c17")
    ax.plot(time_axis, audio, color="#83d7a7", linewidth=0.55)
    ax.set(xlabel="Time (seconds)", ylabel="Amplitude", title="Audio waveform")
    ax.tick_params(colors="#a6bcad")
    ax.xaxis.label.set_color("#a6bcad")
    ax.yaxis.label.set_color("#a6bcad")
    ax.title.set_color("#e4f0e7")
    for spine in ax.spines.values():
        spine.set_color("#32483b")
    ax.grid(alpha=0.13, color="#a6bcad")
    fig.tight_layout()
    return fig


def mel_spectrogram_figure(log_mel: np.ndarray, sample_rate: int, hop_length: int = 256):
    fig, ax = plt.subplots(figsize=(11, 4.1), facecolor="#101c17")
    ax.set_facecolor("#101c17")
    image = librosa.display.specshow(
        log_mel,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        ax=ax,
    )
    ax.set_title("Log-mel spectrogram", color="#e4f0e7")
    ax.tick_params(colors="#a6bcad")
    ax.xaxis.label.set_color("#a6bcad")
    ax.yaxis.label.set_color("#a6bcad")
    fig.colorbar(image, ax=ax, format="%+2.0f dB", pad=0.02)
    fig.tight_layout()
    return fig


def mfcc_figure(mfcc: np.ndarray, sample_rate: int, hop_length: int = 256):
    fig, ax = plt.subplots(figsize=(11, 3.5), facecolor="#101c17")
    ax.set_facecolor("#101c17")
    image = librosa.display.specshow(
        mfcc,
        sr=sample_rate,
        hop_length=hop_length,
        x_axis="time",
        ax=ax,
        cmap="viridis",
    )
    ax.set_title("Mel-frequency cepstral coefficients (MFCC)", color="#e4f0e7")
    ax.set_ylabel("Coefficient", color="#a6bcad")
    ax.tick_params(colors="#a6bcad")
    fig.colorbar(image, ax=ax, pad=0.02)
    fig.tight_layout()
    return fig


def frequency_figure(audio: np.ndarray, sample_rate: int):
    if audio.size == 0:
        raise ValueError("There is no audio to analyze.")
    fft_size = 1 << int(np.ceil(np.log2(max(len(audio), 2))))
    window = np.hanning(len(audio))
    spectrum = np.abs(np.fft.rfft(audio * window, n=fft_size))
    frequencies = np.fft.rfftfreq(fft_size, d=1 / sample_rate)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=frequencies,
            y=20 * np.log10(np.maximum(spectrum, 1e-9)),
            mode="lines",
            line={"color": "#8cdeb0", "width": 1.25},
            name="Magnitude",
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="Frequency spectrum",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Magnitude (dB)",
    )
    fig.update_xaxes(range=[0, min(sample_rate / 2, 12_000)])
    return fig


def prediction_figure(predictions: list[dict]):
    ordered = list(reversed(predictions))
    fig = go.Figure(
        go.Bar(
            x=[item["probability"] * 100 for item in ordered],
            y=[item["common_name"] for item in ordered],
            orientation="h",
            marker={"color": ["#52765f", "#5e906c", "#69a47c", "#75bc8c", "#8cdeb0"][-len(ordered):]},
            text=[f'{item["probability"]:.1%}' for item in ordered],
            textposition="outside",
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title="Top species candidates",
        xaxis_title="Model score",
        yaxis_title="",
        xaxis={"range": [0, min(130, max(105, max(item["probability"] for item in predictions) * 120))]},
        showlegend=False,
        height=max(280, 58 * len(ordered)),
    )
    return fig


def species_distribution_figure(counts):
    if counts.empty:
        return go.Figure().update_layout(**PLOTLY_LAYOUT, title="No species observations yet")
    fig = px.bar(
        counts,
        x="predicted_species",
        y="observations",
        color="prediction_mode",
        barmode="stack",
        color_discrete_map={"demo": "#d4a85d", "trained-model": "#72c48d"},
        labels={"predicted_species": "Species", "observations": "Recordings", "prediction_mode": "Source"},
    )
    fig.update_layout(**PLOTLY_LAYOUT, title="Species distribution")
    fig.update_xaxes(tickangle=-28)
    return fig


def trend_figure(trend, *, period: str = "day"):
    fig = go.Figure()
    if not trend.empty:
        fig.add_trace(
            go.Scatter(
                x=trend["period"],
                y=trend["observations"],
                mode="lines+markers",
                fill="tozeroy",
                line={"color": "#82d6a2", "width": 3},
                fillcolor="rgba(130,214,162,0.12)",
                name="Observations",
            )
        )
    fig.update_layout(
        **PLOTLY_LAYOUT,
        title=f"Observation trend by {period}",
        xaxis_title="Date",
        yaxis_title="Recordings",
        showlegend=False,
    )
    return fig


def monthly_trend_figure(trend):
    return trend_figure(trend, period="month")


def cluster_figure(points, labels):
    if len(points) == 0:
        return go.Figure().update_layout(**PLOTLY_LAYOUT, title="Add more recordings to compare sound patterns")
    fig = px.scatter(
        x=points[:, 0],
        y=points[:, 1],
        color=[str(item) for item in labels],
        labels={"x": "MFCC component 1", "y": "MFCC component 2", "color": "Cluster"},
    )
    fig.update_layout(**PLOTLY_LAYOUT, title="Similar sound-pattern groups (K-Means)")
    return fig
