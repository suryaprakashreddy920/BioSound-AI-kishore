from __future__ import annotations

from io import BytesIO
from pathlib import Path

import librosa
import numpy as np

from config import (
    CLIP_SECONDS,
    MAX_AUDIO_SECONDS,
    MAX_UPLOAD_BYTES,
    N_MELS,
    N_MFCC,
    TARGET_SAMPLE_RATE,
)


class AudioValidationError(ValueError):
    """A user-facing validation error for an uploaded audio recording."""


def load_audio(
    filename: str,
    audio_bytes: bytes,
    *,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    max_duration_seconds: int = MAX_AUDIO_SECONDS,
) -> tuple[np.ndarray, int, dict[str, float | int | str]]:
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in {"wav", "mp3", "flac"}:
        raise AudioValidationError("Upload a WAV, MP3, or FLAC audio file.")
    if not audio_bytes:
        raise AudioValidationError("The selected audio file is empty.")
    if len(audio_bytes) > max_upload_bytes:
        max_mb = max_upload_bytes // (1024 * 1024)
        raise AudioValidationError(f"Audio files must be {max_mb} MB or smaller.")

    try:
        audio, sample_rate = librosa.load(
            BytesIO(audio_bytes),
            sr=None,
            mono=True,
            duration=max_duration_seconds + 1,
        )
    except Exception as exc:
        raise AudioValidationError(
            "The audio could not be decoded. Check that it is a valid WAV, MP3, or FLAC file."
        ) from exc

    if audio.size == 0 or sample_rate <= 0:
        raise AudioValidationError("No audio samples were found in this file.")
    duration = float(len(audio) / sample_rate)
    if duration < 0.25:
        raise AudioValidationError("The recording is too short; upload at least 0.25 seconds.")
    if duration > max_duration_seconds:
        raise AudioValidationError(
            f"Recordings are limited to {max_duration_seconds} seconds."
        )
    if not np.isfinite(audio).all():
        raise AudioValidationError("The recording contains invalid audio values.")

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio = (audio / max(peak, 1.0)).astype(np.float32)
    else:
        audio = audio.astype(np.float32)
    info: dict[str, float | int | str] = {
        "filename": Path(filename).name,
        "duration_seconds": duration,
        "sample_rate": int(sample_rate),
        "channels": 1,
        "file_size_bytes": len(audio_bytes),
        "peak_amplitude": peak,
    }
    return audio, int(sample_rate), info


def reduce_noise(audio: np.ndarray, *, strength: float = 1.35) -> np.ndarray:
    if audio.size < 2048 or float(np.max(np.abs(audio))) == 0:
        return audio.astype(np.float32, copy=True)

    spectrum = librosa.stft(audio, n_fft=1024, hop_length=256)
    magnitude = np.abs(spectrum)
    phase = np.exp(1j * np.angle(spectrum))
    noise_floor = np.percentile(magnitude, 20, axis=1, keepdims=True)
    cleaned_magnitude = np.maximum(magnitude - strength * noise_floor, magnitude * 0.08)
    cleaned = librosa.istft(cleaned_magnitude * phase, hop_length=256, length=len(audio))
    return cleaned.astype(np.float32)


def to_model_sample_rate(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate == TARGET_SAMPLE_RATE:
        return audio.astype(np.float32, copy=False)
    return librosa.resample(
        audio.astype(np.float32, copy=False),
        orig_sr=sample_rate,
        target_sr=TARGET_SAMPLE_RATE,
    ).astype(np.float32)


def make_log_mel(
    audio: np.ndarray,
    sample_rate: int = TARGET_SAMPLE_RATE,
    *,
    fixed_frames: int | None = None,
) -> np.ndarray:
    clip_length = CLIP_SECONDS * sample_rate
    if len(audio) < clip_length:
        audio = np.pad(audio, (0, clip_length - len(audio)))
    elif len(audio) > clip_length:
        audio = audio[:clip_length]

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sample_rate,
        n_fft=1024,
        hop_length=256,
        n_mels=N_MELS,
        fmin=80,
        fmax=min(14_000, sample_rate // 2),
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = np.clip(log_mel, -80.0, 0.0)
    if fixed_frames is not None:
        if log_mel.shape[1] < fixed_frames:
            log_mel = np.pad(
                log_mel,
                ((0, 0), (0, fixed_frames - log_mel.shape[1])),
                mode="constant",
                constant_values=-80,
            )
        else:
            log_mel = log_mel[:, :fixed_frames]
    return log_mel.astype(np.float32)


def extract_mfcc(
    audio: np.ndarray,
    sample_rate: int,
    *,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    return librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=n_mfcc,
        n_fft=1024,
        hop_length=256,
        n_mels=N_MELS,
    ).astype(np.float32)


def waveform_times(audio: np.ndarray, sample_rate: int, *, max_points: int = 20_000):
    if not sample_rate:
        raise ValueError("Sample rate must be positive.")
    step = max(1, len(audio) // max_points)
    sampled_audio = audio[::step]
    times = np.arange(len(sampled_audio), dtype=np.float32) * step / sample_rate
    return times, sampled_audio
