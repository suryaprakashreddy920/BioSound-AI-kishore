from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch

from config import CLASS_LABELS_PATH, CLASS_METADATA_PATH, MODEL_PATH, MODEL_VERSION, TARGET_SAMPLE_RATE
from models.bird_cnn import BirdSpectrogramCNN


class ModelUnavailableError(RuntimeError):
    """Raised when no trained bird classifier is available."""


def load_classifier(
    model_path: Path | str = MODEL_PATH,
    labels_path: Path | str = CLASS_LABELS_PATH,
    metadata_path: Path | str = CLASS_METADATA_PATH,
    *,
    device: str | None = None,
) -> tuple[BirdSpectrogramCNN, list[str], dict[str, dict[str, str]], torch.device, str]:
    checkpoint_path = Path(model_path)
    class_path = Path(labels_path)
    metadata_file = Path(metadata_path)
    if not checkpoint_path.is_file() or not class_path.is_file():
        raise ModelUnavailableError(
            "No trained classifier weights were found. Demonstration mode is available."
        )
    try:
        labels_data = json.loads(class_path.read_text(encoding="utf-8"))
        if not isinstance(labels_data, list) or len(labels_data) < 2:
            raise ValueError("Class labels must be a JSON list with at least two names.")
        labels = [str(label) for label in labels_data]
        metadata: dict[str, dict[str, str]] = {}
        if metadata_file.is_file():
            metadata_data = json.loads(metadata_file.read_text(encoding="utf-8"))
            if not isinstance(metadata_data, dict):
                raise ValueError("Class metadata must be a JSON object.")
            metadata = {
                str(label): {
                    str(key): str(value)
                    for key, value in details.items()
                }
                for label, details in metadata_data.items()
                if isinstance(details, dict)
            }
        chosen_device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint = torch.load(
            checkpoint_path,
            map_location=chosen_device,
            weights_only=True,
        )
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError("The model file is missing model_state_dict.")
        model = BirdSpectrogramCNN(len(labels)).to(chosen_device)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.eval()
        version = classifier_version(checkpoint)
        return model, labels, metadata, chosen_device, version
    except (
        EOFError,
        OSError,
        pickle.UnpicklingError,
        json.JSONDecodeError,
        KeyError,
        RuntimeError,
        TypeError,
        ValueError,
    ) as exc:
        raise ModelUnavailableError(
            f"The trained model could not be loaded: {exc}"
        ) from exc


def prepare_model_input(log_mel: np.ndarray, device: torch.device) -> torch.Tensor:
    normalized = (log_mel + 80.0) / 80.0
    return torch.from_numpy(normalized.astype(np.float32))[None, None, :, :].to(device)


def classifier_version(checkpoint: dict | None = None) -> str:
    if checkpoint and checkpoint.get("model_version"):
        return str(checkpoint["model_version"])
    return MODEL_VERSION


def model_sample_rate() -> int:
    return TARGET_SAMPLE_RATE
