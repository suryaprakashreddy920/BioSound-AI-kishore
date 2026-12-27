from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from config import (
    CLASS_LABELS_PATH,
    DEMO_SPECIES,
    MODEL_PATH,
    SPECIES_BY_COMMON_NAME,
)


def _demonstration_result(
    audio: np.ndarray,
    log_mel: np.ndarray,
    *,
    n_predictions: int = 5,
    reason: str = "No trained classifier weights were found.",
) -> dict:
    digest = hashlib.sha256(np.ascontiguousarray(audio).tobytes()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    count = min(n_predictions, len(DEMO_SPECIES))
    indices = rng.choice(len(DEMO_SPECIES), size=count, replace=False)
    logits = rng.normal(0.0, 0.85, size=count)
    logits[0] += float(np.mean(np.abs(log_mel))) / 50.0
    scores = np.exp(logits - np.max(logits))
    probabilities = scores / scores.sum()
    order = np.argsort(probabilities)[::-1]
    candidates = [
        {
            "common_name": DEMO_SPECIES[int(indices[index])]["common_name"],
            "scientific_name": DEMO_SPECIES[int(indices[index])]["scientific_name"],
            "probability": float(probabilities[index]),
        }
        for index in order
    ]
    top = candidates[0]
    return {
        "predicted_species": top["common_name"],
        "confidence": top["probability"],
        "top_predictions": candidates,
        "prediction_mode": "demo",
        "model_version": "demo-synthetic-v1",
        "status": f"Demonstration mode — {reason}",
        "disclaimer": (
            "This illustrative label and confidence are generated for the demo. "
            "They are not a real species identification or verified field observation."
        ),
    }


def predict_species(
    audio: np.ndarray,
    log_mel: np.ndarray,
    *,
    model_path: Path | str | None = None,
    labels_path: Path | str | None = None,
    n_predictions: int = 5,
) -> dict:
    checkpoint_path = Path(model_path) if model_path is not None else MODEL_PATH
    class_path = Path(labels_path) if labels_path is not None else CLASS_LABELS_PATH
    if not checkpoint_path.is_file() or not class_path.is_file():
        return _demonstration_result(
            audio,
            log_mel,
            n_predictions=n_predictions,
        )
    try:
        import torch

        from model import ModelUnavailableError, load_classifier, prepare_model_input

        model, labels, class_metadata, device, model_version = load_classifier(
            model_path=checkpoint_path,
            labels_path=class_path,
        )
    except (ImportError, RuntimeError) as exc:
        return _demonstration_result(
            audio,
            log_mel,
            n_predictions=n_predictions,
            reason=str(exc),
        )

    with torch.inference_mode():
        logits = model(prepare_model_input(log_mel, device))
        probabilities = torch.softmax(logits, dim=1)[0].cpu().numpy()
    best = np.argsort(probabilities)[::-1][: min(n_predictions, len(labels))]
    candidates = [
        {
            "common_name": labels[index],
            "scientific_name": class_metadata.get(labels[index], {}).get(
                "scientific_name",
                SPECIES_BY_COMMON_NAME.get(labels[index], {}).get(
                    "scientific_name",
                    "Taxonomy not included in model metadata",
                ),
            ),
            "probability": float(probabilities[index]),
        }
        for index in best
    ]
    return {
        "predicted_species": candidates[0]["common_name"],
        "confidence": candidates[0]["probability"],
        "top_predictions": candidates,
        "prediction_mode": "trained-model",
        "model_version": model_version,
        "status": "Model prediction — verify with an expert before treating as a field record.",
        "disclaimer": (
            "Automated acoustic labels can be wrong. Confirm species observations "
            "with a qualified local ornithologist or validated monitoring protocol."
        ),
    }
