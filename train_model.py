from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from audio_processing import make_log_mel
from config import CLIP_SECONDS, MODEL_DIR, MODEL_VERSION, N_MELS, TARGET_SAMPLE_RATE
from models.bird_cnn import BirdSpectrogramCNN


class BirdAudioDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        audio_root: Path,
        class_to_index: dict[str, int],
        cache_dir: Path,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.audio_root = audio_root.resolve()
        self.class_to_index = class_to_index
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self.frame)

    def _audio_path(self, relative_path: str) -> Path:
        path = (self.audio_root / relative_path).resolve()
        if not path.is_relative_to(self.audio_root):
            raise ValueError("Dataset metadata contains a path outside the audio folder.")
        if not path.is_file():
            raise FileNotFoundError(f"BirdCLEF audio file not found: {relative_path}")
        return path

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[index]
        audio_path = self._audio_path(str(row["filename"]))
        cache_key = hashlib.sha1(str(audio_path).encode("utf-8")).hexdigest()
        cache_path = self.cache_dir / f"{cache_key}.npy"
        if cache_path.is_file():
            features = np.load(cache_path, allow_pickle=False)
        else:
            audio, _ = librosa.load(
                audio_path,
                sr=TARGET_SAMPLE_RATE,
                mono=True,
                duration=CLIP_SECONDS,
            )
            if len(audio) < int(0.25 * TARGET_SAMPLE_RATE):
                raise ValueError(f"Training audio is too short to use: {audio_path.name}")
            features = make_log_mel(
                audio.astype(np.float32),
                TARGET_SAMPLE_RATE,
                fixed_frames=626,
            )
            temporary_cache = cache_path.with_suffix(".tmp.npy")
            np.save(temporary_cache, features, allow_pickle=False)
            temporary_cache.replace(cache_path)
        features = np.clip((features + 80.0) / 80.0, 0.0, 1.0)
        inputs = torch.from_numpy(features.astype(np.float32))[None, :, :]
        target = torch.tensor(
            self.class_to_index[str(row["label"])],
            dtype=torch.long,
        )
        return inputs, target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the BioSound AI CNN on a local BirdCLEF metadata/audio pair."
    )
    parser.add_argument("--metadata", type=Path, required=True, help="Path to train_metadata.csv.")
    parser.add_argument("--audio-dir", type=Path, required=True, help="Path to the extracted train_audio directory.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--min-samples-per-class", type=int, default=15)
    parser.add_argument("--max-classes", type=int, default=30)
    parser.add_argument("--max-samples-per-class", type=int, default=300)
    parser.add_argument(
        "--pretrained-checkpoint",
        type=Path,
        help="Optional BirdCLEF-trained BioSound CNN checkpoint to fine-tune across species labels.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/feature_cache"))
    return parser.parse_args()


def load_training_frame(
    metadata_path: Path,
    audio_root: Path,
    *,
    min_samples_per_class: int,
    max_classes: int,
    max_samples_per_class: int,
    seed: int,
) -> tuple[pd.DataFrame, list[str]]:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    if not audio_root.is_dir():
        raise NotADirectoryError(f"Audio directory not found: {audio_root}")
    metadata = pd.read_csv(metadata_path)
    required = {"primary_label", "filename"}
    missing = required.difference(metadata.columns)
    if missing:
        raise ValueError(f"Metadata is missing required columns: {', '.join(sorted(missing))}")

    metadata["filename"] = metadata["filename"].astype(str)
    if "common_name" in metadata.columns:
        common_names = metadata["common_name"].fillna("").astype(str).str.strip()
        metadata["label"] = common_names.where(common_names.ne(""), metadata["primary_label"].astype(str))
    else:
        metadata["label"] = metadata["primary_label"].astype(str)

    metadata = metadata[
        metadata["filename"].map(lambda name: (audio_root / name).is_file())
    ].copy()
    counts = metadata["label"].value_counts()
    eligible = counts[counts >= min_samples_per_class]
    if len(eligible) < 2:
        raise ValueError(
            "At least two bird classes must meet --min-samples-per-class. "
            "Check your metadata/audio paths or reduce the minimum."
        )
    labels = eligible.head(max_classes).index.tolist()
    selected = metadata[metadata["label"].isin(labels)]
    if max_samples_per_class > 0:
        selected = pd.concat(
            [
                group.sample(
                    n=min(max_samples_per_class, len(group)),
                    random_state=seed,
                )
                for _, group in selected.groupby("label", sort=True)
            ],
            ignore_index=True,
        )
    selected = selected.reset_index(drop=True)
    labels = sorted(selected["label"].unique().tolist())
    return selected, labels


def run_training(args: argparse.Namespace) -> dict[str, float]:
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise ValueError("Epochs, batch size, and learning rate must be positive.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    frame, labels = load_training_frame(
        args.metadata,
        args.audio_dir,
        min_samples_per_class=args.min_samples_per_class,
        max_classes=args.max_classes,
        max_samples_per_class=args.max_samples_per_class,
        seed=args.seed,
    )
    train_frame, validation_frame = train_test_split(
        frame,
        test_size=0.2,
        random_state=args.seed,
        stratify=frame["label"],
    )
    class_to_index = {label: index for index, label in enumerate(labels)}
    train_dataset = BirdAudioDataset(
        train_frame, args.audio_dir, class_to_index, args.cache_dir
    )
    validation_dataset = BirdAudioDataset(
        validation_frame, args.audio_dir, class_to_index, args.cache_dir
    )
    train_counts = train_frame["label"].value_counts()
    sample_weights = train_frame["label"].map(lambda label: 1.0 / train_counts[label]).to_numpy()
    sampler = WeightedRandomSampler(
        torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BirdSpectrogramCNN(len(labels)).to(device)
    if args.pretrained_checkpoint is not None:
        if not args.pretrained_checkpoint.is_file():
            raise FileNotFoundError(
                f"Pretrained checkpoint not found: {args.pretrained_checkpoint}"
            )
        pretrained = torch.load(
            args.pretrained_checkpoint,
            map_location=device,
            weights_only=True,
        )
        if not isinstance(pretrained, dict) or not isinstance(
            pretrained.get("model_state_dict"), dict
        ):
            raise ValueError("The pretrained file is not a compatible BioSound CNN checkpoint.")
        feature_weights = {
            name: tensor
            for name, tensor in pretrained["model_state_dict"].items()
            if name.startswith("features.")
            and name in model.state_dict()
            and model.state_dict()[name].shape == tensor.shape
        }
        if not feature_weights:
            raise ValueError(
                "The pretrained checkpoint has no compatible CNN feature weights."
            )
        model.load_state_dict(feature_weights, strict=False)
        print(
            f"Fine-tuning {len(feature_weights)} feature tensors from "
            f"{args.pretrained_checkpoint}."
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_function = torch.nn.CrossEntropyLoss()
    best_accuracy = 0.0

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0
        train_samples = 0
        for features, targets in train_loader:
            features, targets = features.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features)
            loss = loss_function(logits, targets)
            loss.backward()
            optimizer.step()
            train_loss += float(loss.item()) * len(targets)
            train_samples += len(targets)

        model.eval()
        correct = 0
        validation_samples = 0
        with torch.inference_mode():
            for features, targets in validation_loader:
                logits = model(features.to(device))
                targets = targets.to(device)
                correct += int((logits.argmax(dim=1) == targets).sum().item())
                validation_samples += len(targets)
        accuracy = correct / max(validation_samples, 1)
        average_loss = train_loss / max(train_samples, 1)
        print(
            f"epoch {epoch + 1:02d}/{args.epochs} "
            f"train_loss={average_loss:.4f} validation_accuracy={accuracy:.3f}"
        )
        if accuracy >= best_accuracy:
            best_accuracy = accuracy
            args.output_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                "model_state_dict": {
                    name: tensor.detach().cpu()
                    for name, tensor in model.state_dict().items()
                },
                "model_version": (
                    f"{MODEL_VERSION}-finetuned"
                    if args.pretrained_checkpoint is not None
                    else MODEL_VERSION
                ),
                "sample_rate": TARGET_SAMPLE_RATE,
                "n_mels": N_MELS,
                "class_labels": labels,
                "validation_accuracy": accuracy,
            }
            torch.save(checkpoint, args.output_dir / "birdcnn_v1.pt")
            (args.output_dir / "class_labels.json").write_text(
                json.dumps(labels, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            metadata_by_label = {}
            for label in labels:
                class_rows = frame[frame["label"] == label]
                scientific_name = ""
                if "scientific_name" in class_rows.columns:
                    scientific_values = class_rows["scientific_name"].dropna().astype(str).str.strip()
                    if not scientific_values.empty:
                        scientific_name = scientific_values.iloc[0]
                metadata_by_label[label] = {
                    "scientific_name": scientific_name or label,
                }
            (args.output_dir / "class_metadata.json").write_text(
                json.dumps(metadata_by_label, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    return {"best_validation_accuracy": best_accuracy, "number_of_classes": len(labels)}


if __name__ == "__main__":
    try:
        summary = run_training(parse_args())
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError) as exc:
        raise SystemExit(f"Training stopped: {exc}") from exc
    print(
        f"Training complete: {summary['number_of_classes']} classes; "
        f"best validation accuracy {summary['best_validation_accuracy']:.3f}."
    )
