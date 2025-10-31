"""Train a baseline CNN classifier on the prepared image dataset.

Features:
- Uses manifests produced by `scripts/prepare_datasets.py`.
- Applies standard augmentations on the training split, evaluation transforms on val/test.
- Logs metrics to `models/metrics/baseline_metrics.json` and saves the best model to `models/checkpoints/`.
- Supports debugging with `--max-train-samples` and `--max-val-samples` to reduce runtime.

Example
-------
```
.\.venv\Scripts\Activate
python scripts\train_baseline.py --epochs 5 --batch-size 32
```
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from PIL import Image


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 32
    lr: float = 1e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    max_train_samples: Optional[int] = None
    max_val_samples: Optional[int] = None


class ImageManifestDataset(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        base_path: Path,
        split: str,
        label_to_idx: Dict[str, int],
        transform: transforms.Compose,
        max_samples: Optional[int] = None,
    ) -> None:
        split_df = manifest[manifest["split"] == split].copy()
        if split_df.empty:
            raise ValueError(f"Manifest has no rows for split '{split}'.")
        if max_samples is not None:
            split_df = split_df.sample(n=min(len(split_df), max_samples), random_state=42)
        self.df = split_df.reset_index(drop=True)
        self.base_path = base_path
        self.label_to_idx = label_to_idx
        self.transform = transform

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        img_path = self.base_path / row["filepath"]
        image = Image.open(img_path).convert("RGB")
        tensor = self.transform(image)
        label_idx = self.label_to_idx[row["label"]]
        return tensor, label_idx


def load_image_stats(stats_path: Path) -> Dict[str, List[float]]:
    if not stats_path.exists():
        raise FileNotFoundError(f"Image stats not found at {stats_path}. Run prepare_datasets.py first.")
    with stats_path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def build_transforms(stats: Dict[str, List[float]]) -> Tuple[transforms.Compose, transforms.Compose]:
    mean = stats.get("mean", [0.485, 0.456, 0.406])
    std = stats.get("std", [0.229, 0.224, 0.225])
    train_tfms = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_tfms = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return train_tfms, eval_tfms


def create_dataloaders(
    manifest_df: pd.DataFrame,
    base_path: Path,
    config: TrainConfig,
    stats: Dict[str, List[float]],
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[int, str]]:
    labels = sorted(manifest_df["label"].unique())
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}

    train_tfms, eval_tfms = build_transforms(stats)

    train_dataset = ImageManifestDataset(
        manifest_df,
        base_path,
        split="train",
        label_to_idx=label_to_idx,
        transform=train_tfms,
        max_samples=config.max_train_samples,
    )
    val_dataset = ImageManifestDataset(
        manifest_df,
        base_path,
        split="val",
        label_to_idx=label_to_idx,
        transform=eval_tfms,
        max_samples=config.max_val_samples,
    )
    test_dataset = ImageManifestDataset(
        manifest_df,
        base_path,
        split="test",
        label_to_idx=label_to_idx,
        transform=eval_tfms,
    )

    # Weighted sampler to counter class imbalance during training
    class_counts = train_dataset.df["label"].value_counts().to_dict()
    total_samples = sum(class_counts.values())
    class_weights = {label_to_idx[label]: total_samples / count for label, count in class_counts.items()}
    sample_weights = train_dataset.df["label"].map(lambda lbl: class_weights[label_to_idx[lbl]]).values
    sampler = WeightedRandomSampler(torch.DoubleTensor(sample_weights), len(sample_weights))

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )

    return train_loader, val_loader, test_loader, idx_to_label


def build_model(num_classes: int) -> nn.Module:
    try:
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception as exc:
        print(f"⚠️  Pretrained weights unavailable ({exc}); using random initialisation instead.")
        model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return (preds == targets).float().mean().item()


def train_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module, optimizer: optim.Optimizer, device: torch.device) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_acc = 0.0
    for inputs, labels in loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        running_acc += accuracy_from_logits(outputs, labels) * inputs.size(0)

    dataset_size = len(loader.dataset)
    return running_loss / dataset_size, running_acc / dataset_size


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_acc = 0.0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            running_acc += accuracy_from_logits(outputs, labels) * inputs.size(0)

    dataset_size = len(loader.dataset)
    return running_loss / dataset_size, running_acc / dataset_size


def train_model(config: TrainConfig, project_root: Path) -> None:
    manifest_path = project_root / "data" / "processed" / "manifests" / "images_manifest.csv"
    stats_path = project_root / "data" / "processed" / "statistics" / "image_stats.json"

    if not manifest_path.exists():
        raise FileNotFoundError("Manifest not found. Run prepare_datasets.py first.")

    manifest_df = pd.read_csv(manifest_path)
    stats = load_image_stats(stats_path)

    train_loader, val_loader, test_loader, idx_to_label = create_dataloaders(
        manifest_df,
        project_root,
        config,
        stats,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(num_classes=len(idx_to_label)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    best_val_acc = 0.0
    best_state = None
    history = []

    for epoch in range(1, config.epochs + 1):
        start_time = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()
        elapsed = time.time() - start_time

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "epoch_time_sec": elapsed,
            }
        )

        print(
            f"Epoch {epoch}/{config.epochs} | "
            f"train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f} | "
            f"time={elapsed:.1f}s"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = model.state_dict()

    if best_state is None:
        raise RuntimeError("Training failed to produce a model state.")

    checkpoint_dir = project_root / "models" / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "resnet18_baseline.pt"
    torch.save({
        "model_state_dict": best_state,
        "label_mapping": idx_to_label,
        "config": config.__dict__,
    }, checkpoint_path)
    print(f"💾 Saved best model to {checkpoint_path}")

    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test set: loss={test_loss:.4f}, acc={test_acc:.4f}")

    metrics = {
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "history": history,
        "label_mapping": idx_to_label,
        "config": config.__dict__,
    }
    metrics_dir = project_root / "models" / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = metrics_dir / "baseline_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)
    print(f"📝 Metrics saved to {metrics_path}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train baseline CNN on prepared datasets.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    args = parser.parse_args()
    return TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
    )


if __name__ == "__main__":
    cfg = parse_args()
    root_dir = Path(__file__).resolve().parents[1]
    train_model(cfg, root_dir)
