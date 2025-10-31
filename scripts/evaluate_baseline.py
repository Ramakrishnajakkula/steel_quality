"""Evaluate the baseline image classifier on the test split.

This script loads the manifest and checkpoint produced by the training pipeline,
computes standard classification metrics, and writes augmented results back to
`models/metrics/baseline_metrics.json`. A confusion matrix plot is exported to
`reports/figures/baseline_confusion_matrix.png`.

Usage
-----
```
.\.venv\Scripts\Activate
python scripts\evaluate_baseline.py --batch-size 64 --num-workers 0
```
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
import matplotlib.pyplot as plt


class ImageManifestDataset(Dataset):
    """Dataset backed by the CSV manifest produced during preprocessing."""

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
        raise FileNotFoundError(f"Image stats not found at {stats_path}.")
    with stats_path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def build_eval_transform(stats: Dict[str, List[float]]) -> transforms.Compose:
    mean = stats.get("mean", [0.485, 0.456, 0.406])
    std = stats.get("std", [0.229, 0.224, 0.225])
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )


def build_model(num_classes: int) -> torch.nn.Module:
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = torch.nn.Sequential(
        torch.nn.Dropout(0.3),
        torch.nn.Linear(in_features, num_classes),
    )
    return model


def load_checkpoint(checkpoint_path: Path, device: torch.device) -> Tuple[Dict[str, str], Dict[str, torch.Tensor]]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}.")
    payload = torch.load(checkpoint_path, map_location=device)
    label_mapping = {int(k): v for k, v in payload["label_mapping"].items()}
    state_dict = payload["model_state_dict"]
    return label_mapping, state_dict


def create_dataloader(
    manifest_df: pd.DataFrame,
    project_root: Path,
    stats: Dict[str, List[float]],
    batch_size: int,
    num_workers: int,
    max_samples: Optional[int],
) -> Tuple[DataLoader, Dict[int, str]]:
    labels = sorted(manifest_df["label"].unique())
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}
    transform = build_eval_transform(stats)
    dataset = ImageManifestDataset(
        manifest_df,
        project_root,
        split="test",
        label_to_idx=label_to_idx,
        transform=transform,
        max_samples=max_samples,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return loader, idx_to_label


def gather_predictions(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_logits: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            all_logits.append(outputs.cpu())
            all_targets.append(labels.cpu())
    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    preds = torch.argmax(logits, dim=1)
    probs = torch.softmax(logits, dim=1)
    return preds.numpy(), targets.numpy(), probs.numpy()


def render_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def update_metrics_json(
    metrics_path: Path,
    report: Dict[str, Dict[str, float]],
    conf_matrix: np.ndarray,
    class_names: List[str],
    roc_auc: Optional[float],
    roc_auc_per_class: Optional[List[float]],
) -> None:
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as fp:
            metrics = json.load(fp)
    else:
        metrics = {}
    metrics["classification_report"] = report
    metrics["confusion_matrix"] = {
        "matrix": conf_matrix.tolist(),
        "labels": class_names,
    }
    if roc_auc is not None:
        per_class = None
        if roc_auc_per_class is not None:
            per_class = {
                name: float(score)
                for name, score in zip(class_names, roc_auc_per_class)
            }
        metrics["roc_auc"] = {
            "macro_ovr": float(roc_auc),
            "per_class": per_class,
        }
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate baseline classifier on test split.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-samples", type=int, default=None, help="Optional subsampling for quick smoke tests.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="models/checkpoints/resnet18_baseline.pt",
        help="Path to model checkpoint.",
    )
    parser.add_argument(
        "--metrics-json",
        type=str,
        default="models/metrics/baseline_metrics.json",
        help="Metrics JSON file to update with evaluation outputs.",
    )
    parser.add_argument(
        "--figure-path",
        type=str,
        default="reports/figures/baseline_confusion_matrix.png",
        help="Path to save the confusion matrix plot.",
    )
    return parser.parse_args()



def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parents[1]
    manifest_path = project_root / "data" / "processed" / "manifests" / "images_manifest.csv"
    stats_path = project_root / "data" / "processed" / "statistics" / "image_stats.json"
    checkpoint_path = project_root / args.checkpoint
    metrics_path = project_root / args.metrics_json
    figure_path = project_root / args.figure_path

    manifest_df = pd.read_csv(manifest_path)
    stats = load_image_stats(stats_path)

    loader, idx_to_label = create_dataloader(
        manifest_df,
        project_root,
        stats,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_samples=args.max_samples,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_mapping, state_dict = load_checkpoint(checkpoint_path, device)
    num_classes = len(label_mapping)
    model = build_model(num_classes=num_classes)
    model.load_state_dict(state_dict)
    model.to(device)

    preds, targets, probs = gather_predictions(model, loader, device)
    class_names = [label_mapping[idx] for idx in sorted(label_mapping.keys())]

    report_dict = classification_report(targets, preds, target_names=class_names, output_dict=True)
    conf_matrix = confusion_matrix(targets, preds)

    try:
        roc_auc_macro = roc_auc_score(targets, probs, average="macro", multi_class="ovr")
        roc_auc_per_class = roc_auc_score(targets, probs, average=None, multi_class="ovr")
    except ValueError:
        roc_auc_macro = None
        roc_auc_per_class = None

    render_confusion_matrix(conf_matrix, class_names, figure_path)
    update_metrics_json(metrics_path, report_dict, conf_matrix, class_names, roc_auc_macro, roc_auc_per_class)

    print("✅ Evaluation complete")
    print(f"Classification report written to {metrics_path}")
    print(f"Confusion matrix figure saved to {figure_path}")
    if roc_auc_macro is not None:
        print(f"Macro ROC-AUC (OvR): {roc_auc_macro:.4f}")


if __name__ == "__main__":
    main()
