"""Evaluate the multimodal ResNet+Tabular model on the test split.

Produces:
- updated `models/metrics/multimodal_metrics.json` with classification report and ROC-AUC
- confusion matrix image at `reports/figures/multimodal_confusion_matrix.png`

Usage:
```
.\.venv\Scripts\Activate
python scripts\evaluate_multimodal.py --batch-size 64 --num-workers 0
```
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
import matplotlib.pyplot as plt


class MultiModalEvalDataset(Dataset):
    def __init__(
        self,
        manifest: pd.DataFrame,
        base_path: Path,
        split: str,
        label_to_idx: Dict[str, int],
        transform: transforms.Compose,
        feature_map: Dict[str, np.ndarray],
        feature_mean: np.ndarray,
        feature_std: np.ndarray,
        max_samples: Optional[int] = None,
    ) -> None:
        split_df = manifest[manifest["split"] == split].copy()
        if max_samples is not None:
            split_df = split_df.sample(n=min(len(split_df), max_samples), random_state=42)
        if split_df.empty:
            raise ValueError(f"No samples for split {split}")
        self.df = split_df.reset_index(drop=True)
        self.base_path = base_path
        self.label_to_idx = label_to_idx
        self.transform = transform
        self.feature_map = feature_map
        self.feature_mean = feature_mean
        self.feature_std = feature_std

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        filepath = row["filepath"]
        img = Image.open(self.base_path / filepath).convert("RGB")
        img_t = self.transform(img)
        feats = self.feature_map[filepath]
        feats = (feats - self.feature_mean) / self.feature_std
        feats_t = torch.from_numpy(feats.astype(np.float32))
        label = self.label_to_idx[row["label"]]
        return img_t, feats_t, label


def build_feature_map(
    manifest: pd.DataFrame,
    image_features_path: Path,
    signal_features_path: Path,
    expected_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], List[str]]:
    image_df = pd.read_csv(image_features_path)
    if image_df.empty:
        raise ValueError("Image feature file is empty.")
    image_numeric = [c for c in image_df.columns if c not in {"sample_id", "split", "label"}]
    image_df = image_df.set_index("sample_id")

    modality_means: Dict[str, Dict[Tuple[str, str], np.ndarray]] = {}
    signal_numeric: List[str] = []
    if signal_features_path.exists():
        signal_df = pd.read_csv(signal_features_path)
        if not signal_df.empty:
            signal_numeric = [c for c in signal_df.columns if c not in {"sample_id", "modality", "split", "label"}]
            for modality in sorted(signal_df["modality"].unique()):
                mod_df = signal_df[signal_df["modality"] == modality]
                if mod_df.empty:
                    continue
                grouped = mod_df.groupby(["split", "label"])[signal_numeric].mean()
                modality_means[modality] = {}
                for key, values in grouped.iterrows():
                    modality_means[modality][key] = values.to_numpy(dtype=np.float32)

    combined_columns: List[str] = [f"image_{col}" for col in image_numeric]
    modality_order = list(modality_means.keys())
    for modality in modality_order:
        combined_columns.extend([f"{modality}_{col}" for col in signal_numeric])

    feature_map: Dict[str, np.ndarray] = {}
    kept_rows: List[int] = []
    for idx, row in manifest.iterrows():
        sample_id = row["filepath"]
        if sample_id not in image_df.index:
            continue
        parts: List[np.ndarray] = [image_df.loc[sample_id, image_numeric].to_numpy(dtype=np.float32)]
        for modality in modality_order:
            key = (row["split"], row["label"])
            values = modality_means[modality].get(key)
            if values is None:
                values = np.zeros(len(signal_numeric), dtype=np.float32)
            parts.append(values)
        vector = np.concatenate(parts).astype(np.float32)
        feature_map[sample_id] = vector
        kept_rows.append(idx)

    pruned_manifest = manifest.iloc[kept_rows].reset_index(drop=True)
    if expected_columns is not None and set(expected_columns) == set(combined_columns):
        # reorder to expected column order
        reorder_indices = [combined_columns.index(col) for col in expected_columns]
        for sid, vec in feature_map.items():
            feature_map[sid] = vec[reorder_indices]
        combined_columns = expected_columns
    elif expected_columns is not None and expected_columns != combined_columns:
        raise ValueError("Feature columns computed during evaluation do not match checkpoint ordering.")

    return pruned_manifest, feature_map, combined_columns


def build_transform(stats: Dict[str, List[float]]):
    mean = stats.get("mean", [0.485, 0.456, 0.406])
    std = stats.get("std", [0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def load_checkpoint(checkpoint: Path, device: torch.device):
    payload = torch.load(checkpoint, map_location=device)
    label_mapping = {int(k): v for k, v in payload["label_mapping"].items()}
    state = payload["model_state_dict"]
    feature_mean = np.array(payload.get("feature_mean", []), dtype=np.float32)
    feature_std = np.array(payload.get("feature_std", []), dtype=np.float32)
    feature_columns = payload.get("feature_columns", [])
    return label_mapping, state, feature_mean, feature_std, feature_columns


def render_confusion_matrix(cm: np.ndarray, labels: List[str], out: Path):
    fig, ax = plt.subplots(figsize=(6, 5), dpi=150)
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def update_metrics(metrics_path: Path, report: Dict, cm: np.ndarray, labels: List[str], roc_auc: Optional[float], roc_per_class: Optional[List[float]]):
    if metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as fp:
            metrics = json.load(fp)
    else:
        metrics = {}
    metrics["classification_report_multimodal"] = report
    metrics["confusion_matrix_multimodal"] = {"matrix": cm.tolist(), "labels": labels}
    if roc_auc is not None:
        metrics["roc_auc_multimodal"] = {"macro_ovr": float(roc_auc), "per_class": dict(zip(labels, [float(x) for x in roc_per_class]) if roc_per_class is not None else None)}
    with metrics_path.open("w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)


def main():
    project_root = Path(__file__).resolve().parents[1]
    manifest = pd.read_csv(project_root / "data" / "processed" / "manifests" / "images_manifest.csv")
    stats = json.load((project_root / "data" / "processed" / "statistics" / "image_stats.json").open("r", encoding="utf-8"))
    image_features_path = project_root / "data" / "processed" / "features" / "image_features.csv"
    signal_features_path = project_root / "data" / "processed" / "features" / "signal_features.csv"
    checkpoint_path = project_root / "models" / "checkpoints" / "multimodal_resnet18.pt"
    metrics_path = project_root / "models" / "metrics" / "multimodal_metrics.json"
    figure_out = project_root / "reports" / "figures" / "multimodal_confusion_matrix.png"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label_mapping, state_dict, feat_mean_ckpt, feat_std_ckpt, feat_cols_ckpt = load_checkpoint(checkpoint_path, device)
    feature_mean = np.array(feat_mean_ckpt, dtype=np.float32)
    feature_std = np.array(feat_std_ckpt, dtype=np.float32)

    pruned_manifest, feature_map, combined_cols = build_feature_map(
        manifest,
        image_features_path,
        signal_features_path,
        expected_columns=feat_cols_ckpt,
    )
    transform = build_transform(stats)

    label_to_idx = {label_mapping[idx]: idx for idx in sorted(label_mapping.keys())}

    val_ds = MultiModalEvalDataset(pruned_manifest, project_root, "val", label_to_idx, transform, feature_map, feature_mean, feature_std)
    test_ds = MultiModalEvalDataset(pruned_manifest, project_root, "test", label_to_idx, transform, feature_map, feature_mean, feature_std)

    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)

    num_tab = len(feature_mean)
    # load full checkpoint payload to access saved config and state_dict
    payload = torch.load(checkpoint_path, map_location=device)
    state_dict = payload["model_state_dict"]
    ck_cfg = payload.get("config", {})
    tabular_hidden = ck_cfg.get("tabular_hidden", 128)
    fusion_hidden = ck_cfg.get("fusion_hidden", 256)

    # build backbone and heads mirroring training code (same attribute names expected in state_dict)
    try:
        backbone_full = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception:
        backbone_full = models.resnet18(weights=None)
    backbone = torch.nn.Sequential(*list(backbone_full.children())[:-1])
    backbone_out = backbone_full.fc.in_features

    image_head = torch.nn.Sequential(
        torch.nn.Linear(backbone_out, fusion_hidden),
        torch.nn.BatchNorm1d(fusion_hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.3),
    )
    tabular_head = torch.nn.Sequential(
        torch.nn.Linear(num_tab, tabular_hidden),
        torch.nn.BatchNorm1d(tabular_hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(tabular_hidden, tabular_hidden),
        torch.nn.BatchNorm1d(tabular_hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
    )
    classifier = torch.nn.Sequential(
        torch.nn.Linear(fusion_hidden + tabular_hidden, fusion_hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(fusion_hidden, len(label_mapping)),
    )

    # assemble into Module with matching attribute names
    model = torch.nn.Module()
    model.backbone = backbone
    model.image_head = image_head
    model.tabular_head = tabular_head
    model.classifier = classifier
    # load weights
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    def predict(loader):
        all_logits = []
        all_targets = []
        all_probs = []
        with torch.no_grad():
            for imgs, feats, labels in loader:
                imgs = imgs.to(device)
                feats = feats.to(device)
                labels = labels.to(device)
                vis = model.backbone(imgs).flatten(1)
                vis = model.image_head(vis)
                # the training script saved tabular head under `tabular_head`
                tab = model.tabular_head(feats)
                fused = torch.cat([vis, tab], dim=1)
                logits = model.classifier(fused)
                probs = torch.softmax(logits, dim=1)
                all_logits.append(logits.cpu())
                all_targets.append(labels.cpu())
                all_probs.append(probs.cpu())
        logits = torch.cat(all_logits, dim=0)
        targets = torch.cat(all_targets, dim=0)
        probs = torch.cat(all_probs, dim=0)
        preds = torch.argmax(logits, dim=1)
        return preds.numpy(), targets.numpy(), probs.numpy()

    val_preds, val_targets, val_probs = predict(val_loader)
    test_preds, test_targets, test_probs = predict(test_loader)

    val_report = classification_report(val_targets, val_preds, target_names=[label_mapping[i] for i in sorted(label_mapping.keys())], output_dict=True)
    val_cm = confusion_matrix(val_targets, val_preds)
    test_report = classification_report(test_targets, test_preds, target_names=[label_mapping[i] for i in sorted(label_mapping.keys())], output_dict=True)
    test_cm = confusion_matrix(test_targets, test_preds)

    try:
        val_roc = roc_auc_score(val_targets, val_probs, average="macro", multi_class="ovr")
        val_roc_pc = roc_auc_score(val_targets, val_probs, average=None, multi_class="ovr")
    except Exception:
        val_roc = None
        val_roc_pc = None

    try:
        test_roc = roc_auc_score(test_targets, test_probs, average="macro", multi_class="ovr")
        test_roc_pc = roc_auc_score(test_targets, test_probs, average=None, multi_class="ovr")
    except Exception:
        test_roc = None
        test_roc_pc = None

    render_confusion_matrix(test_cm, [label_mapping[i] for i in sorted(label_mapping.keys())], figure_out)
    update_metrics(metrics_path, test_report, test_cm, [label_mapping[i] for i in sorted(label_mapping.keys())], test_roc, test_roc_pc)

    print("✅ Multimodal evaluation complete")
    print(f"Metrics updated at {metrics_path}")
    print(f"Confusion matrix saved at {figure_out}")


if __name__ == '__main__':
    main()
