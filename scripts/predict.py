"""CLI and reusable helpers for running multimodal model inference.

The module exposes :func:`load_inference_bundle` and :func:`run_inference` so other
applications (e.g. the Flask UI) can reuse the exact preprocessing + model
loading routine used by the training scripts.

Example
-------
```
python scripts\\predict.py --sample-id data/processed/images/test/corrosion/corrosion_0001.jpg
```
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models, transforms


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "checkpoints" / "multimodal_resnet18.pt"
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "processed" / "manifests" / "images_manifest.csv"
DEFAULT_IMAGE_ROOT = PROJECT_ROOT
DEFAULT_IMAGE_STATS = PROJECT_ROOT / "data" / "processed" / "statistics" / "image_stats.json"
IMAGE_FEATURE_PATH = PROJECT_ROOT / "data" / "processed" / "features" / "image_features.csv"
SIGNAL_FEATURE_PATH = PROJECT_ROOT / "data" / "processed" / "features" / "signal_features.csv"

__all__ = [
    "InferenceBundle",
    "load_inference_bundle",
    "run_inference",
]


@dataclass
class InferenceBundle:
    """Container for assets required to execute multimodal inference quickly."""

    model: torch.nn.Module
    feature_map: Dict[str, np.ndarray]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    idx_to_label: Dict[int, str]
    manifest: pd.DataFrame
    transform: transforms.Compose
    device: torch.device
    image_root: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-sample inference with the multimodal model")
    parser.add_argument("--sample-id", help="Filepath key from images_manifest.csv (e.g. data/processed/images/val/...)" )
    parser.add_argument("--image-path", type=Path, help="Path to a local image for ad-hoc predictions")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="Path to model checkpoint")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to images manifest CSV")
    parser.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT, help="Base path prepended to sample-id for loading the image")
    parser.add_argument("--top-k", type=int, default=4, help="Number of highest probability classes to display")
    args = parser.parse_args()
    if bool(args.sample_id) == bool(args.image_path):
        parser.error("Provide exactly one of --sample-id or --image-path.")
    return args


def build_feature_map(
    manifest: pd.DataFrame,
    image_features_path: Path,
    signal_features_path: Path,
    expected_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], List[str]]:
    image_df = pd.read_csv(image_features_path)
    if image_df.empty:
        raise ValueError("Image feature file is empty. Run engineer_features.py first.")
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
        feature_map[sample_id] = np.concatenate(parts).astype(np.float32)
        kept_rows.append(idx)

    pruned_manifest = manifest.iloc[kept_rows].reset_index(drop=True)

    if expected_columns is not None:
        current = combined_columns
        if set(expected_columns) != set(current):
            raise ValueError("Feature columns produced on disk do not match checkpoint ordering.")
        reorder = [current.index(col) for col in expected_columns]
        for sid, vec in feature_map.items():
            feature_map[sid] = vec[reorder]
        combined_columns = expected_columns

    return pruned_manifest, feature_map, combined_columns


def load_checkpoint(checkpoint: Path, device: torch.device):
    payload = torch.load(checkpoint, map_location=device)
    label_mapping = {int(k): v for k, v in payload["label_mapping"].items()}
    state_dict = payload["model_state_dict"]
    feature_mean = np.array(payload.get("feature_mean", []), dtype=np.float32)
    feature_std = np.array(payload.get("feature_std", []), dtype=np.float32)
    feature_columns = payload.get("feature_columns", [])
    config = payload.get("config", {})
    return label_mapping, state_dict, feature_mean, feature_std, feature_columns, config


def build_transform(stats_path: Path) -> transforms.Compose:
    with stats_path.open("r", encoding="utf-8") as fp:
        stats = json.load(fp)
    mean = stats.get("mean", [0.485, 0.456, 0.406])
    std = stats.get("std", [0.229, 0.224, 0.225])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def build_model(state_dict: Dict[str, torch.Tensor], num_tabular: int, num_classes: int, config: Dict[str, int], device: torch.device) -> torch.nn.Module:
    tab_hidden = config.get("tabular_hidden", 128)
    fus_hidden = config.get("fusion_hidden", 256)

    try:
        backbone_full = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    except Exception:
        backbone_full = models.resnet18(weights=None)
    backbone = torch.nn.Sequential(*list(backbone_full.children())[:-1])
    backbone_out = backbone_full.fc.in_features

    image_head = torch.nn.Sequential(
        torch.nn.Linear(backbone_out, fus_hidden),
        torch.nn.BatchNorm1d(fus_hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.3),
    )
    tabular_head = torch.nn.Sequential(
        torch.nn.Linear(num_tabular, tab_hidden),
        torch.nn.BatchNorm1d(tab_hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(tab_hidden, tab_hidden),
        torch.nn.BatchNorm1d(tab_hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
    )
    classifier = torch.nn.Sequential(
        torch.nn.Linear(fus_hidden + tab_hidden, fus_hidden),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.3),
        torch.nn.Linear(fus_hidden, num_classes),
    )

    model = torch.nn.Module()
    model.backbone = backbone
    model.image_head = image_head
    model.tabular_head = tabular_head
    model.classifier = classifier
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def load_inference_bundle(
    checkpoint: Path = DEFAULT_CHECKPOINT,
    manifest_path: Path = DEFAULT_MANIFEST,
    image_root: Path = DEFAULT_IMAGE_ROOT,
    image_stats_path: Path = DEFAULT_IMAGE_STATS,
    image_features_path: Path = IMAGE_FEATURE_PATH,
    signal_features_path: Path = SIGNAL_FEATURE_PATH,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest_df = pd.read_csv(manifest_path)

    label_mapping, state_dict, feature_mean, feature_std, feature_columns, config = load_checkpoint(checkpoint, device)
    pruned_manifest, feature_map, _ = build_feature_map(
        manifest_df,
        image_features_path,
        signal_features_path,
        expected_columns=feature_columns,
    )

    if feature_mean.size == 0 or feature_std.size == 0:
        train_rows = pruned_manifest[pruned_manifest["split"] == "train"]["filepath"].tolist()
        train_features = np.stack([feature_map[f] for f in train_rows], axis=0)
        feature_mean = train_features.mean(axis=0).astype(np.float32)
        feature_std = train_features.std(axis=0).astype(np.float32)
        feature_std[feature_std < 1e-6] = 1.0

    transform = build_transform(image_stats_path)
    model = build_model(state_dict, len(feature_mean), len(label_mapping), config, device)
    idx_to_label = {idx: label for idx, label in label_mapping.items()}

    return InferenceBundle(
        model=model,
        feature_map=feature_map,
        feature_mean=feature_mean,
        feature_std=feature_std,
        idx_to_label=idx_to_label,
        manifest=pruned_manifest,
        transform=transform,
        device=device,
        image_root=image_root,
    )


def run_inference(
    bundle: InferenceBundle,
    sample_id: Optional[str] = None,
    image_path: Optional[Path] = None,
    top_k: int = 4,
):
    if bool(sample_id) == bool(image_path):
        raise ValueError("Provide exactly one of sample_id or image_path.")

    input_type: str
    metadata: Dict[str, Optional[str]] = {}

    if sample_id is not None:
        if sample_id not in bundle.feature_map:
            raise ValueError(
                f"Sample '{sample_id}' not found or missing engineered features. Ensure engineer_features.py has been run."
            )
        image_path = (bundle.image_root / sample_id).resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Image file not found at {image_path}")
        features = bundle.feature_map[sample_id]
        norm_features = (features - bundle.feature_mean) / bundle.feature_std
        match = bundle.manifest[bundle.manifest["filepath"] == sample_id]
        if not match.empty:
            row = match.iloc[0]
            metadata = {"split": row["split"], "label": row["label"]}
        input_type = "manifest"
    else:
        resolved = Path(image_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Image file not found at {resolved}")
        image_path = resolved
        norm_features = np.zeros_like(bundle.feature_mean, dtype=np.float32)
        input_type = "upload"
        sample_id = str(image_path)

    image = Image.open(image_path).convert("RGB")
    image_tensor = bundle.transform(image).unsqueeze(0).to(bundle.device)
    feature_tensor = torch.from_numpy(norm_features.astype(np.float32)).unsqueeze(0).to(bundle.device)

    with torch.no_grad():
        visual = bundle.model.backbone(image_tensor).flatten(1)
        visual = bundle.model.image_head(visual)
        stats_vec = bundle.model.tabular_head(feature_tensor)
        fused = torch.cat([visual, stats_vec], dim=1)
        logits = bundle.model.classifier(fused)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

    predicted_idx = int(np.argmax(probs))
    predicted_label = bundle.idx_to_label[predicted_idx]
    all_probabilities = {bundle.idx_to_label[i]: float(prob) for i, prob in enumerate(probs)}
    sorted_probs = sorted(all_probabilities.items(), key=lambda x: x[1], reverse=True)

    return {
        "sample_id": sample_id,
        "input_type": input_type,
        "image_path": str(image_path),
        "predicted_label": predicted_label,
        "probabilities": [
            {"label": label, "probability": float(prob)}
            for label, prob in sorted_probs[:max(1, top_k)]
        ],
        "all_probabilities": all_probabilities,
        "metadata": metadata,
    }


def format_probabilities(prediction: Dict[str, object]) -> str:
    rows = [f"{entry['label']:>12}: {entry['probability'] * 100:6.2f}%" for entry in prediction["probabilities"]]
    return "\n".join(rows)


def main() -> None:
    args = parse_args()
    bundle = load_inference_bundle(
        checkpoint=args.checkpoint,
        manifest_path=args.manifest,
        image_root=args.image_root,
    )
    prediction = run_inference(
        bundle,
        sample_id=args.sample_id,
        image_path=args.image_path,
        top_k=args.top_k,
    )

    print("✅ Inference complete")
    if prediction["input_type"] == "manifest":
        print(f"Sample: {prediction['sample_id']}")
        if prediction.get("metadata"):
            print(
                f"Split/Label: {prediction['metadata'].get('split')} / {prediction['metadata'].get('label')}"
            )
    else:
        print(f"Uploaded image: {prediction['image_path']}")
    print(f"Predicted label: {prediction['predicted_label']}")
    print("\nTop probabilities:")
    print(format_probabilities(prediction))


if __name__ == "__main__":
    main()
