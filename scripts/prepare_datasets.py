"""Preprocess raw datasets into train/val/test splits for modelling.

Outputs
-------
- data/processed/images/{train,val,test}/{label}/image.jpg
- data/processed/signals/{modality}/{train,val,test}/{label}/*.npy
- data/processed/manifests/{images,signals}_manifest.csv describing samples
- data/processed/statistics/dataset_stats.json summarising counts and normalisation metrics

Assumptions
-----------
- Raw Severstal images organised under data/raw/1_surface_defects/<label>/.
- Synthetic signals stored in data/raw/3_ultrasonic_signals/ and data/raw/4_eddy_current_data/.
"""
from __future__ import annotations

import json
import math
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split


@dataclass
class SplitConfig:
    train: float = 0.7
    val: float = 0.15
    test: float = 0.15
    random_seed: int = 42

    def validate(self) -> None:
        total = self.train + self.val + self.test
        if not math.isclose(total, 1.0, rel_tol=1e-3):
            raise ValueError(f"Split ratios must sum to 1.0 (received {total:.3f})")


@dataclass
class DataPreparer:
    project_root: Path
    split_config: SplitConfig = SplitConfig()

    def __post_init__(self) -> None:
        self.raw_root = self.project_root / "data" / "raw"
        self.processed_root = self.project_root / "data" / "processed"
        self.images_raw_dir = self.raw_root / "1_surface_defects"
        self.ultra_raw_dir = self.raw_root / "3_ultrasonic_signals"
        self.eddy_raw_dir = self.raw_root / "4_eddy_current_data"
        self.images_out_dir = self.processed_root / "images"
        self.signals_out_dir = self.processed_root / "signals"
        self.manifests_dir = self.processed_root / "manifests"
        self.stats_dir = self.processed_root / "statistics"
        self._ensure_dirs()
        self.split_config.validate()

    # ------------------------------------------------------------------
    def _ensure_dirs(self) -> None:
        for directory in [
            self.images_out_dir,
            self.signals_out_dir,
            self.manifests_dir,
            self.stats_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def prepare_images(self) -> pd.DataFrame:
        print("🪄 Preparing image dataset splits...")
        samples = self._gather_image_samples()
        if not samples:
            raise FileNotFoundError("No image samples found under 1_surface_defects.")

        df = pd.DataFrame(samples, columns=["path", "label"])
        train_df, val_df, test_df = self._split_dataframe(df)
        manifest_rows: List[Dict[str, str]] = []

        for split_name, split_df in zip(["train", "val", "test"], [train_df, val_df, test_df]):
            for _, row in split_df.iterrows():
                src = Path(row["path"])
                dest = self.images_out_dir / split_name / row["label"] / src.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dest)
                manifest_rows.append({
                    "split": split_name,
                    "label": row["label"],
                    "filepath": str(dest.relative_to(self.project_root)),
                    "source": "severstal",
                })

        manifest_df = pd.DataFrame(manifest_rows)
        manifest_path = self.manifests_dir / "images_manifest.csv"
        manifest_df.to_csv(manifest_path, index=False)
        print(f"✅ Image manifest saved to {manifest_path}")

        stats = self._compute_image_stats([Path(row["filepath"]) for row in manifest_rows])
        stats_path = self.stats_dir / "image_stats.json"
        with stats_path.open("w", encoding="utf-8") as fp:
            json.dump(stats, fp, indent=2)
        print(f"📊 Image statistics saved to {stats_path}")
        return manifest_df

    # ------------------------------------------------------------------
    def prepare_signals(self) -> pd.DataFrame:
        print("🪄 Preparing signal dataset splits...")
        manifest_rows: List[Dict[str, str]] = []
        for modality, raw_dir in {
            "ultrasonic": self.ultra_raw_dir,
            "eddy": self.eddy_raw_dir,
        }.items():
            samples = self._gather_signal_samples(raw_dir)
            if not samples:
                print(f"⚠️  No samples found for modality '{modality}'. Skipping.")
                continue
            df = pd.DataFrame(samples, columns=["path", "label"])
            train_df, val_df, test_df = self._split_dataframe(df)
            for split_name, split_df in zip(["train", "val", "test"], [train_df, val_df, test_df]):
                for _, row in split_df.iterrows():
                    src = Path(row["path"])
                    dest = self.signals_out_dir / modality / split_name / row["label"] / src.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dest)
                    manifest_rows.append({
                        "modality": modality,
                        "split": split_name,
                        "label": row["label"],
                        "filepath": str(dest.relative_to(self.project_root)),
                        "source": "synthetic",
                    })

        manifest_df = pd.DataFrame(manifest_rows)
        manifest_path = self.manifests_dir / "signals_manifest.csv"
        manifest_df.to_csv(manifest_path, index=False)
        print(f"✅ Signal manifest saved to {manifest_path}")
        return manifest_df

    # ------------------------------------------------------------------
    def _gather_image_samples(self) -> List[Tuple[str, str]]:
        samples: List[Tuple[str, str]] = []
        for label_dir in sorted(self.images_raw_dir.glob("*")):
            if not label_dir.is_dir():
                continue
            label = label_dir.name
            for image_path in label_dir.glob("*.jpg"):
                samples.append((str(image_path), label))
            for image_path in label_dir.glob("*.png"):
                samples.append((str(image_path), label))
        return samples

    def _gather_signal_samples(self, root: Path) -> List[Tuple[str, str]]:
        samples: List[Tuple[str, str]] = []
        for label_dir in sorted(root.glob("*")):
            if not label_dir.is_dir():
                continue
            label = label_dir.name
            for npy in label_dir.glob("*.npy"):
                samples.append((str(npy), label))
        return samples

    def _split_dataframe(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        stratify_labels = df["label"] if df["label"].nunique() > 1 else None
        train_df, temp_df = train_test_split(
            df,
            test_size=(1 - self.split_config.train),
            stratify=stratify_labels,
            random_state=self.split_config.random_seed,
        )
        relative_val = self.split_config.val / (self.split_config.val + self.split_config.test)
        stratify_temp = temp_df["label"] if temp_df["label"].nunique() > 1 else None
        val_df, test_df = train_test_split(
            temp_df,
            test_size=(1 - relative_val),
            stratify=stratify_temp,
            random_state=self.split_config.random_seed,
        )
        return train_df, val_df, test_df

    def _compute_image_stats(self, rel_paths: Iterable[Path]) -> Dict[str, float]:
        print("📏 Computing dataset mean/std for normalisation (this may take a minute)...")
        means: List[np.ndarray] = []
        stds: List[np.ndarray] = []
        for rel_path in rel_paths:
            img_path = self.project_root / rel_path
            if not img_path.exists():
                continue
            with Image.open(img_path) as img:
                arr = np.asarray(img).astype(np.float32) / 255.0
                if arr.ndim == 2:  # grayscale
                    arr = np.expand_dims(arr, axis=-1)
                means.append(arr.mean(axis=(0, 1)))
                stds.append(arr.std(axis=(0, 1)))
        if not means:
            raise RuntimeError("Unable to compute image statistics; no images found.")
        mean = np.mean(np.stack(means, axis=0), axis=0)
        std = np.mean(np.stack(stds, axis=0), axis=0)
        return {
            "mean": mean.tolist(),
            "std": std.tolist(),
            "channels": len(mean),
        }

    # ------------------------------------------------------------------
    def write_summary(self, image_manifest: pd.DataFrame, signal_manifest: pd.DataFrame) -> None:
        image_counts: Dict[str, Dict[str, int]] = {}
        if not image_manifest.empty:
            for split, group in image_manifest.groupby("split"):
                image_counts[split] = group["label"].value_counts().to_dict()

        signal_counts: Dict[str, Dict[str, Dict[str, int]]] = {}
        if not signal_manifest.empty:
            for modality, modality_df in signal_manifest.groupby("modality"):
                signal_counts[modality] = {}
                for split, split_df in modality_df.groupby("split"):
                    signal_counts[modality][split] = split_df["label"].value_counts().to_dict()

        summary = {
            "splits": {
                "images": image_counts,
                "signals": signal_counts,
            }
        }
        summary_path = self.stats_dir / "dataset_summary.json"
        with summary_path.open("w", encoding="utf-8") as fp:
            json.dump(summary, fp, indent=2)
        print(f"📄 Summary saved to {summary_path}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    preparer = DataPreparer(root)
    images_manifest = preparer.prepare_images()
    signals_manifest = preparer.prepare_signals()
    preparer.write_summary(images_manifest, signals_manifest)
