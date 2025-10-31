"""Generate engineered features for images and signal modalities.

Outputs stored under `data/processed/features/`:
- `image_features.csv`: texture / intensity summaries per image sample.
- `signal_features.csv`: statistical descriptors for ultrasonic and eddy-current signals.
- `aggregated_features.csv`: merged view combining available modalities (left join on sample labels + split).

Usage
-----
```
.\.venv\Scripts\Activate
python scripts\engineer_features.py --max-image-samples 200 --max-signal-samples 400
```
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from PIL import Image


@dataclass
class FeaturePaths:
    project_root: Path

    @property
    def processed_root(self) -> Path:
        return self.project_root / "data" / "processed"

    @property
    def manifests_dir(self) -> Path:
        return self.processed_root / "manifests"

    @property
    def features_dir(self) -> Path:
        return self.processed_root / "features"


@dataclass
class FeatureEngineer:
    paths: FeaturePaths

    def __post_init__(self) -> None:
        self.paths.features_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def engineer_image_features(self, max_samples: Optional[int] = None) -> pd.DataFrame:
        manifest_path = self.paths.manifests_dir / "images_manifest.csv"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Image manifest not found at {manifest_path}. Run prepare_datasets.py first.")
        manifest = pd.read_csv(manifest_path)
        if max_samples is not None:
            manifest = manifest.sample(n=min(len(manifest), max_samples), random_state=42)

        feature_rows: List[Dict[str, float]] = []
        for _, row in manifest.iterrows():
            image_path = self.paths.project_root / row["filepath"]
            feats = self._extract_image_features(image_path)
            feature_rows.append({
                "sample_id": row["filepath"],
                "split": row["split"],
                "label": row["label"],
                **feats,
            })

        features_df = pd.DataFrame(feature_rows)
        output_path = self.paths.features_dir / "image_features.csv"
        features_df.to_csv(output_path, index=False)
        print(f"📝 Image features saved to {output_path}")
        return features_df

    # ------------------------------------------------------------------
    def engineer_signal_features(self, max_samples: Optional[int] = None) -> pd.DataFrame:
        manifest_path = self.paths.manifests_dir / "signals_manifest.csv"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Signal manifest not found at {manifest_path}. Run prepare_datasets.py first.")
        manifest = pd.read_csv(manifest_path)
        if manifest.empty:
            print("⚠️  Signal manifest is empty; skipping feature computation.")
            return manifest
        if max_samples is not None:
            manifest = manifest.groupby(["modality", "split"]).apply(
                lambda g: g.sample(n=min(len(g), max_samples), random_state=42)
            ).reset_index(drop=True)

        feature_rows: List[Dict[str, float]] = []
        for _, row in manifest.iterrows():
            signal_path = self.paths.project_root / row["filepath"]
            feats = self._extract_signal_features(signal_path)
            feature_rows.append({
                "sample_id": row["filepath"],
                "modality": row["modality"],
                "split": row["split"],
                "label": row["label"],
                **feats,
            })

        features_df = pd.DataFrame(feature_rows)
        output_path = self.paths.features_dir / "signal_features.csv"
        features_df.to_csv(output_path, index=False)
        print(f"📝 Signal features saved to {output_path}")
        return features_df

    # ------------------------------------------------------------------
    def write_aggregated_view(
        self,
        image_features: pd.DataFrame,
        signal_features: pd.DataFrame,
    ) -> None:
        if image_features.empty and signal_features.empty:
            print("⚠️  No features to aggregate; skipping merged view.")
            return

        agg_rows: List[Dict[str, float]] = []
        if not image_features.empty:
            common_cols = [c for c in image_features.columns if c in {"split", "label"}]
            grouped = image_features.groupby(common_cols)
            for keys, group in grouped:
                key_dict = dict(zip(common_cols, keys if isinstance(keys, tuple) else (keys,)))
                key_dict["image_feature_count"] = len(group)
                agg_rows.append(key_dict)
        if not signal_features.empty:
            for _, row in signal_features.iterrows():
                agg_rows.append({
                    "split": row["split"],
                    "label": row["label"],
                    f"signal_{row['modality']}_sample": row["sample_id"],
                })

        aggregated_df = pd.DataFrame(agg_rows)
        output_path = self.paths.features_dir / "aggregated_features.csv"
        aggregated_df.to_csv(output_path, index=False)
        print(f"🔗 Aggregated feature overview saved to {output_path}")

    # ------------------------------------------------------------------
    def _extract_image_features(self, path: Path) -> Dict[str, float]:
        with Image.open(path) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        gray = arr.mean(axis=2)
        intensity_mean = float(gray.mean())
        intensity_std = float(gray.std())
        contrast = float(gray.max() - gray.min())
        # Approximate gradient using forward differences (avoids extra deps)
        gx = np.abs(np.diff(gray, axis=1)).mean()
        gy = np.abs(np.diff(gray, axis=0)).mean()
        edge_magnitude = float((gx + gy) / 2.0)
        histogram, _ = np.histogram(gray, bins=32, range=(0.0, 1.0), density=True)
        histogram += 1e-12
        entropy = float(-(histogram * np.log(histogram)).sum())
        return {
            "intensity_mean": intensity_mean,
            "intensity_std": intensity_std,
            "intensity_contrast": contrast,
            "edge_magnitude": edge_magnitude,
            "gray_entropy": entropy,
            "red_mean": float(arr[:, :, 0].mean()),
            "green_mean": float(arr[:, :, 1].mean()),
            "blue_mean": float(arr[:, :, 2].mean()),
        }

    def _extract_signal_features(self, path: Path) -> Dict[str, float]:
        signal = np.load(path)
        signal = signal.astype(np.float32).ravel()
        mean = float(signal.mean())
        std = float(signal.std())
        maximum = float(signal.max())
        minimum = float(signal.min())
        median = float(np.median(signal))
        energy = float(np.mean(signal ** 2))
        peak_to_peak = float(maximum - minimum)
        # Spectral centroid via magnitude-weighted frequency average
        spectrum = np.fft.rfft(signal)
        magnitudes = np.abs(spectrum)
        freqs = np.fft.rfftfreq(signal.size, d=1.0)
        if magnitudes.sum() == 0:
            centroid = 0.0
        else:
            centroid = float(np.sum(freqs * magnitudes) / np.sum(magnitudes))
        return {
            "mean": mean,
            "std": std,
            "median": median,
            "min": minimum,
            "max": maximum,
            "energy": energy,
            "peak_to_peak": peak_to_peak,
            "spectral_centroid": centroid,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Engineer features for image and signal modalities.")
    parser.add_argument("--max-image-samples", type=int, default=None, help="Optional subsample for images.")
    parser.add_argument("--max-signal-samples", type=int, default=None, help="Optional subsample per signal group.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[1]
    engineer = FeatureEngineer(FeaturePaths(root))
    image_features = engineer.engineer_image_features(max_samples=args.max_image_samples)
    signal_features = engineer.engineer_signal_features(max_samples=args.max_signal_samples)
    engineer.write_aggregated_view(image_features, signal_features)
    print("✅ Feature engineering complete")


if __name__ == "__main__":
    main()
