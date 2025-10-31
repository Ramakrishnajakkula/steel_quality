# Data Preparation Pipeline

This document summarises the preprocessing performed in **Part 2 – Data Preparation & Feature Engineering**.

## Objectives

- Split raw assets into reproducible train/validation/test partitions.
- Materialise manifests and normalisation parameters for modelling.
- Maintain traceability between processed artefacts and original sources.

## Process Overview

1. **Image Preparation** (`scripts/prepare_datasets.py` → `prepare_images()`)

   - Reads labelled folders from `data/raw/1_surface_defects/` (Severstal download).
   - Stratified split: 70% train, 15% validation, 15% test (configurable).
   - Copies images to `data/processed/images/<split>/<label>/`.
   - Records metadata in `data/processed/manifests/images_manifest.csv` with columns:
     `split`, `label`, `filepath`, `source`.
   - Computes channel-wise pixel mean/std for normalisation (`data/processed/statistics/image_stats.json`).

2. **Signal Preparation** (`prepare_signals()`)

   - Ingests synthetic ultrasonic (`data/raw/3_ultrasonic_signals`) and eddy-current (`data/raw/4_eddy_current_data`) `.npy` files.
   - Stratified split with identical ratios per modality.
   - Copies to `data/processed/signals/<modality>/<split>/<label>/`.
   - Writes manifest `data/processed/manifests/signals_manifest.csv` describing modality, split, label, and relative path.

3. **Summary Reporting** (`write_summary()`)

   - Aggregates class counts per split for images and signals.
   - Saves machine-readable report at `data/processed/statistics/dataset_summary.json`.

4. **Feature Engineering** (`scripts/engineer_features.py`)
   - Computes lightweight texture descriptors for each processed image sample (intensity statistics, edge magnitude, entropy).
   - Extracts statistical + spectral summaries from ultrasonic and eddy-current signals (mean, std, energy, spectral centroid, etc.).
   - Persists modality-specific feature tables to `data/processed/features/{image,signal}_features.csv` and a high-level summary `aggregated_features.csv`.

## How to Run

```powershell
# Activate virtual environment first
.\.venv\Scripts\Activate
python scripts\prepare_datasets.py

# Optional: engineer complementary features after preprocessing
python scripts\engineer_features.py --max-image-samples 500 --max-signal-samples 500
```

Environment variables are not required. Update split ratios by editing `SplitConfig` in the script (ensure they sum to 1.0).

## Outputs

- `data/processed/images/...` – training-ready image folders.
- `data/processed/signals/...` – training-ready signal folders by modality.
- `data/processed/manifests/images_manifest.csv` – tabular listing for images.
- `data/processed/manifests/signals_manifest.csv` – tabular listing for signals.
- `data/processed/statistics/image_stats.json` – mean/std for normalisation.
- `data/processed/statistics/dataset_summary.json` – split counts.
- `data/processed/features/image_features.csv` – per-image feature vectors.
- `data/processed/features/signal_features.csv` – per-signal feature vectors with modality column.
- `data/processed/features/aggregated_features.csv` – merged overview linking splits/labels to available modalities.

## Next Steps

- Investigate richer descriptors (e.g., wavelet features, Haralick textures) if the baseline fusion model underperforms.
- Hook manifests and engineered features into Part 3 data loaders for multi-modal experiments.
- Extend manifests with additional metadata (e.g., defect severity, synthetic parameters) as more raw inputs become available.
