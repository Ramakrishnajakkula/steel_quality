# Model Development Notes

## Baseline Image Classifier

- Script: `scripts/train_baseline.py`
- Architecture: ResNet-18 (prefers ImageNet pretrained weights, falls back to random initialisation if download fails) with dropout-tuned classification head.
- Input pipeline:
  - Uses `data/processed/manifests/images_manifest.csv` for train/val/test splits.
  - Training augmentations: random resized crop, horizontal flip, colour jitter.
  - Evaluation transforms: resize → centre crop.
  - Normalisation statistics read from `data/processed/statistics/image_stats.json`.
- Class imbalance handled via `WeightedRandomSampler`.
- Outputs:
  - Checkpoint: `models/checkpoints/resnet18_baseline.pt` (best validation accuracy).
  - Metrics log: `models/metrics/baseline_metrics.json` (epoch history + test results).

## Evaluation Utilities

- Script: `scripts/evaluate_baseline.py`
- Purpose: Loads the saved checkpoint, recomputes metrics on the test split, writes a full classification report into `models/metrics/baseline_metrics.json`, and exports `reports/figures/baseline_confusion_matrix.png`.
- Usage:

```powershell
.\.venv\Scripts\Activate
python scripts\evaluate_baseline.py --batch-size 64 --num-workers 0
```

## Multimodal Prototype

- Script: `scripts/train_multimodal.py`
- Architecture: ResNet-18 image encoder fused with a two-layer MLP over tabular descriptors. The tabular branch now ingests both engineered image statistics (intensity, entropy, edge features) and aggregated ultrasonic/eddy signal summaries generated during feature engineering. Branch embeddings are concatenated before final classification.
- Dependencies: requires `data/processed/features/image_features.csv` plus `data/processed/features/signal_features.csv` and the merged aggregates produced by `scripts/engineer_features.py`.
- Outputs:
  - Checkpoint: `models/checkpoints/multimodal_resnet18.pt`.
  - Metrics log: `models/metrics/multimodal_metrics.json` (train/val history + test metrics, classification report, ROC-AUC, confusion matrix).
- Usage:

```powershell
.\.venv\Scripts\Activate
python scripts\train_multimodal.py --epochs 5 --batch-size 32 --num-workers 0
```

> **Observation:** Incorporating cached ImageNet weights and fused signal statistics pushed validation accuracy to 0.79 and test accuracy to 0.77, comfortably outperforming the baseline while improving macro ROC-AUC (0.90 vs 0.69).

### Inference Entry Point

- Script: `scripts/predict.py`
- Purpose: Load the multimodal checkpoint, recover engineered features for a manifest sample, and emit per-class probabilities.
- Example:

```powershell
python scripts\predict.py --sample-id data/processed/images/test/corrosion/corrosion_0001.jpg
# or provide a standalone image
python scripts\predict.py --image-path path\to\local_photo.jpg
```

> Ensure `scripts/engineer_features.py` has been run so the required CSVs exist before calling the inference helper.

### Flask UI Prototype

- App: `app/app.py`
- Purpose: Lightweight dashboard + JSON API for browsing manifest samples and viewing multimodal predictions without touching the CLI.
- Usage:

```powershell
set FLASK_APP=app.app
flask run --debug
```

Navigate to `http://127.0.0.1:5000` and select any processed sample to visualise top-k probabilities. POST JSON (`{"sample_id": ..., "top_k": 4}`) to `/api/predict` for programmatic access.

The dashboard streams the selected manifest image (or any uploaded ad-hoc photo) for quick visual inspection alongside the probability table.

## Usage

```powershell
.\.venv\Scripts\Activate
python scripts\train_baseline.py --epochs 3 --batch-size 32 --max-train-samples 1000 --max-val-samples 300
```

Adjust epochs/batch-size based on hardware. Set `--max-train-samples` for quick smoke tests.

## Next Steps

1. Link raw ultrasonic/eddy files to individual image IDs so per-sample signal embeddings can replace aggregate statistics.
2. Experiment with advanced augmentations (CutMix, MixUp) and focal or class-balanced loss to tighten minority-class recall.
3. Prepare an inference script or service stub that loads the multimodal checkpoint and reproduces preprocessing.
