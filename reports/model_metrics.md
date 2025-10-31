# Baseline Model Metrics

## Training Configuration

- Script: `scripts/train_baseline.py`
- Epochs: 3
- Batch size: 32
- Max train samples: 200
- Max validation samples: 100
- Data workers: 0
- Learning rate: 1e-4
- Weight decay: 1e-4
- Pretrained weights: unavailable (fallback to random initialisation)

## Validation Performance

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
| ----- | ---------- | --------- | -------- | ------- |
| 1     | 1.3287     | 0.3950    | 1.9431   | 0.0800  |
| 2     | 1.2283     | 0.4300    | 0.8829   | 0.7100  |
| 3     | 1.1935     | 0.5000    | 1.0026   | 0.5700  |

## Test Performance

- Test loss: 1.0704
- Test accuracy: 0.5296

## Classification Report

| Class            | Precision | Recall | F1    | Support |
| ---------------- | --------- | ------ | ----- | ------- |
| corrosion        | 0.000     | 0.000  | 0.000 | 120     |
| cracks           | 0.194     | 0.644  | 0.298 | 135     |
| pitting          | 0.779     | 0.617  | 0.689 | 773     |
| scratches        | 0.000     | 0.000  | 0.000 | 37      |
| **Macro Avg**    | 0.243     | 0.315  | 0.247 | 1,065   |
| **Weighted Avg** | 0.590     | 0.530  | 0.538 | 1,065   |

Confusion matrix figure: `reports/figures/baseline_confusion_matrix.png`.

## ROC-AUC (One-vs-Rest)

| Class         | ROC-AUC |
| ------------- | ------- |
| corrosion     | 0.723   |
| cracks        | 0.683   |
| pitting       | 0.593   |
| scratches     | 0.763   |
| **Macro OvR** | 0.691   |

## Artifacts

- Checkpoint: `models/checkpoints/resnet18_baseline.pt`
- Metrics JSON: `models/metrics/baseline_metrics.json`
  - Confusion matrix: `reports/figures/baseline_confusion_matrix.png`

---

# Multimodal Prototype Metrics

## Training Configuration

- Script: `scripts/train_multimodal.py`
- Epochs: 5
- Batch size: 32
- Max train samples: —
- Max validation samples: —
- Max test samples: —
- Data workers: 0
- Learning rate: 1e-4
- Weight decay: 1e-4
- Tabular hidden size: 128
- Fusion hidden size: 256
- Pretrained weights: ImageNet (cached manually)

## Validation Performance

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
| ----- | ---------- | --------- | -------- | ------- |
| 1     | 0.8048     | 0.7112    | 0.9898   | 0.5536  |
| 2     | 0.5014     | 0.8258    | 0.7330   | 0.7086  |
| 3     | 0.4027     | 0.8598    | 0.5884   | 0.7735  |
| 4     | 0.3110     | 0.8975    | 0.6267   | 0.7321  |
| 5     | 0.2918     | 0.9041    | 0.5674   | 0.7932  |

## Test Performance

- Test loss: 0.6038
- Test accuracy: 0.7709

## Classification Report

| Class            | Precision | Recall | F1    | Support |
| ---------------- | --------- | ------ | ----- | ------- |
| corrosion        | 0.618     | 0.633  | 0.626 | 120     |
| cracks           | 0.583     | 0.548  | 0.565 | 135     |
| pitting          | 0.876     | 0.840  | 0.857 | 773     |
| scratches        | 0.297     | 0.595  | 0.396 | 37      |
| **Macro Avg**    | 0.593     | 0.654  | 0.611 | 1,065   |
| **Weighted Avg** | 0.790     | 0.771  | 0.778 | 1,065   |

## ROC-AUC (One-vs-Rest)

| Class         | ROC-AUC |
| ------------- | ------- |
| corrosion     | 0.934   |
| cracks        | 0.884   |
| pitting       | 0.841   |
| scratches     | 0.924   |
| **Macro OvR** | 0.896   |

## Notes

- Cached ImageNet weights plus fused signal aggregates boosted validation accuracy to 0.79 and maintained strong macro ROC-AUC.
- Minority classes (scratches, cracks) still benefit from recall-focused techniques.

## Artifacts

- Checkpoint: `models/checkpoints/multimodal_resnet18.pt`
- Metrics JSON: `models/metrics/multimodal_metrics.json`
- Confusion matrix: `reports/figures/multimodal_confusion_matrix.png`
