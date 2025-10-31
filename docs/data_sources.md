# Dataset Sources and Provenance

This document tracks the raw datasets referenced in **Part 1 — Dataset Acquisition & Curation**.

| Key                          | Modality                  | Source                                                                                                            | Access Method                                               | Notes                                                                                              |
| ---------------------------- | ------------------------- | ----------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------- | -------------------------------------------------------------------------------------------------- |
| `neu_surface_defect`         | Visual (RGB images)       | Kaggle – ["NEU Metal Surface Defects"](https://www.kaggle.com/datasets/nazzang/neu-metal-surface-defects)         | Kaggle API (`nazzang/neu-metal-surface-defects`)            | Requires Kaggle account/API token. Provides six surface defect classes.                            |
| `steel_defect_github_sample` | Visual (backup)           | GitHub mirror – [NEU Surface Defect Database](https://github.com/amanchadha/NEU_Surface_Defect_Database)          | Direct ZIP download                                         | Public mirror used when Kaggle access is not available (credentials missing or rate limited).      |
| `steel_plates_faults_uci`    | Tabular (process metrics) | UCI ML Repository – [Steel Plates Faults](https://archive.ics.uci.edu/dataset/180/steel+plates+faults)            | HTTPS ZIP download                                          | Contains 27 process features plus fault labels; acts as synthetic secondary modality.              |
| `severstal_competition`      | Visual (RGB images)       | Kaggle – [Severstal Steel Defect Detection](https://www.kaggle.com/competitions/severstal-steel-defect-detection) | Kaggle competition API (`severstal-steel-defect-detection`) | Large-scale surface defect dataset with segmentation masks; requires competition rules acceptance. |
| `gc10_det`                   | Visual (RGB images)       | Kaggle – [GC10-DET](https://www.kaggle.com/datasets/alex000kim/gc10det)                                           | Kaggle API (`alex000kim/gc10det`)                           | Preferred source. Script falls back to legacy Git mirrors if Kaggle download fails.                |

## Usage

- Run `python scripts/fetch_datasets.py --all` to populate `data/raw/` with the registered datasets.
- Download events are logged to `data/raw/download_log.jsonl` with timestamps and status fields for auditability.
- Extracted archives preserve original directory structures provided by the source datasets.

Update this table whenever a new dataset source is added to the registry in `scripts/fetch_datasets.py`.
