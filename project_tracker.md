# Steel/Metal Quality Control – Software-Only Build Log

> Tracking progress for the simplified multi-modal ML prototype described in `project_plan.txt`.

## Part 1 · Dataset Acquisition & Curation

- **Goal**: Assemble open datasets for surface-level steel defects and auxiliary metadata to emulate multi-modal input.
- **Tasks**:
  1. ✅ Configure Kaggle CLI (`kaggle.json`, environment variables) and script automated downloads.
  2. ✅ Download primary visual dataset (e.g., NEU Surface Defect, Severstal Steel Defect).
  3. ✅ Source complementary tabular/synthetic modality (e.g., process parameters, derived texture metrics) to build multi-modal samples.
  4. ✅ Standardise folder structure under `data/raw/` and log dataset provenance/permissions.
- **Deliverables**: Download scripts/notebook, checksum log, dataset README.
- **Risks & Mitigation**: Kaggle rate limits → enable local caching; dataset imbalance → plan augmentation in Part 2.

**Status Update (2025-10-13):** Implemented `scripts/collect_datasets.py` to orchestrate Kaggle Severstal downloads, GC10-DET acquisition, and synthetic signal generation. Severstal ingestion now succeeds (7,095 images); GC10 pulls from Kaggle dataset `alex000kim/gc10det` with Git mirrors as fallback.

## Part 2 · Data Preparation & Feature Engineering

- **Goal**: Clean, label, and transform raw assets into training-ready tensors and structured features.
- **Tasks**:
  1. ✅ Implement image preprocessing pipeline (resize/normalise placeholders, stratified train/val/test splits via `scripts/prepare_datasets.py`).
  2. ✅ Generate complementary modality features (texture descriptors, statistical summaries, synthetic sensor surrogates).
  3. ✅ Persist prepared datasets to `data/processed/` with manifests (`images_manifest.csv`, `signals_manifest.csv`).
  4. ✅ Document data schema and preprocessing decisions in `docs/data_prep.md`.
- **Deliverables**: Reproducible preprocessing scripts, processed datasets, documentation.
- **Risks & Mitigation**: Feature drift → store preprocessing parameters; class imbalance → compute weights/oversampling strategy.

## Part 3 · Model Development & Evaluation

- **Goal**: Train a lightweight multi-modal classifier combining image embeddings with engineered features.
- **Tasks**:
  1. ✅ Prototype baseline (image-only CNN) to establish reference metrics (`scripts/train_baseline.py`).
  2. ✅ Extend to multi-modal architecture (e.g., CNN + MLP fusion) with early-stopping and checkpointing.
  3. ✅ Evaluate with precision/recall, ROC-AUC, confusion matrix; log experiments (TensorBoard or MLflow).
  4. Package final model artefacts under `models/` with inference pipeline (`predict.py`).
- **Deliverables**: Training scripts, saved model (`.pt` or `.pkl`), evaluation report in `reports/model_metrics.md`. Baseline checkpoint/metrics location documented in `docs/modeling.md`.
- **Risks & Mitigation**: Overfitting → use augmentation/dropout; limited multi-modal signal → iterate on engineered features.

## Part 4 · Flask Integration & Deployment Prep

- **Goal**: Expose trained model via REST API for inference and validation.
- **Tasks**:
  1. Create Flask app with endpoints for health check and prediction (uploads image + optional metadata JSON).
  2. Implement preprocessing hooks inside API to mirror training pipeline.
  3. Add simple HTML/JSON client or CLI demo; include Swagger/OpenAPI stub if time permits.
  4. Containerise or create run instructions (`docker/` or `scripts/run_app.ps1`) and document in `README.md`.
- **Deliverables**: Flask service (`app.py`), configuration (`config.py`), deployment instructions, sample requests.
- **Risks & Mitigation**: Model size/performance → consider TorchScript/ONNX export; dependency conflicts → lock versions in `requirements.txt`.

## Next Actions

- [ ] Initialise git repository, capture baseline commit.
- [x] Implement Part 1 scripts (`scripts/fetch_datasets.py`, `scripts/collect_datasets.py`) and verify execution flow (Kaggle+GC10 ingestion).
- [x] Build Part 2 preprocessing pipeline (`scripts/prepare_datasets.py`) and documentation (`docs/data_prep.md`).
- [x] Document baseline training setup (`docs/modeling.md`).
- [x] Run baseline training to convergence and record metrics in `reports/model_metrics.md`.
- [x] Prototype multimodal training run (`scripts/train_multimodal.py`) and capture debug metrics.
- [x] Integrate aggregated signal features into the multimodal pipeline and refresh documentation/metrics.
- [x] Draft inference entry point (`scripts/predict.py`) that loads the multimodal checkpoint.
- [x] Stand up Flask UI + JSON endpoint for browsing manifest samples (`app/app.py`).
- [x] Support device uploads in Flask UI with preview and fusion fallback.
- [ ] Investigate per-sample signal/image alignment to move beyond split-level aggregates.
- [ ] Add metadata/aux-signal inputs to the Flask UI once per-sample fusion is available.
