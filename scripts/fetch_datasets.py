"""Utility script to download and stage raw datasets for the
Steel/Metal Quality Control project.

This script currently supports:
- Kaggle datasets (requires local Kaggle credentials).
- Public HTTP endpoints that expose ZIP archives.

Usage examples:
    python scripts/fetch_datasets.py --all
    python scripts/fetch_datasets.py --datasets neu_surface_defect

Environment requirements:
- `kaggle` package installed (already listed in requirements.txt).
- Kaggle credentials configured via ~/.kaggle/kaggle.json or
  KAGGLE_USERNAME / KAGGLE_KEY env vars.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterable, Optional

import requests

try:
    from kaggle import api as kaggle_api
except Exception:  # pragma: no cover - kaggle optional at runtime
    kaggle_api = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "raw"
LOG_PATH = DATA_DIR / "download_log.jsonl"

# Dataset registry -----------------------------------------------------------------
DATASETS: Dict[str, Dict[str, str]] = {
    "neu_surface_defect": {
        "type": "kaggle_dataset",
        "slug": "nazzang/neu-metal-surface-defects",
        "description": "NEU surface defect dataset (visual modality).",
    },
    "steel_defect_github_sample": {
        "type": "http_zip",
        "url": "https://github.com/amanchadha/NEU_Surface_Defect_Database/archive/refs/heads/master.zip",
        "description": "GitHub mirror of NEU dataset used as fallback/sample.",
        "archive_name": "NEU_Surface_Defect_Database-master.zip",
    },
    "steel_plates_faults_uci": {
        "type": "http_zip",
        "url": "https://archive.ics.uci.edu/static/public/180/steel+plates+faults.zip",
        "description": "UCI Steel Plates Faults dataset (tabular modality).",
        "archive_name": "steel+plates+faults.zip",
    },
}


# Helpers -------------------------------------------------------------------------

def _ensure_data_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _log_download(dataset_key: str, status: str, details: Optional[Dict[str, str]] = None) -> None:
    record = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "dataset": dataset_key,
        "status": status,
        "details": details or {},
    }
    with LOG_PATH.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(record) + "\n")


def _kaggle_available() -> bool:
    if kaggle_api is None:
        return False
    kaggle_config_present = (
        Path.home() / ".kaggle" / "kaggle.json"
    ).exists() or (
        os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY")
    )
    return kaggle_config_present


def download_kaggle_dataset(dataset_key: str, dataset_meta: Dict[str, str]) -> Path:
    if not _kaggle_available():
        raise RuntimeError(
            "Kaggle credentials not found. Configure ~/.kaggle/kaggle.json or set "
            "KAGGLE_USERNAME/KAGGLE_KEY environment variables."
        )

    assert kaggle_api is not None  # satisfy mypy/static check
    target_dir = DATA_DIR / dataset_key
    _ensure_data_dir(target_dir)

    slug = dataset_meta["slug"]
    logging.info("Downloading Kaggle dataset '%s' into %s", slug, target_dir)

    # Kaggle API handles caching; download as zip to avoid missing nested folders.
    kaggle_api.dataset_download_files(
        slug,
        path=target_dir,
        force=False,
        unzip=True,
    )
    return target_dir


def download_http_zip(dataset_key: str, dataset_meta: Dict[str, str]) -> Path:
    url = dataset_meta["url"]
    target_dir = DATA_DIR / dataset_key
    _ensure_data_dir(target_dir)

    logging.info("Fetching HTTP ZIP from %s", url)
    response = requests.get(url, timeout=60)
    response.raise_for_status()

    with BytesIO(response.content) as buffer:
        import zipfile

        with zipfile.ZipFile(buffer) as archive:
            archive.extractall(target_dir)
    return target_dir


TYPE_TO_HANDLER = {
    "kaggle_dataset": download_kaggle_dataset,
    "http_zip": download_http_zip,
}


def fetch_selected_datasets(dataset_keys: Iterable[str]) -> None:
    for key in dataset_keys:
        if key not in DATASETS:
            logging.error("Dataset key '%s' is not registered. Skipping.", key)
            _log_download(key, "skipped", {"reason": "unknown_dataset"})
            continue
        meta = DATASETS[key]
        handler = TYPE_TO_HANDLER.get(meta["type"])
        if handler is None:
            logging.error("Dataset type '%s' for key '%s' is not supported.", meta["type"], key)
            _log_download(key, "skipped", {"reason": "unsupported_type"})
            continue

        try:
            target = handler(key, meta)
            logging.info("✔ Downloaded '%s' to %s", key, target)
            _log_download(key, "success", {"path": str(target)})
        except Exception as exc:  # pragma: no cover - runtime issue surfaced to user
            logging.exception("Failed to download dataset '%s'", key)
            _log_download(key, "failed", {"error": str(exc)})


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download datasets for the project.")
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=[],
        help="Specific dataset keys to download (defaults to registry if --all).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download every dataset registered in the script.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging output.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Iterable[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s | %(levelname)5s | %(message)s",
    )

    if not args.datasets and not args.all:
        logging.error("No datasets specified. Use --all or supply keys via --datasets.")
        return 1

    datasets_to_fetch = list(DATASETS.keys()) if args.all else args.datasets
    logging.info("Datasets to fetch: %s", ", ".join(datasets_to_fetch))

    _ensure_data_dir(DATA_DIR)
    fetch_selected_datasets(datasets_to_fetch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
