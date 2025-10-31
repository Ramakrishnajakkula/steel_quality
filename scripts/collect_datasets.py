"""Dataset collection pipeline using Severstal Kaggle competition and GC10 repository.

This script orchestrates the visual and synthetic modalities required for the
software-only prototype. It downloads and organises the Severstal Steel Defect
Detection competition data (requires Kaggle credentials) and clones the GC10-DET
benchmark repository. It also builds placeholder structures for additional
modalities when raw sensor data is unavailable.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

kaggle = None  # populated lazily to avoid auth prompts on import
try:
    import git
except Exception:  # pragma: no cover - allow import failure for environments without gitpython
    git = None


@dataclass
class SteelDatasetCollector:
    """Collect and organise datasets for the steel defect ML workflow."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.base_path = self.root_dir / "data" / "raw"
        self.download_dir = self.base_path / "raw_downloads"
        self.surface_dir = self.base_path / "1_surface_defects"
        self.thermal_dir = self.base_path / "2_thermal_data"
        self.ultrasonic_dir = self.base_path / "3_ultrasonic_signals"
        self.eddy_dir = self.base_path / "4_eddy_current_data"
        self.metadata_dir = self.base_path / "metadata"

        for directory in [
            self.download_dir,
            self.surface_dir / "cracks",
            self.surface_dir / "scratches",
            self.surface_dir / "pitting",
            self.surface_dir / "corrosion",
            self.surface_dir / "normal",
            self.ultrasonic_dir / "internal_cracks",
            self.ultrasonic_dir / "inclusions",
            self.ultrasonic_dir / "voids",
            self.ultrasonic_dir / "normal",
            self.eddy_dir / "surface_cracks",
            self.eddy_dir / "near_surface_defects",
            self.eddy_dir / "normal",
            self.metadata_dir,
        ]:
            directory.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def download_kaggle_dataset(self) -> bool:
        """Download Severstal Steel Defect Detection dataset from Kaggle."""
        print("📥 Downloading Severstal dataset from Kaggle...")

        global kaggle  # reuse cached module if import succeeds
        if kaggle is None:
            try:
                import importlib

                kaggle = importlib.import_module("kaggle")
            except OSError as exc:
                print(f"❌ Kaggle API refused to initialise: {exc}")
                print("   Configure ~/.kaggle/kaggle.json or set KAGGLE_USERNAME/KAGGLE_KEY.")
                return False
            except Exception as exc:  # pragma: no cover - installation issues
                print(f"❌ Kaggle package import failed: {exc}")
                return False

        try:
            kaggle.api.authenticate()
        except Exception as exc:  # pragma: no cover - runtime validation
            print(f"❌ Error authenticating with Kaggle API: {exc}")
            print("   Ensure ~/.kaggle/kaggle.json or env vars KAGGLE_USERNAME/KAGGLE_KEY are configured.")
            return False

        try:
            competition = "severstal-steel-defect-detection"
            target_zip_path = self.download_dir / f"{competition}.zip"
            kaggle.api.competition_download_files(
                competition,
                path=str(self.download_dir),
                quiet=False,
            )
            with zipfile.ZipFile(target_zip_path, "r") as archive:
                archive.extractall(self.download_dir / "severstal")
            print("✅ Severstal dataset downloaded and extracted")
            return True
        except Exception as exc:  # pragma: no cover - API download failures
            print(f"❌ Error downloading Kaggle dataset: {exc}")
            print("   Please verify Kaggle API access: https://www.kaggle.com/docs/api")
            return False

    # ------------------------------------------------------------------
    def download_gc10_dataset(self) -> bool:
        """Retrieve the GC10-DET benchmark (prefers Kaggle dataset)."""
        print("📥 Downloading GC10-DET dataset...")

        # First try Kaggle dataset mirror
        global kaggle
        if kaggle is None:
            try:
                import importlib

                kaggle = importlib.import_module("kaggle")
            except Exception:
                kaggle = None

        if kaggle is not None:
            try:
                kaggle.api.authenticate()
                slug = "alex000kim/gc10det"
                target_zip = self.download_dir / "gc10det.zip"
                kaggle.api.dataset_download_files(
                    slug,
                    path=str(self.download_dir),
                    force=False,
                    quiet=False,
                )
                extract_dir = self.download_dir / "GC10-DET"
                extract_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(target_zip, "r") as archive:
                    archive.extractall(extract_dir)
                print("✅ GC10-DET dataset downloaded from Kaggle")
                return True
            except Exception as exc:  # pragma: no cover - dataset unavailable / auth issues
                print(f"⚠️  Kaggle GC10-DET download failed: {exc}")

        # Fallback to historical git mirrors if Kaggle route fails
        if git is None:
            print("❌ GitPython is not installed; unable to clone GC10 mirrors.")
            return False

        repo_candidates = [
            "https://github.com/lvxinyang/GC10-DET-Benchmark.git",
            "https://github.com/jianzhangcs/GC10-DET.git",
            "https://github.com/tonghe90/GC10.git",
        ]
        clone_path = self.download_dir / "GC10-DET"

        if clone_path.exists():
            print("ℹ️  GC10-DET already exists. Pulling latest updates...")
            try:
                repo = git.Repo(clone_path)
                repo.remote().pull()
                print("✅ GC10-DET repository updated")
                return True
            except Exception as exc:  # pragma: no cover - git runtime issues
                print(f"⚠️  Failed to update existing GC10 clone: {exc}")
                return False

        for repo_url in repo_candidates:
            try:
                print(f"   ➜ Attempting clone from {repo_url}")
                git.Repo.clone_from(repo_url, clone_path)
                print("✅ GC10-DET dataset downloaded")
                return True
            except Exception as exc:
                print(f"   ✖ Clone failed for {repo_url}: {exc}")
        print("❌ Unable to retrieve GC10-DET from known mirrors.")
        return False

    # ------------------------------------------------------------------
    def organize_severstal_data(self) -> None:
        """Organise Severstal competition data into project structure."""
        print("🗂️  Organising Severstal data...")

        train_csv = self.download_dir / "severstal" / "train.csv"
        if not train_csv.exists():
            print("❌ Severstal train.csv not found; skip organisation.")
            return

        df = pd.read_csv(train_csv)
        defect_mapping: Dict[str, str] = {
            "1": "cracks",
            "2": "scratches",
            "3": "pitting",
            "4": "corrosion",
        }
        source_dir = self.download_dir / "severstal" / "train_images"
        if not source_dir.exists():
            print("❌ Severstal train_images directory missing.")
            return

        processed = 0
        for _, row in df.iterrows():
            image_id = row.get("ImageId")
            class_id = row.get("ClassId")
            if not isinstance(image_id, str):
                continue

            source_path = source_dir / image_id
            if not source_path.exists():
                continue

            target_subdir = self.surface_dir / "normal"
            if pd.notna(class_id):
                class_key = str(int(class_id))
                target_subdir = self.surface_dir / defect_mapping.get(class_key, "normal")

            target_subdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_path, target_subdir / image_id)
            processed += 1
            if processed % 250 == 0:
                print(f"   Processed {processed} images...")

        print(f"✅ Severstal data organised ({processed} images copied)")

    # ------------------------------------------------------------------
    def generate_synthetic_signals(self) -> None:
        """Generate synthetic ultrasonic and eddy current signals."""
        print("🔊 Generating synthetic sensor signals...")

        ultrasonic_configs = {
            "internal_cracks": 600,
            "inclusions": 400,
            "voids": 300,
            "normal": 2500,
        }
        for defect_type, count in ultrasonic_configs.items():
            target_dir = self.ultrasonic_dir / defect_type
            target_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                signal = self._generate_ultrasonic_signal(defect_type)
                np.save(target_dir / f"{defect_type}_{idx:04d}.npy", signal)
            print(f"   Generated {count} ultrasonic samples for {defect_type}")

        eddy_configs = {
            "surface_cracks": 700,
            "near_surface_defects": 400,
            "normal": 2000,
        }
        for defect_type, count in eddy_configs.items():
            target_dir = self.eddy_dir / defect_type
            target_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                signal = self._generate_eddy_current_signal(defect_type)
                np.save(target_dir / f"{defect_type}_{idx:04d}.npy", signal)
            print(f"   Generated {count} eddy-current samples for {defect_type}")

        print("✅ Synthetic signals generated")

    def _generate_ultrasonic_signal(self, defect_type: str, length: int = 1000, sampling_rate: float = 10e6) -> np.ndarray:
        """Generate a synthetic ultrasonic signal pattern."""
        from scipy import signal as scipy_signal

        t = np.linspace(0, length / sampling_rate, length)
        noise = 0.05 * np.random.randn(length)

        if defect_type == "normal":
            sig = 0.8 * np.exp(-t * 1e5) * np.sin(2 * np.pi * 5e6 * t) + noise
        elif defect_type == "internal_cracks":
            sig = 0.8 * np.exp(-t * 1e5) * np.sin(2 * np.pi * 5e6 * t)
            echo = 0.4 * np.exp(-(t - 200e-6) * 1e5) * np.sin(2 * np.pi * 5e6 * (t - 200e-6))
            echo[t < 200e-6] = 0
            sig += echo + 0.08 * np.random.randn(length)
        elif defect_type == "inclusions":
            sig = 0.4 * np.exp(-t * 2e5) * np.sin(2 * np.pi * 5e6 * t + np.pi / 4) + 0.1 * np.random.randn(length)
        elif defect_type == "voids":
            sig = 0.9 * np.exp(-t * 0.8e5) * np.sin(2 * np.pi * 5e6 * t) + 0.06 * np.random.randn(length)
        else:
            sig = scipy_signal.sawtooth(2 * np.pi * 1e6 * t)
        return sig.astype(np.float32)

    def _generate_eddy_current_signal(self, defect_type: str, length: int = 500) -> np.ndarray:
        """Generate a synthetic eddy current signal pattern."""
        t = np.linspace(0, 1, length)
        base_noise = 0.02 * np.random.randn(length)

        if defect_type == "normal":
            sig = 1.0 + 0.02 * np.sin(2 * np.pi * 2 * t) + base_noise
        elif defect_type == "surface_cracks":
            sig = np.ones(length)
            crack_pos = length // 2
            sig[crack_pos:crack_pos + 20] += 0.5 * np.exp(-np.linspace(0, 3, 20))
            sig += 0.03 * np.random.randn(length)
        elif defect_type == "near_surface_defects":
            sig = np.ones(length)
            defect_pos = length // 2
            sig[defect_pos - 30:defect_pos + 30] += 0.2 * np.sin(np.linspace(0, np.pi, 60))
            sig += base_noise
        else:
            sig = base_noise
        return sig.astype(np.float32)

    # ------------------------------------------------------------------
    def generate_metadata(self) -> Dict[str, Dict[str, int]]:
        """Persist dataset statistics for auditability."""
        print("📊 Generating metadata...")

        stats = {
            "dataset_name": "Steel Defect Multi-Modal Dataset",
            "creation_date": datetime.utcnow().strftime("%Y-%m-%d"),
            "total_samples": 0,
            "categories": {},
        }

        for category in [self.surface_dir, self.thermal_dir, self.ultrasonic_dir, self.eddy_dir]:
            category_stats: Dict[str, int] = {}
            if not category.exists():
                continue
            for subdir in category.iterdir():
                if subdir.is_dir():
                    file_count = len(list(subdir.glob("*")))
                    category_stats[subdir.name] = file_count
                    stats["total_samples"] += file_count
            stats["categories"][category.name] = category_stats

        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        with (self.metadata_dir / "dataset_statistics.json").open("w", encoding="utf-8") as fp:
            json.dump(stats, fp, indent=2)

        print("✅ Dataset statistics saved")
        print(f"   Total samples: {stats['total_samples']}")
        return stats

    # ------------------------------------------------------------------
    def run_full_collection(self) -> Dict[str, Dict[str, int]]:
        """Execute the complete data collection pipeline."""
        print("🚀 Starting Steel Defect Dataset Collection...\n")

        kaggle_ok = self.download_kaggle_dataset()
        gc10_ok = self.download_gc10_dataset()
        if kaggle_ok:
            self.organize_severstal_data()
        else:
            print("⚠️  Skipping Severstal organisation due to download/auth failure.")

        self.generate_synthetic_signals()
        stats = self.generate_metadata()

        print("\n✅ Dataset collection complete!")
        print(f"📁 Dataset location: {self.base_path.absolute()}")
        print("\n📊 Summary:")
        for category, subcats in stats["categories"].items():
            print(f"\n{category}:")
            for subcat, count in subcats.items():
                print(f"  - {subcat}: {count} samples")

        if not kaggle_ok:
            print("\nReminder: Configure Kaggle credentials to obtain real images.")
        if not gc10_ok:
            print("Reminder: GC10-DET repository mirrors were inaccessible. Update the repo list if you have a working URL.")
        return stats


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    collector = SteelDatasetCollector(project_root)
    collector.run_full_collection()
