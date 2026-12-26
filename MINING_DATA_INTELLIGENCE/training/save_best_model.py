"""Utilitas penyimpanan artefak preprocessing dan pemilihan model terbaik."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from utils.data_loader import EVALUATION_DIR, MODELS_DIR


def ensure_model_directories() -> None:
    """Memastikan seluruh direktori models dan evaluation tersedia."""
    for sub in ("production", "safety", "hazard", "preprocessing"):
        (MODELS_DIR / sub).mkdir(parents=True, exist_ok=True)
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)


def update_feature_columns(task: str, columns: list[str]) -> Path:
    """Menyimpan atau memperbarui daftar kolom fitur untuk tugas tertentu."""
    ensure_model_directories()
    path = MODELS_DIR / "preprocessing" / "feature_columns.pkl"
    existing: dict[str, list[str]] = {}
    if path.exists() and path.stat().st_size > 0:
        loaded = joblib.load(path)
        if isinstance(loaded, dict):
            existing = loaded
    existing[task] = list(columns)
    joblib.dump(existing, path)
    return path


def save_best_model_artifact(
    domain: str,
    best_model_filename: str,
    target_best_filename: str,
) -> Path:
    """Menyalin model terbaik ke file best_*_model.pkl pada domain terkait."""
    src = MODELS_DIR / domain / best_model_filename
    dst = MODELS_DIR / domain / target_best_filename
    if not src.exists():
        raise FileNotFoundError(f"Model sumber tidak ditemukan: {src}")
    shutil.copy2(src, dst)
    return dst


def sync_best_models_from_metrics() -> dict[str, str]:
    """Memilih ulang model terbaik berdasarkan file CSV evaluasi masing-masing domain."""
    ensure_model_directories()
    summary: dict[str, str] = {}

    configs: list[tuple[str, str, str, bool, str]] = [
        ("production", "production_metrics.csv", "rmse", True, "best_production_model.pkl"),
        ("safety", "safety_metrics.csv", "f1_score", False, "best_safety_model.pkl"),
        ("hazard", "hazard_metrics.csv", "f1_score", False, "best_hazard_model.pkl"),
    ]

    for domain, csv_name, metric_col, ascending, best_name in configs:
        csv_path = EVALUATION_DIR / csv_name
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        if df.empty or metric_col not in df.columns:
            continue
        best_row = df.sort_values(by=metric_col, ascending=ascending).iloc[0]
        model_file = str(best_row["model_file"])
        save_best_model_artifact(domain, model_file, best_name)
        summary[domain] = f"{best_row['model_name']} ({metric_col}={best_row[metric_col]:.4f})"

    return summary


if __name__ == "__main__":
    result = sync_best_models_from_metrics()
    if not result:
        print("Belum ada file metrik evaluasi. Jalankan skrip training terlebih dahulu.")
    else:
        print("Sinkronisasi model terbaik selesai:")
        for dom, info in result.items():
            print(f"  - {dom}: {info}")
