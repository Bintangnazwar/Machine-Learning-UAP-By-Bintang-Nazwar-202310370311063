"""Skrip orkestrasi pelatihan seluruh model dan kompilasi perbandingan model."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.train_hazard import train_hazard_models
from training.train_production import train_production_models
from training.train_safety import train_safety_models
from utils.data_loader import EVALUATION_DIR


def run_all_training_and_compare() -> pd.DataFrame:
    """Menjalankan pelatihan produksi, keselamatan K3, dan bahaya lalu menggabungkan hasilnya."""
    prod_df = train_production_models()
    saf_df = train_safety_models()
    haz_df = train_hazard_models()

    rows: list[dict[str, object]] = []

    for _, r in prod_df.iterrows():
        rows.append(
            {
                "domain": "Prediksi Produksi",
                "task_type": "Regresi",
                "model_name": r["model_name"],
                "primary_metric_name": "RMSE (Ton)",
                "primary_metric_value": r["rmse"],
                "secondary_metric_name": "R2 Score",
                "secondary_metric_value": r["r2_score"],
                "is_best": bool(r["is_best"]),
                "training_time_sec": r["training_time_sec"],
            }
        )

    for _, r in saf_df.iterrows():
        rows.append(
            {
                "domain": "Klasifikasi Keparahan K3",
                "task_type": "Klasifikasi",
                "model_name": r["model_name"],
                "primary_metric_name": "F1-Score (Weighted)",
                "primary_metric_value": r["f1_score"],
                "secondary_metric_name": "Accuracy",
                "secondary_metric_value": r["accuracy"],
                "is_best": bool(r["is_best"]),
                "training_time_sec": r["training_time_sec"],
            }
        )

    for _, r in haz_df.iterrows():
        rows.append(
            {
                "domain": "Klasifikasi Risiko Bahaya",
                "task_type": "Klasifikasi",
                "model_name": r["model_name"],
                "primary_metric_name": "F1-Score (Weighted)",
                "primary_metric_value": r["f1_score"],
                "secondary_metric_name": "Accuracy",
                "secondary_metric_value": r["accuracy"],
                "is_best": bool(r["is_best"]),
                "training_time_sec": r["training_time_sec"],
            }
        )

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(EVALUATION_DIR / "model_comparison.csv", index=False)
    return comp_df


if __name__ == "__main__":
    comparison = run_all_training_and_compare()
    print("=== Ringkasan Perbandingan Seluruh Model MDIS ===")
    print(comparison.to_string(index=False))
