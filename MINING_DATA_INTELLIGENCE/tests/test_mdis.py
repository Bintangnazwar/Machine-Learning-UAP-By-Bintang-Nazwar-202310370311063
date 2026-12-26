"""Pengujian integrasi untuk data loader, preprocessing, model ML, dan halaman MDIS."""

from __future__ import annotations

import py_compile
import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import EVALUATION_DIR, SHEET_NAMES, load_evaluation_csv, load_sheet_raw
from utils.prediction import (
    check_models_ready,
    predict_hazard_risk,
    predict_production,
    predict_safety_severity,
)


class TestMDISIntegration(unittest.TestCase):
    """Menguji seluruh alur data, model, evaluasi, dan sintaks halaman."""

    def test_all_excel_sheets_loadable(self) -> None:
        for sheet in SHEET_NAMES:
            df = load_sheet_raw(sheet, clean=True)
            self.assertGreater(len(df), 0, f"Lembar {sheet} kosong")
            self.assertEqual(df.duplicated().sum(), 0, f"Duplikasi tersisa di {sheet}")

    def test_models_and_evaluations_ready(self) -> None:
        status = check_models_ready()
        for key, ready in status.items():
            self.assertTrue(ready, f"Artefak model '{key}' belum siap")

        for csv_name in (
            "production_metrics.csv",
            "safety_metrics.csv",
            "hazard_metrics.csv",
            "model_comparison.csv",
        ):
            df = load_evaluation_csv(csv_name)
            self.assertGreater(len(df), 0, f"CSV evaluasi {csv_name} kosong")
            self.assertTrue((EVALUATION_DIR / csv_name).exists())

    def test_predictions_end_to_end(self) -> None:
        prod_res = predict_production(
            {
                "date": pd.Timestamp("2025-05-15"),
                "area": "Pit Utara",
                "shift": "Pagi",
                "commodity": "Batubara",
                "material_type": "Ore",
                "target_tonnage": 4500.0,
                "grade_pct": 1.25,
                "recovery_pct": 88.0,
            }
        )
        self.assertGreater(prod_res["predicted_tonnage"], 0)

        saf_res = predict_safety_severity(
            {
                "date": pd.Timestamp("2025-05-15"),
                "area": "Workshop",
                "shift": "Malam",
                "incident_type": "Terpeleset",
            }
        )
        self.assertIn(saf_res["predicted_severity"], {"Ringan", "Sedang", "Berat", "Fatal"})

        haz_res = predict_hazard_risk(
            {
                "date": pd.Timestamp("2025-05-15"),
                "area": "Hauling Road",
                "hazard_category": "Mekanis",
                "hazard_description": "Permukaan licin",
                "control_status": "Dalam Pengendalian",
            }
        )
        self.assertIn(haz_res["predicted_risk_level"], {"Rendah", "Sedang", "Tinggi", "Ekstrem"})

    def test_python_syntax_all_files(self) -> None:
        py_files = [PROJECT_ROOT / "app.py"] + sorted((PROJECT_ROOT / "pages").glob("*.py"))
        for f in py_files:
            py_compile.compile(str(f), doraise=True)


if __name__ == "__main__":
    unittest.main()
