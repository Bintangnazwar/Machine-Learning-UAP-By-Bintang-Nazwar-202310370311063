"""Modul inferensi dan pemuatan model Machine Learning MDIS."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from utils.data_loader import MODELS_DIR
from utils.preprocessing import (
    prepare_hazard_features,
    prepare_production_features,
    prepare_safety_features,
)

PRODUCTION_MODEL_FILES: dict[str, str] = {
    "Model Terbaik (Otomatis)": "best_production_model.pkl",
    "Linear Regression": "best_production_model.pkl",
    "Decision Tree Regressor": "decision_tree_regressor.pkl",
    "Random Forest Regressor": "random_forest_regressor.pkl",
    "Gradient Boosting Regressor": "gradient_boosting_regressor.pkl",
    "XGBoost Regressor": "xgboost_regressor.pkl",
}

SAFETY_MODEL_FILES: dict[str, str] = {
    "Model Terbaik (Otomatis)": "best_safety_model.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree Classifier": "decision_tree_classifier.pkl",
    "Random Forest Classifier": "random_forest_classifier.pkl",
    "Gradient Boosting Classifier": "gradient_boosting_classifier.pkl",
    "XGBoost Classifier": "best_safety_model.pkl",
}

HAZARD_MODEL_FILES: dict[str, str] = {
    "Model Terbaik (Otomatis)": "best_hazard_model.pkl",
    "Decision Tree Hazard": "decision_tree_hazard.pkl",
    "Random Forest Hazard": "best_hazard_model.pkl",
    "Gradient Boosting Hazard": "gradient_boosting_hazard.pkl",
    "XGBoost Hazard": "xgboost_hazard.pkl",
}


def _safe_joblib_load(path: Path) -> Any:
    """Memuat file .pkl dengan validasi keberadaan dan ukuran file."""
    if not path.exists():
        raise FileNotFoundError(
            f"File model tidak ditemukan: '{path}'. Jalankan skrip pelatihan di folder training/."
        )
    if path.stat().st_size == 0:
        raise ValueError(
            f"File model '{path.name}' masih kosong (0 byte). Jalankan skrip pelatihan terlebih dahulu."
        )
    return joblib.load(path)


def check_models_ready() -> dict[str, bool]:
    """Memeriksa ketersediaan artefak utama model dan preprocessing."""
    required = {
        "feature_columns": MODELS_DIR / "preprocessing" / "feature_columns.pkl",
        "production_scaler": MODELS_DIR / "preprocessing" / "production_scaler.pkl",
        "safety_encoder": MODELS_DIR / "preprocessing" / "safety_encoder.pkl",
        "hazard_encoder": MODELS_DIR / "preprocessing" / "hazard_encoder.pkl",
        "best_production": MODELS_DIR / "production" / "best_production_model.pkl",
        "best_safety": MODELS_DIR / "safety" / "best_safety_model.pkl",
        "best_hazard": MODELS_DIR / "hazard" / "best_hazard_model.pkl",
    }
    return {k: (p.exists() and p.stat().st_size > 0) for k, p in required.items()}


def _load_feature_columns(task: str) -> list[str]:
    """Memuat daftar kolom fitur untuk tugas tertentu ('production', 'safety', 'hazard')."""
    cols_map = _safe_joblib_load(MODELS_DIR / "preprocessing" / "feature_columns.pkl")
    if not isinstance(cols_map, dict) or task not in cols_map:
        raise KeyError(
            f"Daftar fitur untuk '{task}' tidak ditemukan pada feature_columns.pkl."
        )
    return list(cols_map[task])


def predict_production(
    input_data: dict[str, Any] | pd.DataFrame,
    model_filename: str = "best_production_model.pkl",
) -> dict[str, Any]:
    """Melakukan prediksi tonase produksi dan membandingkannya dengan target."""
    df_in = pd.DataFrame([input_data]) if isinstance(input_data, dict) else input_data.copy()
    scaler = _safe_joblib_load(MODELS_DIR / "preprocessing" / "production_scaler.pkl")
    feat_cols = _load_feature_columns("production")
    model = _safe_joblib_load(MODELS_DIR / "production" / model_filename)

    X, _, _, _ = prepare_production_features(
        df_in, is_training=False, scaler=scaler, feature_columns=feat_cols
    )
    preds = model.predict(X)
    predicted_tonnage = float(preds[0])
    target_tonnage = float(df_in["target_tonnage"].iloc[0]) if "target_tonnage" in df_in.columns else 0.0
    gap = predicted_tonnage - target_tonnage
    achievement_pct = (predicted_tonnage / target_tonnage * 100.0) if target_tonnage > 0 else 0.0

    if achievement_pct >= 100.0:
        status = "Target Tercapai"
        status_level = "good"
    elif achievement_pct >= 85.0:
        status = "Mendekati Target"
        status_level = "warn"
    else:
        status = "Di Bawah Target"
        status_level = "crit"

    return {
        "predicted_tonnage": predicted_tonnage,
        "target_tonnage": target_tonnage,
        "gap_tonnage": gap,
        "achievement_pct": achievement_pct,
        "status": status,
        "status_level": status_level,
        "all_predictions": preds,
    }


def predict_safety_severity(
    input_data: dict[str, Any] | pd.DataFrame,
    model_filename: str = "best_safety_model.pkl",
) -> dict[str, Any]:
    """Memprediksi tingkat keparahan insiden K3 (Ringan, Sedang, Berat, Fatal)."""
    df_in = pd.DataFrame([input_data]) if isinstance(input_data, dict) else input_data.copy()
    encoder = _safe_joblib_load(MODELS_DIR / "preprocessing" / "safety_encoder.pkl")
    feat_cols = _load_feature_columns("safety")
    model = _safe_joblib_load(MODELS_DIR / "safety" / model_filename)

    X, _, _, _ = prepare_safety_features(
        df_in, is_training=False, encoder=encoder, feature_columns=feat_cols
    )
    pred_idx = int(model.predict(X)[0])
    predicted_label = str(encoder.inverse_transform([pred_idx])[0])

    probabilities: dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        for idx, cls_name in enumerate(encoder.classes_):
            probabilities[str(cls_name)] = float(probs[idx])

    return {
        "predicted_severity": predicted_label,
        "probabilities": probabilities,
    }


def predict_hazard_risk(
    input_data: dict[str, Any] | pd.DataFrame,
    model_filename: str = "best_hazard_model.pkl",
) -> dict[str, Any]:
    """Memprediksi tingkat risiko potensi bahaya (Rendah, Sedang, Tinggi, Ekstrem)."""
    df_in = pd.DataFrame([input_data]) if isinstance(input_data, dict) else input_data.copy()
    encoder = _safe_joblib_load(MODELS_DIR / "preprocessing" / "hazard_encoder.pkl")
    feat_cols = _load_feature_columns("hazard")
    model = _safe_joblib_load(MODELS_DIR / "hazard" / model_filename)

    X, _, _, _ = prepare_hazard_features(
        df_in, is_training=False, encoder=encoder, feature_columns=feat_cols
    )
    pred_idx = int(model.predict(X)[0])
    predicted_label = str(encoder.inverse_transform([pred_idx])[0])

    probabilities: dict[str, float] = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        for idx, cls_name in enumerate(encoder.classes_):
            probabilities[str(cls_name)] = float(probs[idx])

    recommendations = {
        "Rendah": "Lanjutkan pemantauan rutin dan inspeksi berkala sesuai SOP.",
        "Sedang": "Jadwalkan pengendalian administratif dan briefing keselamatan sebelum shift.",
        "Tinggi": "Terapkan pengendalian teknis segera, batasi akses area, dan lakukan inspeksi pengawas.",
        "Ekstrem": "Hentikan aktivitas berisiko di area terkait hingga pengendalian kritis terverifikasi (ISO 45001).",
    }

    return {
        "predicted_risk_level": predicted_label,
        "probabilities": probabilities,
        "recommendation": recommendations.get(predicted_label, "Lakukan verifikasi lapangan."),
    }
