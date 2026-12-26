"""Modul preprocessing terpadu untuk pelatihan dan inferensi Machine Learning."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

PRODUCTION_NUMERIC_COLS: tuple[str, ...] = (
    "target_tonnage",
    "grade_pct",
    "recovery_pct",
    "year",
    "month",
    "day_of_week",
    "quarter",
    "is_weekend",
)
PRODUCTION_CATEGORICAL_COLS: tuple[str, ...] = (
    "area",
    "shift",
    "commodity",
    "material_type",
)

SAFETY_NUMERIC_COLS: tuple[str, ...] = (
    "year",
    "month",
    "day_of_week",
    "quarter",
    "is_weekend",
)
SAFETY_CATEGORICAL_COLS: tuple[str, ...] = (
    "area",
    "shift",
    "incident_type",
)

HAZARD_NUMERIC_COLS: tuple[str, ...] = (
    "year",
    "month",
    "day_of_week",
    "quarter",
    "is_weekend",
)
HAZARD_CATEGORICAL_COLS: tuple[str, ...] = (
    "area",
    "hazard_category",
    "hazard_description",
    "control_status",
)


def extract_date_features(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Mengekstrak fitur temporal dari kolom tanggal tanpa kebocoran data."""
    out = df.copy()
    if date_col in out.columns:
        dt = pd.to_datetime(out[date_col], errors="coerce")
        dt = dt.fillna(pd.Timestamp("2024-01-01"))
    else:
        dt = pd.Series([pd.Timestamp("2024-01-01")] * len(out), index=out.index)

    out["year"] = dt.dt.year.astype(int)
    out["month"] = dt.dt.month.astype(int)
    out["day_of_week"] = dt.dt.dayofweek.astype(int)
    out["quarter"] = dt.dt.quarter.astype(int)
    out["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    return out


def _fill_categoricals(df: pd.DataFrame, cat_cols: tuple[str, ...]) -> pd.DataFrame:
    """Mengisi nilai kosong pada kolom kategorikal secara aman."""
    out = df.copy()
    for col in cat_cols:
        if col not in out.columns:
            out[col] = "Tidak Diketahui"
        else:
            out[col] = out[col].fillna("Tidak Diketahui").astype(str)
    return out


def _fill_numerics(df: pd.DataFrame, num_cols: tuple[str, ...]) -> pd.DataFrame:
    """Memastikan kolom numerik bertipe float/int tanpa NaN."""
    out = df.copy()
    for col in num_cols:
        if col not in out.columns:
            out[col] = 0.0
        else:
            series = pd.to_numeric(out[col], errors="coerce")
            median_val = series.median()
            out[col] = series.fillna(0.0 if pd.isna(median_val) else median_val)
    return out


def _align_features(X: pd.DataFrame, feature_columns: list[str] | None) -> pd.DataFrame:
    """Menyelaraskan urutan dan kelengkapan kolom fitur terhadap daftar fitur pelatihan."""
    if feature_columns is None:
        return X
    aligned = X.reindex(columns=feature_columns, fill_value=0)
    return aligned


def prepare_production_features(
    df: pd.DataFrame,
    is_training: bool = True,
    scaler: StandardScaler | None = None,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series | None, StandardScaler, list[str]]:
    """Menyiapkan fitur dan target regresi produksi (target: tonnage)."""
    work = df.copy()
    if is_training:
        work = work.drop_duplicates().dropna(subset=["tonnage"]).reset_index(drop=True)

    work = extract_date_features(work, date_col="date")
    work = _fill_categoricals(work, PRODUCTION_CATEGORICAL_COLS)
    work = _fill_numerics(work, PRODUCTION_NUMERIC_COLS)

    y = work["tonnage"].astype(float) if ("tonnage" in work.columns and is_training) else None

    selected_cols = list(PRODUCTION_NUMERIC_COLS) + list(PRODUCTION_CATEGORICAL_COLS)
    X_raw = work[selected_cols]
    X_encoded = pd.get_dummies(X_raw, columns=list(PRODUCTION_CATEGORICAL_COLS), dtype=float)

    if is_training and feature_columns is None:
        feature_columns = list(X_encoded.columns)
    X_aligned = _align_features(X_encoded, feature_columns)

    num_cols = list(PRODUCTION_NUMERIC_COLS)
    if scaler is None:
        scaler = StandardScaler()
        X_aligned[num_cols] = scaler.fit_transform(X_aligned[num_cols])
    else:
        X_aligned[num_cols] = scaler.transform(X_aligned[num_cols])

    return X_aligned, y, scaler, list(X_aligned.columns)


def prepare_safety_features(
    df: pd.DataFrame,
    is_training: bool = True,
    encoder: LabelEncoder | None = None,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray | None, LabelEncoder | None, list[str]]:
    """Menyiapkan fitur klasifikasi tingkat keparahan K3 tanpa kebocoran data.

    Kolom pasca-kejadian seperti `lost_time_days` dan `status` dikecualikan agar
    tidak terjadi kebocoran data terhadap target `severity`.
    """
    work = df.copy()
    if is_training:
        work = work.drop_duplicates().dropna(subset=["severity"]).reset_index(drop=True)

    work = extract_date_features(work, date_col="date")
    work = _fill_categoricals(work, SAFETY_CATEGORICAL_COLS)
    work = _fill_numerics(work, SAFETY_NUMERIC_COLS)

    y_encoded: np.ndarray | None = None
    if is_training and "severity" in work.columns:
        if encoder is None:
            encoder = LabelEncoder()
            y_encoded = encoder.fit_transform(work["severity"].astype(str))
        else:
            y_encoded = encoder.transform(work["severity"].astype(str))

    selected_cols = list(SAFETY_NUMERIC_COLS) + list(SAFETY_CATEGORICAL_COLS)
    X_raw = work[selected_cols]
    X_encoded = pd.get_dummies(X_raw, columns=list(SAFETY_CATEGORICAL_COLS), dtype=float)

    if is_training and feature_columns is None:
        feature_columns = list(X_encoded.columns)
    X_aligned = _align_features(X_encoded, feature_columns)

    return X_aligned, y_encoded, encoder, list(X_aligned.columns)


def prepare_hazard_features(
    df: pd.DataFrame,
    is_training: bool = True,
    encoder: LabelEncoder | None = None,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, np.ndarray | None, LabelEncoder | None, list[str]]:
    """Menyiapkan fitur klasifikasi tingkat risiko bahaya tanpa kebocoran data.

    Kolom `risk_score`, `likelihood`, dan `severity_score` dikecualikan karena
    `risk_level` diturunkan langsung secara deterministik dari `risk_score`.
    """
    work = df.copy()
    if is_training:
        work = work.drop_duplicates().dropna(subset=["risk_level"]).reset_index(drop=True)

    work = extract_date_features(work, date_col="date")
    work = _fill_categoricals(work, HAZARD_CATEGORICAL_COLS)
    work = _fill_numerics(work, HAZARD_NUMERIC_COLS)

    y_encoded: np.ndarray | None = None
    if is_training and "risk_level" in work.columns:
        if encoder is None:
            encoder = LabelEncoder()
            y_encoded = encoder.fit_transform(work["risk_level"].astype(str))
        else:
            y_encoded = encoder.transform(work["risk_level"].astype(str))

    selected_cols = list(HAZARD_NUMERIC_COLS) + list(HAZARD_CATEGORICAL_COLS)
    X_raw = work[selected_cols]
    X_encoded = pd.get_dummies(X_raw, columns=list(HAZARD_CATEGORICAL_COLS), dtype=float)

    if is_training and feature_columns is None:
        feature_columns = list(X_encoded.columns)
    X_aligned = _align_features(X_encoded, feature_columns)

    return X_aligned, y_encoded, encoder, list(X_aligned.columns)


def get_preprocessing_summary(df: pd.DataFrame, name: str) -> dict[str, Any]:
    """Ringkasan kondisi data sebelum dan sesudah pembersihan dasar."""
    cleaned = df.drop_duplicates()
    return {
        "lembar": name,
        "baris_awal": len(df),
        "duplikasi_dihapus": int(len(df) - len(cleaned)),
        "baris_bersih": len(cleaned),
        "nilai_kosong": int(cleaned.isna().sum().sum()),
    }
