"""Modul pemuatan dan validasi dataset MDIS_DATA.zip / MDIS_DATA.xlsx serta file evaluasi."""

from __future__ import annotations

import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ZIP_PATH = PROJECT_ROOT / "data" / "MDIS_DATA.zip"
DATA_XLSX_PATH = PROJECT_ROOT / "data" / "MDIS_DATA.xlsx"
DATA_PATH = DATA_ZIP_PATH if DATA_ZIP_PATH.exists() else DATA_XLSX_PATH
MODELS_DIR = PROJECT_ROOT / "models"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
ASSETS_DIR = PROJECT_ROOT / "assets"

SHEET_NAMES: tuple[str, ...] = (
    "production",
    "equipment",
    "fuel_energy",
    "safety_k3",
    "hazard",
    "near_miss",
    "inspection",
    "environmental",
    "geological",
    "human_resources",
    "financial",
)

SHEET_DESCRIPTIONS: dict[str, str] = {
    "production": "Catatan produksi harian (tonase, target, kadar mineral, recovery, komoditas, area, shift)",
    "equipment": "Operasional armada alat berat (jam operasi, downtime, availability, kondisi, biaya maintenance)",
    "fuel_energy": "Konsumsi bahan bakar (liter), energi listrik (kWh), dan biaya energi per unit/area",
    "safety_k3": "Riwayat insiden keselamatan & kesehatan kerja (jenis insiden, tingkat keparahan, hari hilang)",
    "hazard": "Identifikasi potensi bahaya (kategori, likelihood, severity, skor risiko, status pengendalian)",
    "near_miss": "Laporan kejadian nyaris celaka (kategori kejadian, potensi dampak, tindakan korektif)",
    "inspection": "Hasil inspeksi keselamatan berkala (jumlah temuan, persentase kepatuhan, prioritas)",
    "environmental": "Pemantauan parameter lingkungan (kebisingan, TSS, pH, debu, status ambang batas)",
    "geological": "Data sampel pengeboran geologi (kedalaman, litologi, mineral, kadar, densitas)",
    "human_resources": "Data tenaga kerja (departemen, posisi, status kehadiran, jam pelatihan, lembur, kinerja)",
    "financial": "Transaksi biaya operasional per pusat biaya, area, dan status kesesuaian anggaran",
}


def _clean_loaded_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Membersihkan spasi berlebih, duplikasi persis, dan format tanggal."""
    cleaned = df.copy()
    obj_cols = cleaned.select_dtypes(include=["object"]).columns
    for col in obj_cols:
        cleaned[col] = cleaned[col].apply(lambda v: v.strip() if isinstance(v, str) else v)

    if "date" in cleaned.columns:
        cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce")

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def load_sheet_raw(sheet_name: str, clean: bool = True) -> pd.DataFrame:
    """Memuat satu lembar dari MDIS_DATA.zip (atau MDIS_DATA.xlsx) tanpa ketergantungan cache Streamlit."""
    if sheet_name not in SHEET_NAMES:
        raise ValueError(
            f"Nama lembar '{sheet_name}' tidak dikenal. Pilihan valid: {', '.join(SHEET_NAMES)}."
        )
    if DATA_ZIP_PATH.exists():
        with zipfile.ZipFile(DATA_ZIP_PATH, "r") as zf:
            with zf.open(f"{sheet_name}.csv") as f:
                df = pd.read_csv(f)
    elif DATA_XLSX_PATH.exists():
        df = pd.read_excel(DATA_XLSX_PATH, sheet_name=sheet_name, engine="openpyxl")
    else:
        raise FileNotFoundError(
            f"File dataset tidak ditemukan di '{DATA_ZIP_PATH}' maupun '{DATA_XLSX_PATH}'."
        )

    return _clean_loaded_dataframe(df) if clean else df


def load_sheet(sheet_name: str, clean: bool = True) -> pd.DataFrame:
    """Memuat satu lembar dataset dengan cache Streamlit jika dijalankan di dalam aplikasi."""
    try:
        import streamlit as st

        @st.cache_data(ttl=3600, show_spinner=False)
        def _cached_load(name: str, do_clean: bool) -> pd.DataFrame:
            return load_sheet_raw(name, clean=do_clean)

        return _cached_load(sheet_name, clean)
    except Exception:
        return load_sheet_raw(sheet_name, clean=clean)


def load_all_sheets(clean: bool = True) -> dict[str, pd.DataFrame]:
    """Memuat seluruh 11 lembar dataset MDIS_DATA.xlsx."""
    return {name: load_sheet(name, clean=clean) for name in SHEET_NAMES}


def load_evaluation_csv(filename: str) -> pd.DataFrame:
    """Memuat file CSV hasil evaluasi dari folder evaluation/."""
    path = EVALUATION_DIR / filename
    if not path.exists():
        raise FileNotFoundError(
            f"File evaluasi '{filename}' belum tersedia di '{EVALUATION_DIR}'. "
            "Jalankan skrip pelatihan model terlebih dahulu."
        )
    return pd.read_csv(path)


def get_data_quality_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Menghasilkan ringkasan kualitas data (baris, kolom, nilai kosong, duplikasi)."""
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def get_dataset_inventory(clean: bool = True) -> pd.DataFrame:
    """Mengembalikan tabel inventaris seluruh 11 sheet dataset MDIS_DATA.xlsx."""
    rows: list[dict[str, Any]] = []
    for name in SHEET_NAMES:
        try:
            df = load_sheet(name, clean=clean)
            q = get_data_quality_summary(df)
            rows.append(
                {
                    "Sheet": name,
                    "Jumlah Baris": q["rows"],
                    "Jumlah Kolom": q["columns"],
                    "Sel Kosong": q["missing_cells"],
                    "Status": "Terbaca",
                    "Keterangan": SHEET_DESCRIPTIONS.get(name, "-"),
                }
            )
        except Exception as exc:
            rows.append(
                {
                    "Sheet": name,
                    "Jumlah Baris": 0,
                    "Jumlah Kolom": 0,
                    "Sel Kosong": 0,
                    "Status": f"Gagal: {exc}",
                    "Keterangan": SHEET_DESCRIPTIONS.get(name, "-"),
                }
            )
    return pd.DataFrame(rows)


def apply_common_filters(
    df: pd.DataFrame,
    date_range: tuple[Any, Any] | None = None,
    areas: list[str] | None = None,
    extra_filters: dict[str, list[Any]] | None = None,
) -> pd.DataFrame:
    """Menerapkan filter rentang tanggal, area, dan filter kolom tambahan secara seragam."""
    filtered = df.copy()

    if date_range and len(date_range) == 2 and "date" in filtered.columns:
        start_dt = pd.to_datetime(date_range[0])
        end_dt = pd.to_datetime(date_range[1])
        filtered = filtered[(filtered["date"] >= start_dt) & (filtered["date"] <= end_dt)]

    if areas and "area" in filtered.columns:
        filtered = filtered[filtered["area"].isin(areas)]

    if extra_filters:
        for col, values in extra_filters.items():
            if values and col in filtered.columns:
                filtered = filtered[filtered[col].isin(values)]

    return filtered.reset_index(drop=True)
