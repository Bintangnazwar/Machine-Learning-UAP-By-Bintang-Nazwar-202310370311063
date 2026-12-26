"""Halaman 8: Evaluasi dan Perbandingan Performa Model Machine Learning."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import MODELS_DIR, load_evaluation_csv
from utils.visualization import (
    load_custom_css,
    plot_bar_chart,
    plot_confusion_matrix,
    render_footer,
    render_header,
    render_interpretation,
    render_kpi_card,
    render_section_title,
)

st.set_page_config(page_title="Evaluasi Model ML | MDIS", page_icon="📈", layout="wide")
load_custom_css()


def _extract_feature_importance(domain: str, model_file: str, task_key: str) -> pd.DataFrame | None:
    """Mengekstrak feature importance atau magnitudo koefisien dari model terlatih."""
    model_path = MODELS_DIR / domain / model_file
    feat_path = MODELS_DIR / "preprocessing" / "feature_columns.pkl"
    if not model_path.exists() or not feat_path.exists():
        return None
    model = joblib.load(model_path)
    feat_map = joblib.load(feat_path)
    cols = feat_map.get(task_key, [])

    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        vals = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
    else:
        return None

    if len(vals) != len(cols):
        return None

    df_imp = (
        pd.DataFrame({"Fitur": cols, "Kepentingan": vals})
        .sort_values("Kepentingan", ascending=False)
        .head(12)
        .sort_values("Kepentingan", ascending=True)
    )
    return df_imp


def main() -> None:
    render_header(
        "Evaluasi & Perbandingan Model Machine Learning",
        "Hasil eksperimen aktual, cross-validation, confusion matrix, dan feature importance bebas data leakage (CRISP-DM)",
        icon_filename="machine_learning.png",
    )

    try:
        prod_m = load_evaluation_csv("production_metrics.csv")
        saf_m = load_evaluation_csv("safety_metrics.csv")
        haz_m = load_evaluation_csv("hazard_metrics.csv")
        comp_m = load_evaluation_csv("model_comparison.csv")
    except Exception as exc:
        st.error(
            f"Gagal memuat hasil evaluasi model: {exc}\n\n"
            "Jalankan `python -m pdm run python training/compare_models.py` untuk melatih model."
        )
        return

    best_prod = prod_m[prod_m["is_best"] == True].iloc[0]
    best_saf = saf_m[saf_m["is_best"] == True].iloc[0]
    best_haz = haz_m[haz_m["is_best"] == True].iloc[0]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Model Terbaik Produksi", str(best_prod["model_name"]), f"RMSE: {best_prod['rmse']:.2f} Ton | MAE: {best_prod['mae']:.2f} Ton", "orange")
    with k2:
        render_kpi_card("Model Terbaik Keselamatan K3", str(best_saf["model_name"]), f"F1-Score: {best_saf['f1_score']:.4f} | Akurasi: {best_saf['accuracy']:.4f}", "green")
    with k3:
        render_kpi_card("Model Terbaik Risiko Bahaya", str(best_haz["model_name"]), f"F1-Score: {best_haz['f1_score']:.4f} | Akurasi: {best_haz['accuracy']:.4f}", "navy")

    st.info(
        "**Metodologi Bebas Kebocoran Data (Zero Data Leakage):**\n"
        "- *Regresi Produksi*: `StandardScaler` di-fit hanya pada data latih (80%) dan dievaluasi pada data uji (20%) + 5-Fold Cross-Validation.\n"
        "- *Klasifikasi K3*: Variabel pasca-kejadian (`lost_time_days`, `status`) dikecualikan agar prediksi realistis sebelum investigasi.\n"
        "- *Klasifikasi Bahaya*: Variabel pembentuk skor (`risk_score`, `likelihood`, `severity_score`) dikecualikan karena `risk_level` diturunkan langsung dari `risk_score`."
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Prediksi Produksi (Regresi)", "Keselamatan K3 (Klasifikasi)", "Risiko Bahaya (Klasifikasi)", "Ringkasan Gabungan"]
    )

    with tab1:
        render_section_title("Perbandingan Algoritma Regresi Produksi")
        st.dataframe(
            prod_m[["model_name", "mae", "rmse", "r2_score", "mape_pct", "cv_rmse", "training_time_sec", "is_best"]],
            width="stretch",
            hide_index=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                plot_bar_chart(prod_m, "model_name", "rmse", title="Perbandingan RMSE Uji vs Model", xaxis_title="Algoritma", yaxis_title="RMSE (Ton)"),
                width="stretch",
            )
        with c2:
            imp_prod = _extract_feature_importance("production", str(best_prod["model_file"]), "production")
            if imp_prod is not None:
                st.plotly_chart(
                    plot_bar_chart(imp_prod, "Kepentingan", "Fitur", orientation="h", title=f"Feature Importance ({best_prod['model_name']})", xaxis_title="Skor Kepentingan", yaxis_title="Fitur"),
                    width="stretch",
                )
        render_interpretation(
            "Analisis Regresi Produksi",
            f"Model terbaik adalah <strong>{best_prod['model_name']}</strong> dengan RMSE <strong>{best_prod['rmse']:.2f} Ton</strong> "
            f"dan MAE <strong>{best_prod['mae']:.2f} Ton</strong>.",
        )

    with tab2:
        render_section_title("Perbandingan Algoritma Klasifikasi Keparahan K3")
        st.dataframe(
            saf_m[["model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc", "training_time_sec", "is_best"]],
            width="stretch",
            hide_index=True,
        )
        c1, c2, c3 = st.columns([1.0, 1.0, 1.0])
        with c1:
            st.plotly_chart(
                plot_bar_chart(saf_m, "model_name", "f1_score", title="Perbandingan F1-Score Weighted K3", xaxis_title="Algoritma", yaxis_title="F1-Score"),
                width="stretch",
            )
        with c2:
            selected_saf = st.selectbox("Pilih Model K3 untuk Confusion Matrix", options=saf_m["model_name"].tolist())
            row_s = saf_m[saf_m["model_name"] == selected_saf].iloc[0]
            cm_s = json.loads(row_s["confusion_matrix_json"])
            labels_s = json.loads(row_s["class_labels_json"])
            st.plotly_chart(plot_confusion_matrix(cm_s, labels_s, title=f"Confusion Matrix: {selected_saf}"), width="stretch")
        with c3:
            imp_saf = _extract_feature_importance("safety", str(best_saf["model_file"]), "safety")
            if imp_saf is not None:
                st.plotly_chart(
                    plot_bar_chart(imp_saf, "Kepentingan", "Fitur", orientation="h", title=f"Feature Importance ({best_saf['model_name']})", xaxis_title="Skor Kepentingan", yaxis_title="Fitur"),
                    width="stretch",
                )

    with tab3:
        render_section_title("Perbandingan Algoritma Klasifikasi Risiko Bahaya")
        st.dataframe(
            haz_m[["model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc", "training_time_sec", "is_best"]],
            width="stretch",
            hide_index=True,
        )
        c1, c2, c3 = st.columns([1.0, 1.0, 1.0])
        with c1:
            st.plotly_chart(
                plot_bar_chart(haz_m, "model_name", "f1_score", title="Perbandingan F1-Score Risiko Bahaya", xaxis_title="Algoritma", yaxis_title="F1-Score"),
                width="stretch",
            )
        with c2:
            selected_haz = st.selectbox("Pilih Model Bahaya untuk Confusion Matrix", options=haz_m["model_name"].tolist())
            row_h = haz_m[haz_m["model_name"] == selected_haz].iloc[0]
            cm_h = json.loads(row_h["confusion_matrix_json"])
            labels_h = json.loads(row_h["class_labels_json"])
            st.plotly_chart(plot_confusion_matrix(cm_h, labels_h, title=f"Confusion Matrix: {selected_haz}"), width="stretch")
        with c3:
            imp_haz = _extract_feature_importance("hazard", str(best_haz["model_file"]), "hazard")
            if imp_haz is not None:
                st.plotly_chart(
                    plot_bar_chart(imp_haz, "Kepentingan", "Fitur", orientation="h", title=f"Feature Importance ({best_haz['model_name']})", xaxis_title="Skor Kepentingan", yaxis_title="Fitur"),
                    width="stretch",
                )

    with tab4:
        render_section_title("Tabel Kompilasi Seluruh Model MDIS")
        st.dataframe(comp_m, width="stretch", hide_index=True)
        st.download_button(
            "Unduh Laporan Perbandingan Model (CSV)",
            data=comp_m.to_csv(index=False).encode("utf-8"),
            file_name="laporan_perbandingan_model_mdis.csv",
            mime="text/csv",
        )

    render_footer()


if __name__ == "__main__":
    main()
