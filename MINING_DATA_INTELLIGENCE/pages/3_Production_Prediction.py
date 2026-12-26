"""Halaman 3: Prediksi Tonase Produksi Berbasis Machine Learning."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import load_evaluation_csv, load_sheet
from utils.prediction import PRODUCTION_MODEL_FILES, predict_production
from utils.visualization import (
    format_angka,
    load_custom_css,
    plot_scatter,
    plot_trend_line,
    render_footer,
    render_header,
    render_interpretation,
    render_kpi_card,
    render_section_title,
    render_status_badge,
)

st.set_page_config(page_title="Prediksi Produksi | MDIS", page_icon="🤖", layout="wide")
load_custom_css()


def main() -> None:
    render_header(
        "Prediksi Produksi Pertambangan (Machine Learning)",
        "Simulasi prediksi tonase, perbandingan aktual vs prediksi historis, serta evaluasi performa model regresi",
        icon_filename="machine_learning.png",
    )

    try:
        prod = load_sheet("production")
    except Exception as exc:
        st.error(f"Gagal memuat referensi data produksi: {exc}")
        return

    areas = sorted(prod["area"].dropna().unique().tolist())
    shifts = sorted(prod["shift"].dropna().unique().tolist())
    commodities = sorted(prod["commodity"].dropna().unique().tolist())
    materials = sorted(prod["material_type"].dropna().unique().tolist())

    # Ringkasan Performa Model Produksi
    try:
        prod_eval = load_evaluation_csv("production_metrics.csv")
        best_row = prod_eval[prod_eval["is_best"] == True].iloc[0]
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            render_kpi_card("Model Terbaik Aktif", str(best_row["model_name"]), "Terpilih berdasarkan RMSE terendah", "orange")
        with e2:
            render_kpi_card("RMSE Pengujian", f"{best_row['rmse']:.2f} Ton", f"CV RMSE (5-Fold): {best_row['cv_rmse']:.2f} Ton", "navy")
        with e3:
            render_kpi_card("MAE Pengujian", f"{best_row['mae']:.2f} Ton", f"MAPE: {best_row['mape_pct']:.2f}%", "navy")
        with e4:
            render_kpi_card("R² Score", f"{best_row['r2_score']:.4f}", f"Data Uji: {int(best_row['test_samples'])} baris", "yellow")
    except Exception:
        st.warning("File metrik evaluasi produksi belum tersedia. Jalankan skrip pelatihan terlebih dahulu.")

    render_section_title("Simulasi Prediksi Tonase Produksi")
    with st.form("form_prediksi_produksi"):
        col1, col2, col3 = st.columns(3)
        with col1:
            model_label = st.selectbox("Pilih Model Regresi", options=list(PRODUCTION_MODEL_FILES.keys()))
            tanggal = st.date_input("Tanggal Operasi", value=dt.date.today())
            area = st.selectbox("Area Tambang", options=areas)
        with col2:
            shift = st.selectbox("Shift Kerja", options=shifts)
            commodity = st.selectbox("Komoditas", options=commodities)
            material_type = st.selectbox("Jenis Material", options=materials)
        with col3:
            target_tonnage = st.number_input("Target Tonase (Ton)", min_value=500.0, max_value=10000.0, value=float(round(prod["target_tonnage"].mean(), 2)), step=50.0)
            grade_pct = st.number_input("Kadar Mineral / Grade (%)", min_value=0.05, max_value=10.0, value=float(round(prod["grade_pct"].mean(), 3)), step=0.05)
            recovery_pct = st.number_input("Tingkat Recovery (%)", min_value=40.0, max_value=100.0, value=float(round(prod["recovery_pct"].mean(), 2)), step=0.5)

        submitted = st.form_submit_button("Jalankan Prediksi Tonase", type="primary", width="stretch")

    if submitted:
        payload = {
            "date": pd.Timestamp(tanggal),
            "area": area,
            "shift": shift,
            "commodity": commodity,
            "material_type": material_type,
            "target_tonnage": target_tonnage,
            "grade_pct": grade_pct,
            "recovery_pct": recovery_pct,
        }
        try:
            model_file = PRODUCTION_MODEL_FILES[model_label]
            res = predict_production(payload, model_filename=model_file)

            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Prediksi Tonase", f"{format_angka(res['predicted_tonnage'], 2)} Ton", f"Model: {model_label}", "orange")
            with k2:
                gap = res["gap_tonnage"]
                gap_str = f"+{format_angka(gap, 2)}" if gap >= 0 else format_angka(gap, 2)
                render_kpi_card("Selisih terhadap Target", f"{gap_str} Ton", f"Target: {format_angka(res['target_tonnage'], 2)} Ton", "green" if gap >= 0 else "yellow")
            with k3:
                render_kpi_card("Proyeksi Pencapaian", f"{format_angka(res['achievement_pct'], 1)}%", f"Status: {res['status']}", res["status_level"])

            badge_html = render_status_badge(res["status"], res["status_level"])
            st.markdown(
                f'<div class="mdis-panel"><strong>Interpretasi Hasil Prediksi:</strong> {badge_html}<br><br>'
                f"Untuk area <strong>{area}</strong> ({commodity} - {material_type}, Shift {shift}), model memprediksi "
                f"output sebesar <strong>{format_angka(res['predicted_tonnage'], 2)} Ton</strong>.</div>",
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(f"Gagal menjalankan prediksi produksi: {exc}")

    # Perbandingan Aktual vs Prediksi pada Seluruh Data Historis (Agergasi Bulanan)
    render_section_title("Perbandingan Aktual vs Prediksi Model pada Seluruh Data Historis")
    try:
        model_file_cmp = PRODUCTION_MODEL_FILES[model_label]
        hist_pred = predict_production(prod, model_filename=model_file_cmp)
        prod_cmp = prod[["date", "tonnage", "target_tonnage", "area", "commodity"]].copy()
        prod_cmp["prediksi_tonnage"] = hist_pred["all_predictions"]

        monthly_cmp = (
            prod_cmp.assign(bulan=prod_cmp["date"].dt.to_period("M").astype(str))
            .groupby("bulan", as_index=False)[["tonnage", "prediksi_tonnage"]]
            .mean()
            .sort_values("bulan")
        )
        m_melt = monthly_cmp.melt(id_vars="bulan", value_vars=["tonnage", "prediksi_tonnage"], var_name="Seri", value_name="Rata-rata Tonase")
        m_melt["Seri"] = m_melt["Seri"].replace({"tonnage": "Aktual Rata-rata", "prediksi_tonnage": "Prediksi Rata-rata"})

        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(
                plot_trend_line(m_melt, "bulan", "Rata-rata Tonase", "Seri", "Tren Bulanan Rata-rata Produksi Aktual vs Prediksi", "Bulan", "Tonase (Ton)"),
                width="stretch",
            )
            mae_hist = (prod_cmp["tonnage"] - prod_cmp["prediksi_tonnage"]).abs().mean()
            render_interpretation(
                "Evaluasi Historis Bulanan",
                f"Pada seluruh {format_angka(len(prod_cmp))} catatan produksi, rata-rata galat absolut (MAE) antara aktual "
                f"dan prediksi model adalah <strong>{format_angka(mae_hist, 2)} Ton</strong>.",
            )
        with c_right:
            st.plotly_chart(
                plot_scatter(prod_cmp, "tonnage", "prediksi_tonnage", color_col="commodity", title="Scatter Plot Aktual vs Prediksi Tonase", xaxis_title="Tonase Aktual (Ton)", yaxis_title="Tonase Prediksi (Ton)"),
                width="stretch",
            )
            render_interpretation(
                "Sebaran Prediksi terhadap Nilai Aktual",
                "Titik yang mendekati garis diagonal menunjukkan tingkat akurasi prediksi yang lebih baik.",
            )
    except Exception as exc:
        st.warning(f"Perbandingan historis belum dapat ditampilkan: {exc}")

    render_section_title("Prediksi Massal (Batch Prediction) dari File CSV")
    uploaded = st.file_uploader("Unggah file CSV parameter produksi (opsional)", type=["csv"])
    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
            res_batch = predict_production(batch_df, model_filename=PRODUCTION_MODEL_FILES[model_label])
            batch_df["prediksi_tonnage"] = res_batch["all_predictions"].round(2)
            st.success(f"Berhasil memprediksi {len(batch_df)} baris data.")
            st.dataframe(batch_df.head(50), width="stretch", hide_index=True)
            st.download_button(
                "Unduh Hasil Prediksi Massal (CSV)",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="hasil_prediksi_produksi_batch.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Gagal memproses prediksi massal: {exc}")

    render_footer()


if __name__ == "__main__":
    main()
