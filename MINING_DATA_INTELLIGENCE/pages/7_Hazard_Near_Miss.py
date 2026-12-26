"""Halaman 7: Analisis Potensi Bahaya (Hazard) & Kejadian Nyaris Celaka (Near Miss)."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import apply_common_filters, load_sheet
from utils.prediction import HAZARD_MODEL_FILES, predict_hazard_risk
from utils.visualization import (
    apply_mdis_layout,
    format_angka,
    load_custom_css,
    plot_bar_chart,
    plot_donut_chart,
    plot_treemap,
    plot_trend_line,
    render_filter_status,
    render_footer,
    render_header,
    render_interpretation,
    render_kpi_card,
    render_section_title,
    render_status_badge,
)

st.set_page_config(page_title="Bahaya & Near Miss | MDIS", page_icon="⚠️", layout="wide")
load_custom_css()


def main() -> None:
    render_header(
        "Analisis Potensi Bahaya & Kejadian Nyaris Celaka",
        "Pemetaan matriks risiko 5x5 (ISO 31000), peringkat kategori bahaya, status tindak lanjut, dan prediksi risiko ML",
        icon_filename="hazard.png",
    )

    try:
        hazard = load_sheet("hazard")
        near_miss = load_sheet("near_miss")
    except Exception as exc:
        st.error(f"Gagal memuat data hazard atau near miss: {exc}")
        return

    min_dt = hazard["date"].min().date()
    max_dt = hazard["date"].max().date()
    areas = sorted(set(hazard["area"].dropna().unique()) | set(near_miss["area"].dropna().unique()))
    risk_levels = sorted(hazard["risk_level"].dropna().unique().tolist())

    with st.sidebar:
        st.markdown("### Filter Bahaya & Near Miss")
        if st.button("Reset Filter", width="stretch"):
            st.session_state["hz_date"] = (min_dt, max_dt)
            st.session_state["hz_areas"] = areas
            st.session_state["hz_risk"] = risk_levels
            st.rerun()

        date_range = st.date_input("Rentang Tanggal", value=st.session_state.get("hz_date", (min_dt, max_dt)), min_value=min_dt, max_value=max_dt, key="hz_date")
        sel_areas = st.multiselect("Area Operasi", options=areas, default=st.session_state.get("hz_areas", areas), key="hz_areas")
        sel_risk = st.multiselect("Tingkat Risiko Bahaya", options=risk_levels, default=st.session_state.get("hz_risk", risk_levels), key="hz_risk")

    dr = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else None
    haz_f = apply_common_filters(hazard, dr, sel_areas, extra_filters={"risk_level": sel_risk})
    nm_f = apply_common_filters(near_miss, dr, sel_areas)

    render_filter_status(len(haz_f) + len(nm_f), len(hazard) + len(near_miss), "laporan bahaya & near miss")

    if haz_f.empty:
        st.warning("Tidak ada data potensi bahaya untuk filter yang dipilih.")
        render_footer()
        return

    ekstrem_cnt = int((haz_f["risk_level"] == "Ekstrem").sum())
    uncontrolled_cnt = int((haz_f["control_status"] == "Belum Dikendalikan").sum())
    nm_open = int((nm_f["status"] == "Open").sum()) if not nm_f.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Laporan Bahaya", format_angka(len(haz_f)), f"Rata-rata Skor Risiko: {format_angka(haz_f['risk_score'].mean(), 1)}", "navy")
    with k2:
        render_kpi_card("Bahaya Risiko Ekstrem", format_angka(ekstrem_cnt), "Memerlukan pengendalian segera", "red")
    with k3:
        render_kpi_card("Belum Dikendalikan", format_angka(uncontrolled_cnt), "Status pengendalian terbuka", "yellow")
    with k4:
        render_kpi_card("Kejadian Nyaris Celaka", format_angka(len(nm_f)), f"Status Open: {format_angka(nm_open)} kasus", "orange")

    render_section_title("Matriks Risiko 5x5 & Tren Bulanan Potensi Bahaya")
    c1, c2 = st.columns(2)
    with c1:
        pivot = pd.crosstab(haz_f["likelihood"], haz_f["severity_score"]).reindex(index=[1, 2, 3, 4, 5], columns=[1, 2, 3, 4, 5], fill_value=0)
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=pivot.values,
                x=[f"Keparahan {c}" for c in pivot.columns],
                y=[f"Kemungkinan {r}" for r in pivot.index],
                colorscale=[[0, "#DCFCE7"], [0.4, "#FEF3C7"], [0.75, "#FB923C"], [1, "#DC2626"]],
                text=pivot.values,
                texttemplate="%{text}",
            )
        )
        st.plotly_chart(
            apply_mdis_layout(fig_hm, "Matriks Risiko 5x5 (Likelihood vs Severity)", "Tingkat Keparahan", "Tingkat Kemungkinan"),
            width="stretch",
        )
        render_interpretation(
            "Interpretasi Matriks Risiko",
            f"Terdapat <strong>{format_angka(ekstrem_cnt)} temuan</strong> pada zona risiko <strong>Ekstrem</strong> "
            f"(skor 15–25) yang harus diprioritaskan penanganannya.",
        )

    with c2:
        haz_m = (
            haz_f.assign(bulan=haz_f["date"].dt.to_period("M").astype(str))
            .groupby(["bulan", "risk_level"], as_index=False)["hazard_id"]
            .count()
            .rename(columns={"hazard_id": "Jumlah"})
            .sort_values("bulan")
        )
        st.plotly_chart(
            plot_trend_line(haz_m, "bulan", "Jumlah", "risk_level", "Tren Bulanan Laporan Bahaya per Tingkat Risiko", "Bulan", "Jumlah Laporan"),
            width="stretch",
        )

    render_section_title("Peringkat Kategori Bahaya, Komposisi & Status Tindak Lanjut Near Miss")
    c3, c4 = st.columns(2)
    with c3:
        haz_cat = haz_f.groupby("hazard_category", as_index=False)["hazard_id"].count().rename(columns={"hazard_id": "Jumlah"}).sort_values("Jumlah")
        st.plotly_chart(
            plot_bar_chart(haz_cat, "Jumlah", "hazard_category", orientation="h", title="Peringkat Kategori Potensi Bahaya", xaxis_title="Jumlah Temuan", yaxis_title="Kategori Bahaya"),
            width="stretch",
        )
    with c4:
        haz_tree = haz_f.groupby(["hazard_category", "control_status"], as_index=False)["hazard_id"].count().rename(columns={"hazard_id": "Jumlah"})
        st.plotly_chart(
            plot_treemap(haz_tree, ["hazard_category", "control_status"], "Jumlah", title="Treemap Kategori Bahaya & Status Pengendalian"),
            width="stretch",
        )

    c5, c6 = st.columns(2)
    with c5:
        if not nm_f.empty:
            nm_cat = nm_f.groupby("event_category", as_index=False)["near_miss_id"].count().rename(columns={"near_miss_id": "Jumlah"}).sort_values("Jumlah")
            st.plotly_chart(
                plot_bar_chart(nm_cat, "Jumlah", "event_category", orientation="h", title="Kategori Kejadian Nyaris Celaka (Near Miss)", xaxis_title="Jumlah Kejadian", yaxis_title="Kategori"),
                width="stretch",
            )
    with c6:
        if not nm_f.empty:
            nm_act = nm_f.groupby("status", as_index=False)["near_miss_id"].count().rename(columns={"near_miss_id": "Jumlah"})
            st.plotly_chart(
                plot_donut_chart(
                    nm_act,
                    "status",
                    "Jumlah",
                    color_map={"Closed": "#16A34A", "In Progress": "#D97706", "Open": "#DC2626"},
                    title="Status Tindak Lanjut Near Miss",
                ),
                width="stretch",
            )

    render_section_title("Prediksi Tingkat Risiko Bahaya (Machine Learning)")
    with st.form("form_prediksi_hazard"):
        h1, h2, h3 = st.columns(3)
        with h1:
            model_label = st.selectbox("Model Klasifikasi Bahaya", options=list(HAZARD_MODEL_FILES.keys()))
            tgl = st.date_input("Tanggal Pelaporan", value=dt.date.today())
        with h2:
            area_in = st.selectbox("Area", options=sorted(hazard["area"].dropna().unique().tolist()))
            cat_in = st.selectbox("Kategori Bahaya", options=sorted(hazard["hazard_category"].dropna().unique().tolist()))
        with h3:
            desc_in = st.selectbox("Deskripsi Bahaya", options=sorted(hazard["hazard_description"].dropna().unique().tolist()))
            ctrl_in = st.selectbox("Status Pengendalian", options=sorted(hazard["control_status"].dropna().unique().tolist()))

        submit_haz = st.form_submit_button("Prediksi Tingkat Risiko Bahaya", type="primary")

    if submit_haz:
        try:
            res = predict_hazard_risk(
                {
                    "date": pd.Timestamp(tgl),
                    "area": area_in,
                    "hazard_category": cat_in,
                    "hazard_description": desc_in,
                    "control_status": ctrl_in,
                },
                model_filename=HAZARD_MODEL_FILES[model_label],
            )
            rl = res["predicted_risk_level"]
            lvl_map = {"Rendah": "good", "Sedang": "warn", "Tinggi": "crit", "Ekstrem": "crit"}
            badge = render_status_badge(rl, lvl_map.get(rl, "info"))
            st.markdown(
                f'<div class="mdis-panel"><strong>Prediksi Tingkat Risiko:</strong> {badge}<br><br>'
                f"<strong>Rekomendasi Pengendalian (ISO 31000):</strong> {res['recommendation']}</div>",
                unsafe_allow_html=True,
            )
        except Exception as exc:
            st.error(f"Gagal memprediksi tingkat risiko bahaya: {exc}")

    render_footer()


if __name__ == "__main__":
    main()
