"""Halaman 6: Analisis Keselamatan & Kesehatan Kerja (K3) + Prediksi Keparahan Insiden."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import apply_common_filters, load_sheet
from utils.prediction import SAFETY_MODEL_FILES, predict_safety_severity
from utils.visualization import (
    format_angka,
    load_custom_css,
    plot_area_chart,
    plot_bar_chart,
    plot_donut_chart,
    render_filter_status,
    render_footer,
    render_header,
    render_interpretation,
    render_kpi_card,
    render_section_title,
    render_status_badge,
)

st.set_page_config(page_title="Keselamatan Kerja K3 | MDIS", page_icon="🦺", layout="wide")
load_custom_css()


def main() -> None:
    render_header(
        "Analisis Keselamatan & Kesehatan Kerja (K3)",
        "Pemantauan insiden kerja, hari tanpa kecelakaan berat/fatal, inspeksi keselamatan (ISO 45001), dan prediksi keparahan ML",
        icon_filename="safety_k3.png",
    )

    try:
        safety = load_sheet("safety_k3")
        inspection = load_sheet("inspection")
    except Exception as exc:
        st.error(f"Gagal memuat data K3 atau inspeksi: {exc}")
        return

    min_dt = safety["date"].min().date()
    max_dt = safety["date"].max().date()
    areas = sorted(safety["area"].dropna().unique().tolist())
    severities = sorted(safety["severity"].dropna().unique().tolist())
    shifts = sorted(safety["shift"].dropna().unique().tolist())

    with st.sidebar:
        st.markdown("### Filter Keselamatan K3")
        if st.button("Reset Filter", width="stretch"):
            st.session_state["k3_date"] = (min_dt, max_dt)
            st.session_state["k3_areas"] = areas
            st.session_state["k3_sev"] = severities
            st.session_state["k3_shift"] = shifts
            st.rerun()

        date_range = st.date_input("Rentang Tanggal", value=st.session_state.get("k3_date", (min_dt, max_dt)), min_value=min_dt, max_value=max_dt, key="k3_date")
        sel_areas = st.multiselect("Area Operasi", options=areas, default=st.session_state.get("k3_areas", areas), key="k3_areas")
        sel_sev = st.multiselect("Tingkat Keparahan", options=severities, default=st.session_state.get("k3_sev", severities), key="k3_sev")
        sel_shift = st.multiselect("Shift Kerja", options=shifts, default=st.session_state.get("k3_shift", shifts), key="k3_shift")

    dr = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else None
    saf_f = apply_common_filters(safety, dr, sel_areas, extra_filters={"severity": sel_sev, "shift": sel_shift})
    ins_f = apply_common_filters(inspection, dr, sel_areas)

    render_filter_status(len(saf_f), len(safety), "catatan insiden K3")

    if saf_f.empty:
        st.warning("Tidak ada data insiden K3 yang sesuai dengan filter.")
        render_footer()
        return

    tot_inc = len(saf_f)
    berat_fatal = int(saf_f["severity"].isin(["Berat", "Fatal"]).sum())
    tot_lost_days = int(saf_f["lost_time_days"].sum())
    avg_comp = ins_f["compliance_pct"].mean() if not ins_f.empty else 0.0

    # Hitung rekor hari terpanjang antar-insiden Berat/Fatal pada periode terfilter
    bf_dates = saf_f.loc[saf_f["severity"].isin(["Berat", "Fatal"]), "date"].dropna().sort_values()
    max_safe_streak = int(bf_dates.diff().dt.days.max()) if len(bf_dates) >= 2 else 0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Insiden K3", format_angka(tot_inc), f"Hari kerja hilang: {format_angka(tot_lost_days)} hari", "navy")
    with k2:
        render_kpi_card("Kasus Berat & Fatal", format_angka(berat_fatal), f"Rekor jeda terpanjang: {format_angka(max_safe_streak)} hari", "red" if berat_fatal > 0 else "green")
    with k3:
        render_kpi_card("Kepatuhan Inspeksi", f"{format_angka(avg_comp, 1)}%", f"{format_angka(len(ins_f))} kegiatan inspeksi", "green" if avg_comp >= 85 else "yellow")
    with k4:
        open_inv = int((saf_f["status"] != "Selesai").sum())
        render_kpi_card("Insiden Belum Selesai", format_angka(open_inv), "Status Investigasi / Tindakan Berjalan", "orange")

    render_section_title("Tren Kejadian, Distribusi Keparahan & Analisis Area")
    c1, c2 = st.columns(2)
    with c1:
        saf_m = (
            saf_f.assign(bulan=saf_f["date"].dt.to_period("M").astype(str))
            .groupby("bulan", as_index=False)["incident_id"]
            .count()
            .rename(columns={"incident_id": "Jumlah Insiden"})
            .sort_values("bulan")
        )
        st.plotly_chart(
            plot_area_chart(saf_m, "bulan", "Jumlah Insiden", title="Area Chart Tren Bulanan Insiden K3", xaxis_title="Bulan", yaxis_title="Jumlah Insiden"),
            width="stretch",
        )
        peak_saf = saf_m.loc[saf_m["Jumlah Insiden"].idxmax()]
        render_interpretation(
            "Tren Insiden Bulanan",
            f"Puncak insiden terjadi pada bulan <strong>{peak_saf['bulan']}</strong> dengan "
            f"<strong>{format_angka(peak_saf['Jumlah Insiden'])} kejadian</strong>.",
        )

    with c2:
        sev_cnt = saf_f.groupby("severity", as_index=False)["incident_id"].count().rename(columns={"incident_id": "Jumlah"})
        st.plotly_chart(
            plot_donut_chart(
                sev_cnt,
                "severity",
                "Jumlah",
                color_map={"Ringan": "#16A34A", "Sedang": "#D97706", "Berat": "#F97316", "Fatal": "#DC2626"},
                title="Proporsi Tingkat Keparahan Insiden",
            ),
            width="stretch",
        )

    c3, c4 = st.columns(2)
    with c3:
        type_cnt = saf_f.groupby("incident_type", as_index=False)["incident_id"].count().rename(columns={"incident_id": "Jumlah"}).sort_values("Jumlah")
        st.plotly_chart(
            plot_bar_chart(type_cnt, "Jumlah", "incident_type", orientation="h", title="Peringkat Jenis Insiden K3", xaxis_title="Jumlah Kasus", yaxis_title="Jenis Insiden"),
            width="stretch",
        )
    with c4:
        area_cnt = saf_f.groupby(["area", "severity"], as_index=False)["incident_id"].count().rename(columns={"incident_id": "Jumlah"})
        st.plotly_chart(
            plot_bar_chart(
                area_cnt,
                "area",
                "Jumlah",
                "severity",
                barmode="stack",
                color_map={"Ringan": "#16A34A", "Sedang": "#D97706", "Berat": "#F97316", "Fatal": "#DC2626"},
                title="Distribusi Insiden per Area Kerja & Keparahan",
                xaxis_title="Area Kerja",
                yaxis_title="Jumlah Kasus",
            ),
            width="stretch",
        )

    render_section_title("Simulasi Prediksi Tingkat Keparahan Insiden (Machine Learning)")
    with st.form("form_prediksi_k3"):
        p1, p2, p3, p4, p5 = st.columns(5)
        with p1:
            model_label = st.selectbox("Model Klasifikasi", options=list(SAFETY_MODEL_FILES.keys()))
        with p2:
            tgl = st.date_input("Tanggal", value=dt.date.today())
        with p3:
            area_in = st.selectbox("Area", options=areas)
        with p4:
            shift_in = st.selectbox("Shift", options=shifts)
        with p5:
            inc_type_in = st.selectbox("Jenis Insiden", options=sorted(safety["incident_type"].dropna().unique().tolist()))

        submit_k3 = st.form_submit_button("Prediksi Keparahan K3", type="primary")

    if submit_k3:
        try:
            res = predict_safety_severity(
                {"date": pd.Timestamp(tgl), "area": area_in, "shift": shift_in, "incident_type": inc_type_in},
                model_filename=SAFETY_MODEL_FILES[model_label],
            )
            sev = res["predicted_severity"]
            lvl_map = {"Ringan": "good", "Sedang": "warn", "Berat": "crit", "Fatal": "crit"}
            badge = render_status_badge(sev, lvl_map.get(sev, "info"))
            st.markdown(f'<div class="mdis-panel"><strong>Hasil Prediksi Keparahan:</strong> {badge}</div>', unsafe_allow_html=True)
            if res["probabilities"]:
                prob_df = pd.DataFrame(
                    [{"Tingkat Keparahan": k, "Probabilitas (%)": round(v * 100, 2)} for k, v in res["probabilities"].items()]
                ).sort_values("Probabilitas (%)", ascending=False)
                st.dataframe(prob_df, width="stretch", hide_index=True)
        except Exception as exc:
            st.error(f"Gagal memprediksi keparahan K3: {exc}")

    render_section_title("Riwayat Insiden K3 Terbaru (100 Baris Terfilter)")
    st.dataframe(saf_f.sort_values("date", ascending=False).head(100), width="stretch", hide_index=True)

    st.download_button(
        label="Unduh Data Insiden K3 Terfilter (CSV)",
        data=saf_f.to_csv(index=False).encode("utf-8"),
        file_name="laporan_keselamatan_k3.csv",
        mime="text/csv",
    )

    render_footer()


if __name__ == "__main__":
    main()
