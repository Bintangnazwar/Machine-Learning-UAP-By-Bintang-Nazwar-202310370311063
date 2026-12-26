"""Halaman 2: Analitik Produksi & Geologi Pertambangan."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import apply_common_filters, load_sheet
from utils.visualization import (
    format_angka,
    load_custom_css,
    plot_bar_chart,
    plot_box_plot,
    plot_correlation_heatmap,
    plot_donut_chart,
    plot_histogram,
    plot_scatter,
    plot_trend_line,
    render_filter_status,
    render_footer,
    render_header,
    render_interpretation,
    render_kpi_card,
    render_section_title,
)

st.set_page_config(page_title="Analitik Produksi | MDIS", page_icon="⛏️", layout="wide")
load_custom_css()


def main() -> None:
    render_header(
        "Analitik Produksi & Karakteristik Geologi",
        "Analisis mendalam capaian tonase, distribusi produksi, produktivitas shift, serta korelasi geologi",
        icon_filename="production.png",
    )

    try:
        prod = load_sheet("production")
        geo = load_sheet("geological")
    except Exception as exc:
        st.error(f"Gagal memuat data produksi atau geologi: {exc}")
        return

    min_dt = prod["date"].min().date()
    max_dt = prod["date"].max().date()
    areas = sorted(prod["area"].dropna().unique().tolist())
    commodities = sorted(prod["commodity"].dropna().unique().tolist())
    materials = sorted(prod["material_type"].dropna().unique().tolist())
    shifts = sorted(prod["shift"].dropna().unique().tolist())

    with st.sidebar:
        st.markdown("### Filter Produksi")
        if st.button("Reset Filter", width="stretch"):
            st.session_state["pa_date"] = (min_dt, max_dt)
            st.session_state["pa_areas"] = areas
            st.session_state["pa_comm"] = commodities
            st.session_state["pa_mat"] = materials
            st.session_state["pa_shift"] = shifts
            st.rerun()

        date_range = st.date_input("Rentang Tanggal", value=st.session_state.get("pa_date", (min_dt, max_dt)), min_value=min_dt, max_value=max_dt, key="pa_date")
        sel_areas = st.multiselect("Area Tambang", options=areas, default=st.session_state.get("pa_areas", areas), key="pa_areas")
        sel_comm = st.multiselect("Komoditas", options=commodities, default=st.session_state.get("pa_comm", commodities), key="pa_comm")
        sel_mat = st.multiselect("Jenis Material", options=materials, default=st.session_state.get("pa_mat", materials), key="pa_mat")
        sel_shift = st.multiselect("Shift Kerja", options=shifts, default=st.session_state.get("pa_shift", shifts), key="pa_shift")

    dr = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else None
    prod_f = apply_common_filters(
        prod,
        dr,
        sel_areas,
        extra_filters={"commodity": sel_comm, "material_type": sel_mat, "shift": sel_shift},
    )

    render_filter_status(len(prod_f), len(prod), "catatan produksi")

    if prod_f.empty:
        st.warning("Tidak ada data produksi yang sesuai dengan kombinasi filter.")
        render_footer()
        return

    total_ton = prod_f["tonnage"].sum()
    total_target = prod_f["target_tonnage"].sum()
    ach_pct = (total_ton / total_target * 100.0) if total_target > 0 else 0.0
    avg_grade = prod_f["grade_pct"].mean()
    avg_recovery = prod_f["recovery_pct"].mean()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Tonase Aktual", f"{format_angka(total_ton, 0)} Ton", f"Rata-rata: {format_angka(prod_f['tonnage'].mean(), 1)} Ton/catatan", "orange")
    with k2:
        render_kpi_card("Pencapaian Target", f"{format_angka(ach_pct, 1)}%", f"Target: {format_angka(total_target, 0)} Ton", "green" if ach_pct >= 95 else "yellow")
    with k3:
        render_kpi_card("Rata-rata Kadar (Grade)", f"{format_angka(avg_grade, 2)}%", "Persentase kandungan mineral", "navy")
    with k4:
        render_kpi_card("Rata-rata Recovery", f"{format_angka(avg_recovery, 2)}%", "Efisiensi perolehan pengolahan", "green")

    render_section_title("Tren Produksi & Pencapaian Target Antararea")
    c1, c2 = st.columns(2)
    with c1:
        monthly = (
            prod_f.assign(bulan=prod_f["date"].dt.to_period("M").astype(str))
            .groupby("bulan", as_index=False)[["tonnage", "target_tonnage"]]
            .sum()
            .sort_values("bulan")
        )
        m_melt = monthly.melt(id_vars="bulan", value_vars=["tonnage", "target_tonnage"], var_name="Kategori", value_name="Tonase")
        m_melt["Kategori"] = m_melt["Kategori"].replace({"tonnage": "Aktual", "target_tonnage": "Target"})
        st.plotly_chart(
            plot_trend_line(m_melt, "bulan", "Tonase", "Kategori", "Tren Produksi Aktual vs Target per Bulan", "Bulan", "Tonase (Ton)"),
            width="stretch",
        )
        best_m = monthly.loc[monthly["tonnage"].idxmax()]
        worst_m = monthly.loc[monthly["tonnage"].idxmin()]
        render_interpretation(
            "Interpretasi Tren Bulanan",
            f"Produksi tertinggi tercatat pada <strong>{best_m['bulan']}</strong> ({format_angka(best_m['tonnage'], 0)} Ton) "
            f"dan terendah pada <strong>{worst_m['bulan']}</strong> ({format_angka(worst_m['tonnage'], 0)} Ton).",
        )

    with c2:
        by_area = (
            prod_f.groupby("area", as_index=False)[["tonnage", "target_tonnage"]]
            .sum()
            .melt(id_vars="area", var_name="Jenis", value_name="Tonase")
        )
        by_area["Jenis"] = by_area["Jenis"].replace({"tonnage": "Aktual", "target_tonnage": "Target"})
        st.plotly_chart(
            plot_bar_chart(by_area, "area", "Tonase", "Jenis", "Perbandingan Tonase Aktual vs Target per Area", "Area Operasi", "Tonase (Ton)"),
            width="stretch",
        )
        area_ach = (prod_f.groupby("area")["tonnage"].sum() / prod_f.groupby("area")["target_tonnage"].sum() * 100.0)
        render_interpretation(
            "Pencapaian Target per Area",
            f"Area dengan rasio pencapaian target tertinggi adalah <strong>{area_ach.idxmax()}</strong> "
            f"(<strong>{format_angka(area_ach.max(), 1)}%</strong>), sedangkan terendah adalah "
            f"<strong>{area_ach.idxmin()}</strong> (<strong>{format_angka(area_ach.min(), 1)}%</strong>).",
        )

    render_section_title("Distribusi Tonase, Sebaran Komoditas & Korelasi Variabel")
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(
            plot_histogram(prod_f, "tonnage", nbins=35, title="Histogram Distribusi Tonase Produksi", xaxis_title="Tonase (Ton)", yaxis_title="Jumlah Catatan"),
            width="stretch",
        )
        render_interpretation(
            "Sebaran Distribusi Tonase",
            f"Median tonase berada pada <strong>{format_angka(prod_f['tonnage'].median(), 1)} Ton</strong> "
            f"dengan rentang antara {format_angka(prod_f['tonnage'].min(), 0)} hingga {format_angka(prod_f['tonnage'].max(), 0)} Ton.",
        )

    with c4:
        st.plotly_chart(
            plot_box_plot(prod_f, "commodity", "tonnage", title="Box Plot Sebaran Tonase per Komoditas", xaxis_title="Komoditas", yaxis_title="Tonase (Ton)"),
            width="stretch",
        )
        comm_med = prod_f.groupby("commodity")["tonnage"].median()
        render_interpretation(
            "Perbandingan Median Komoditas",
            f"Komoditas <strong>{comm_med.idxmax()}</strong> memiliki median tonase tertinggi sebesar "
            f"<strong>{format_angka(comm_med.max(), 1)} Ton</strong>.",
        )

    c5, c6 = st.columns(2)
    with c5:
        by_mat = prod_f.groupby("material_type", as_index=False)["tonnage"].sum()
        st.plotly_chart(
            plot_donut_chart(by_mat, "material_type", "tonnage", title="Proporsi Tonase Berdasarkan Jenis Material"),
            width="stretch",
        )

    with c6:
        st.plotly_chart(
            plot_correlation_heatmap(
                prod_f,
                ["tonnage", "target_tonnage", "grade_pct", "recovery_pct"],
                title="Heatmap Korelasi Variabel Numerik Produksi",
            ),
            width="stretch",
        )

    render_section_title("Ringkasan Sampel Geologi (Lembar Geological)")
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(
            plot_scatter(geo, "depth_m", "grade_pct", color_col="mineral", title="Scatter Plot Kedalaman Bor vs Kadar Mineral (%)", xaxis_title="Kedalaman (m)", yaxis_title="Kadar Mineral (%)"),
            width="stretch",
        )
    with g2:
        geo_tbl = (
            geo.groupby("mineral", as_index=False)
            .agg(
                jumlah_sampel=("sample_id", "count"),
                rata_kedalaman_m=("depth_m", "mean"),
                rata_grade_pct=("grade_pct", "mean"),
                rata_densitas=("density_t_m3", "mean"),
            )
            .round(2)
        )
        geo_tbl.columns = ["Mineral", "Jumlah Sampel", "Rata-rata Kedalaman (m)", "Rata-rata Grade (%)", "Densitas (t/m3)"]
        st.dataframe(geo_tbl, width="stretch", hide_index=True)

    render_section_title("Tabel Detail Catatan Produksi (100 Baris Terbaru Terfilter)")
    st.dataframe(prod_f.sort_values("date", ascending=False).head(100), width="stretch", hide_index=True)

    st.download_button(
        label="Unduh Seluruh Data Produksi Terfilter (CSV)",
        data=prod_f.to_csv(index=False).encode("utf-8"),
        file_name="laporan_produksi_terfilter.csv",
        mime="text/csv",
    )

    render_footer()


if __name__ == "__main__":
    main()
