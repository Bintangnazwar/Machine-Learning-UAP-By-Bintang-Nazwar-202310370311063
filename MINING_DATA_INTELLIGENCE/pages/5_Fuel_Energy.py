"""Halaman 5: Analitik Bahan Bakar, Energi, dan Kepatuhan Lingkungan."""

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
    format_rupiah,
    load_custom_css,
    plot_area_chart,
    plot_bar_chart,
    plot_donut_chart,
    plot_scatter,
    plot_treemap,
    render_filter_status,
    render_footer,
    render_header,
    render_interpretation,
    render_kpi_card,
    render_section_title,
)

st.set_page_config(page_title="Bahan Bakar & Energi | MDIS", page_icon="⛽", layout="wide")
load_custom_css()


def main() -> None:
    render_header(
        "Analitik Bahan Bakar, Energi & Lingkungan",
        "Pemantauan konsumsi bahan bakar, energi listrik (kWh), efisiensi biaya energi, dan kepatuhan lingkungan (ISO 14001)",
        icon_filename="fuel_energy.png",
    )

    try:
        fuel = load_sheet("fuel_energy")
        env = load_sheet("environmental")
    except Exception as exc:
        st.error(f"Gagal memuat data bahan bakar atau lingkungan: {exc}")
        return

    min_dt = fuel["date"].min().date()
    max_dt = fuel["date"].max().date()
    areas = sorted(fuel["area"].dropna().unique().tolist())
    fuel_types = sorted(fuel["fuel_type"].dropna().unique().tolist())

    with st.sidebar:
        st.markdown("### Filter Energi & Lingkungan")
        if st.button("Reset Filter", width="stretch"):
            st.session_state["fe_date"] = (min_dt, max_dt)
            st.session_state["fe_areas"] = areas
            st.session_state["fe_types"] = fuel_types
            st.rerun()

        date_range = st.date_input("Rentang Tanggal", value=st.session_state.get("fe_date", (min_dt, max_dt)), min_value=min_dt, max_value=max_dt, key="fe_date")
        sel_areas = st.multiselect("Area Operasi", options=areas, default=st.session_state.get("fe_areas", areas), key="fe_areas")
        sel_fuels = st.multiselect("Jenis Bahan Bakar", options=fuel_types, default=st.session_state.get("fe_types", fuel_types), key="fe_types")

    dr = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else None
    fuel_f = apply_common_filters(fuel, dr, sel_areas, extra_filters={"fuel_type": sel_fuels})
    env_f = apply_common_filters(env, dr, sel_areas)

    render_filter_status(len(fuel_f), len(fuel), "catatan konsumsi bahan bakar & energi")

    if fuel_f.empty:
        st.warning("Tidak ada data bahan bakar yang sesuai dengan filter.")
        render_footer()
        return

    tot_liter = fuel_f["consumption_liter"].sum()
    tot_kwh = fuel_f["energy_kwh"].sum()
    tot_cost = fuel_f["cost_idr"].sum()
    cost_per_liter = (tot_cost / tot_liter) if tot_liter > 0 else 0.0
    env_ok = (env_f["compliance_status"] == "Memenuhi").mean() * 100.0 if not env_f.empty else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Total Konsumsi BBM", f"{format_angka(tot_liter, 0)} L", f"Rata-rata biaya: {format_rupiah(cost_per_liter)}/L", "orange")
    with k2:
        render_kpi_card("Total Konsumsi Energi", f"{format_angka(tot_kwh, 0)} kWh", f"Rasio energi: {format_angka(tot_kwh / tot_liter if tot_liter > 0 else 0, 2)} kWh/L", "navy")
    with k3:
        render_kpi_card("Total Biaya Energi", format_rupiah(tot_cost), f"Dari {format_angka(len(fuel_f))} catatan pengisian", "yellow")
    with k4:
        render_kpi_card(
            "Kepatuhan Lingkungan",
            f"{format_angka(env_ok, 1)}%",
            f"{int((env_f['compliance_status'] == 'Melebihi Ambang').sum())} Melebihi Ambang",
            "green" if env_ok >= 80 else "red",
        )

    render_section_title("Tren Konsumsi Energi & Komposisi Biaya per Area")
    c1, c2 = st.columns(2)
    with c1:
        monthly = (
            fuel_f.assign(bulan=fuel_f["date"].dt.to_period("M").astype(str))
            .groupby(["bulan", "fuel_type"], as_index=False)["consumption_liter"]
            .sum()
            .sort_values("bulan")
        )
        st.plotly_chart(
            plot_area_chart(monthly, "bulan", "consumption_liter", "fuel_type", "Area Chart Tren Bulanan Konsumsi BBM (Liter)", "Bulan", "Konsumsi (Liter)"),
            width="stretch",
        )
        top_f = fuel_f.groupby("fuel_type")["consumption_liter"].sum()
        render_interpretation(
            "Dominasi Jenis Bahan Bakar",
            f"Jenis bahan bakar dengan konsumsi terbesar adalah <strong>{top_f.idxmax()}</strong> "
            f"(<strong>{format_angka(top_f.max(), 0)} Liter</strong>).",
        )

    with c2:
        tree_df = fuel_f.groupby(["fuel_type", "area"], as_index=False)["cost_idr"].sum()
        st.plotly_chart(
            plot_treemap(tree_df, ["fuel_type", "area"], "cost_idr", title="Treemap Biaya Energi per Jenis BBM & Area"),
            width="stretch",
        )
        top_area_cost = fuel_f.groupby("area")["cost_idr"].sum()
        render_interpretation(
            "Konsentrasi Biaya Energi",
            f"Area dengan pengeluaran energi tertinggi adalah <strong>{top_area_cost.idxmax()}</strong> "
            f"(<strong>{format_rupiah(top_area_cost.max())}</strong>).",
        )

    render_section_title("Efisiensi Konsumsi & Kepatuhan Ambang Batas Lingkungan")
    e1, e2 = st.columns(2)
    with e1:
        st.plotly_chart(
            plot_scatter(fuel_f, "consumption_liter", "energy_kwh", color_col="fuel_type", title="Scatter Plot Konsumsi BBM (Liter) vs Energi (kWh)", xaxis_title="Konsumsi BBM (Liter)", yaxis_title="Energi (kWh)"),
            width="stretch",
        )
    with e2:
        if not env_f.empty:
            env_comp = env_f.groupby(["parameter", "compliance_status"], as_index=False)["environment_record_id"].count().rename(columns={"environment_record_id": "Jumlah"})
            st.plotly_chart(
                plot_bar_chart(
                    env_comp,
                    "parameter",
                    "Jumlah",
                    "compliance_status",
                    title="Status Kepatuhan Parameter Lingkungan (ISO 14001)",
                    xaxis_title="Parameter",
                    yaxis_title="Jumlah Pengukuran",
                    barmode="stack",
                    color_map={"Memenuhi": "#16A34A", "Melebihi Ambang": "#DC2626"},
                ),
                width="stretch",
            )

    st.download_button(
        label="Unduh Data Konsumsi Energi Terfilter (CSV)",
        data=fuel_f.to_csv(index=False).encode("utf-8"),
        file_name="laporan_bahan_bakar_energi.csv",
        mime="text/csv",
    )

    render_footer()


if __name__ == "__main__":
    main()
