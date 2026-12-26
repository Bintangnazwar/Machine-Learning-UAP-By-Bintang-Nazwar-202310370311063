"""Halaman 1: Ringkasan Eksekutif Operasional & Keselamatan Pertambangan."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import apply_common_filters, get_dataset_inventory, load_all_sheets
from utils.visualization import (
    format_angka,
    format_rupiah,
    load_custom_css,
    plot_area_chart,
    plot_bar_chart,
    plot_donut_chart,
    plot_gauge,
    plot_treemap,
    plot_trend_line,
    render_filter_status,
    render_footer,
    render_header,
    render_interpretation,
    render_kpi_card,
    render_section_title,
)

st.set_page_config(page_title="Ringkasan Eksekutif | MDIS", page_icon="📊", layout="wide")
load_custom_css()


def main() -> None:
    render_header(
        "Ringkasan Eksekutif Operasional & K3 Pertambangan",
        "Pusat kendali analitik terpadu seluruh 11 domain operasional pertambangan (>50.000 baris data aktual)",
        icon_filename="analytics.png",
    )

    try:
        sheets = load_all_sheets(clean=True)
        prod = sheets["production"]
        equip = sheets["equipment"]
        fuel = sheets["fuel_energy"]
        safety = sheets["safety_k3"]
        hazard = sheets["hazard"]
        near_miss = sheets["near_miss"]
        env = sheets["environmental"]
        fin = sheets["financial"]
        hr = sheets["human_resources"]
    except Exception as exc:
        st.error(f"Gagal memuat dataset utama: {exc}")
        return

    min_dt = prod["date"].min().date()
    max_dt = prod["date"].max().date()
    all_areas = sorted(
        set(prod["area"].dropna().unique())
        | set(equip["area"].dropna().unique())
        | set(safety["area"].dropna().unique())
    )

    with st.sidebar:
        st.markdown("### Filter Ringkasan Eksekutif")
        if st.button("Reset Filter", width="stretch"):
            st.session_state["ov_date"] = (min_dt, max_dt)
            st.session_state["ov_areas"] = all_areas
            st.rerun()

        date_range = st.date_input(
            "Rentang Tanggal",
            value=st.session_state.get("ov_date", (min_dt, max_dt)),
            min_value=min_dt,
            max_value=max_dt,
            key="ov_date",
        )
        selected_areas = st.multiselect(
            "Filter Area Operasi",
            options=all_areas,
            default=st.session_state.get("ov_areas", all_areas),
            key="ov_areas",
        )

    dr = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else None
    prod_f = apply_common_filters(prod, dr, selected_areas)
    equip_f = apply_common_filters(equip, dr, selected_areas)
    fuel_f = apply_common_filters(fuel, dr, selected_areas)
    safety_f = apply_common_filters(safety, dr, selected_areas)
    hazard_f = apply_common_filters(hazard, dr, selected_areas)
    nm_f = apply_common_filters(near_miss, dr, selected_areas)
    env_f = apply_common_filters(env, dr, selected_areas)
    fin_f = apply_common_filters(fin, dr, selected_areas)
    hr_f = apply_common_filters(hr, dr, None)

    total_rows_all = sum(len(df) for df in sheets.values())
    filtered_rows_core = (
        len(prod_f) + len(equip_f) + len(fuel_f) + len(safety_f)
        + len(hazard_f) + len(nm_f) + len(env_f) + len(fin_f) + len(hr_f)
    )
    render_filter_status(
        filtered_rows_core,
        total_rows_all,
        "baris data lintas domain (dari 11 sheet dataset)",
    )

    # =========================================================================
    # A. RINGKASAN KPI OPERASIONAL, ARMADA, ENERGI, K3, LINGKUNGAN & SDM
    # =========================================================================
    render_section_title("A. Ringkasan Indikator Kinerja Utama (KPI)")

    total_ton = prod_f["tonnage"].sum()
    target_ton = prod_f["target_tonnage"].sum()
    ach_pct = (total_ton / target_ton * 100.0) if target_ton > 0 else 0.0
    avg_prod = prod_f["tonnage"].mean() if not prod_f.empty else 0.0

    n_units = equip_f["equipment_id"].nunique() if not equip_f.empty else 0
    avg_avail = equip_f["availability_pct"].mean() if not equip_f.empty else 0.0
    total_op_hrs = equip_f["operating_hours"].sum()
    total_fuel_l = fuel_f["consumption_liter"].sum()

    total_cost = fin_f["total_cost_idr"].sum()
    tot_inc = len(safety_f)
    tot_haz = len(hazard_f)
    tot_nm = len(nm_f)
    env_ok_pct = (env_f["compliance_status"] == "Memenuhi").mean() * 100.0 if not env_f.empty else 0.0
    active_emp = hr_f["employee_id"].nunique() if not hr_f.empty else 0

    r1c1, r1c2, r1c3, r1c4 = st.columns(4)
    with r1c1:
        render_kpi_card("Total Produksi Aktual", f"{format_angka(total_ton, 0)} Ton", f"Dari {format_angka(len(prod_f))} catatan produksi", "orange")
    with r1c2:
        render_kpi_card("Total Target Produksi", f"{format_angka(target_ton, 0)} Ton", f"Selisih: {format_angka(total_ton - target_ton, 0)} Ton", "navy")
    with r1c3:
        render_kpi_card("Pencapaian Target", f"{format_angka(ach_pct, 1)}%", "Rasio aktual terhadap target", "green" if ach_pct >= 95 else "yellow")
    with r1c4:
        render_kpi_card("Rata-rata Produktivitas", f"{format_angka(avg_prod, 1)} Ton", "Rata-rata tonase per catatan shift", "navy")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns(5)
    with r2c1:
        render_kpi_card("Unit Alat Berat", f"{format_angka(n_units)} Unit", "Armada unik beroperasi", "navy")
    with r2c2:
        render_kpi_card("Ketersediaan Armada", f"{format_angka(avg_avail, 1)}%", "Rata-rata availability mekanis", "green" if avg_avail >= 85 else "yellow")
    with r2c3:
        render_kpi_card("Total Jam Operasional", f"{format_angka(total_op_hrs, 0)} Jam", f"Downtime: {format_angka(equip_f['downtime_hours'].sum(), 0)} Jam", "navy")
    with r2c4:
        render_kpi_card("Konsumsi Bahan Bakar", f"{format_angka(total_fuel_l, 0)} L", f"Energi: {format_angka(fuel_f['energy_kwh'].sum(), 0)} kWh", "orange")
    with r2c5:
        render_kpi_card("Total Biaya Operasional", format_rupiah(total_cost), f"{format_angka(len(fin_f))} transaksi tercatat", "navy")

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    r3c1, r3c2, r3c3, r3c4, r3c5 = st.columns(5)
    with r3c1:
        render_kpi_card("Total Insiden K3", format_angka(tot_inc), f"Hari hilang: {format_angka(safety_f['lost_time_days'].sum())} hari", "red" if tot_inc > 0 else "green")
    with r3c2:
        ekstrem_haz = int((hazard_f["risk_level"] == "Ekstrem").sum()) if not hazard_f.empty else 0
        render_kpi_card("Potensi Bahaya", format_angka(tot_haz), f"Risiko Ekstrem: {format_angka(ekstrem_haz)} temuan", "yellow")
    with r3c3:
        open_nm = int((nm_f["status"] == "Open").sum()) if not nm_f.empty else 0
        render_kpi_card("Kejadian Near Miss", format_angka(tot_nm), f"Status Open: {format_angka(open_nm)} kasus", "orange")
    with r3c4:
        render_kpi_card("Kepatuhan Lingkungan", f"{format_angka(env_ok_pct, 1)}%", f"{format_angka(len(env_f))} pengukuran parameter", "green" if env_ok_pct >= 80 else "red")
    with r3c5:
        render_kpi_card("Tenaga Kerja Aktif", f"{format_angka(active_emp)} Orang", f"{format_angka(len(hr_f))} catatan aktivitas SDM", "navy")

    # =========================================================================
    # B. ANALISIS TREN OPERASIONAL
    # =========================================================================
    render_section_title("B. Analisis Tren Operasional (Produksi, Biaya & Keselamatan)")
    col_t1, col_t2, col_t3 = st.columns([1.3, 1.3, 0.9])

    with col_t1:
        if not prod_f.empty:
            prod_m = (
                prod_f.assign(bulan=prod_f["date"].dt.to_period("M").astype(str))
                .groupby("bulan", as_index=False)[["tonnage", "target_tonnage"]]
                .sum()
                .sort_values("bulan")
            )
            prod_melt = prod_m.melt(id_vars="bulan", value_vars=["tonnage", "target_tonnage"], var_name="Kategori", value_name="Tonase")
            prod_melt["Kategori"] = prod_melt["Kategori"].replace({"tonnage": "Aktual", "target_tonnage": "Target"})
            st.plotly_chart(
                plot_trend_line(prod_melt, "bulan", "Tonase", "Kategori", "Tren Produksi Aktual vs Target Bulanan", "Bulan", "Tonase (Ton)", height=340),
                width="stretch",
            )
            peak_row = prod_m.loc[prod_m["tonnage"].idxmax()]
            low_row = prod_m.loc[prod_m["tonnage"].idxmin()]
            render_interpretation(
                "Analisis Tren Produksi",
                f"Produksi bulanan tertinggi terjadi pada <strong>{peak_row['bulan']}</strong> "
                f"({format_angka(peak_row['tonnage'], 0)} Ton) dan terendah pada <strong>{low_row['bulan']}</strong> "
                f"({format_angka(low_row['tonnage'], 0)} Ton). Total capaian periode terpilih adalah <strong>{format_angka(ach_pct, 1)}%</strong>.",
            )

    with col_t2:
        if not fin_f.empty and not safety_f.empty:
            fin_m = (
                fin_f.assign(bulan=fin_f["date"].dt.to_period("M").astype(str))
                .groupby("bulan", as_index=False)["total_cost_idr"]
                .sum()
                .sort_values("bulan")
            )
            fin_m["Biaya (Miliar IDR)"] = fin_m["total_cost_idr"] / 1_000_000_000.0
            st.plotly_chart(
                plot_area_chart(fin_m, "bulan", "Biaya (Miliar IDR)", title="Tren Biaya Operasional Bulanan (Miliar IDR)", xaxis_title="Bulan", yaxis_title="Miliar IDR", height=340),
                width="stretch",
            )
            max_fin = fin_m.loc[fin_m["Biaya (Miliar IDR)"].idxmax()]
            render_interpretation(
                "Analisis Tren Biaya",
                f"Pengeluaran tertinggi tercatat pada <strong>{max_fin['bulan']}</strong> sebesar "
                f"<strong>{format_rupiah(max_fin['total_cost_idr'])}</strong> dengan rata-rata bulanan "
                f"<strong>{format_rupiah(fin_m['total_cost_idr'].mean())}</strong>.",
            )

    with col_t3:
        st.plotly_chart(
            plot_gauge(ach_pct, "Capaian Target Produksi (%)", max_val=120.0, target_val=95.0, height=340),
            width="stretch",
        )
        render_interpretation(
            "Status Target",
            f"Realisasi saat ini berada pada <strong>{format_angka(ach_pct, 1)}%</strong> terhadap target 95,0%.",
        )

    # =========================================================================
    # C. DISTRIBUSI OPERASIONAL (VARIASI JENIS GRAFIK)
    # =========================================================================
    render_section_title("C. Distribusi Operasional Lintas Domain")
    d1, d2, d3 = st.columns(3)

    with d1:
        if not equip_f.empty:
            eq_cnt = equip_f.groupby("equipment_type", as_index=False)["equipment_id"].nunique().sort_values("equipment_id")
            eq_cnt.columns = ["Jenis Alat", "Jumlah Unit"]
            st.plotly_chart(
                plot_bar_chart(eq_cnt, "Jumlah Unit", "Jenis Alat", orientation="h", title="Peringkat Jumlah Unit per Jenis Alat Berat", xaxis_title="Jumlah Unit", yaxis_title="Jenis Alat", height=350),
                width="stretch",
            )

    with d2:
        if not fuel_f.empty:
            fuel_cnt = fuel_f.groupby("fuel_type", as_index=False)["consumption_liter"].sum()
            st.plotly_chart(
                plot_donut_chart(fuel_cnt, "fuel_type", "consumption_liter", title="Komposisi Konsumsi Bahan Bakar (Liter)", height=350),
                width="stretch",
            )

    with d3:
        if not fin_f.empty:
            fin_tree = fin_f.groupby(["cost_center", "area"], as_index=False)["total_cost_idr"].sum()
            st.plotly_chart(
                plot_treemap(fin_tree, ["cost_center", "area"], "total_cost_idr", title="Treemap Kontribusi Biaya per Pusat Biaya & Area", height=350),
                width="stretch",
            )

    # =========================================================================
    # D. RINGKASAN KONDISI PERTAMBANGAN (INSIGHT OTOMATIS BERBASIS DATA)
    # =========================================================================
    render_section_title("D. Ringkasan Kondisi Pertambangan (Insight Otomatis)")

    insights: list[str] = []
    if not prod_f.empty:
        area_prod = prod_f.groupby("area")["tonnage"].sum()
        insights.append(
            f"<strong>Area Produksi Tertinggi & Terendah:</strong> Area dengan output tertinggi adalah "
            f"<strong>{area_prod.idxmax()}</strong> ({format_angka(area_prod.max(), 0)} Ton), sedangkan terendah adalah "
            f"<strong>{area_prod.idxmin()}</strong> ({format_angka(area_prod.min(), 0)} Ton)."
        )
    if not fin_f.empty:
        cc_top = fin_f.groupby("cost_center")["total_cost_idr"].sum()
        cc_share = cc_top.max() / cc_top.sum() * 100.0
        insights.append(
            f"<strong>Kontributor Biaya Terbesar:</strong> Pusat biaya <strong>{cc_top.idxmax()}</strong> "
            f"menyerap <strong>{format_angka(cc_share, 1)}%</strong> total biaya ({format_rupiah(cc_top.max())})."
        )
    if not equip_f.empty:
        eq_low = equip_f.groupby("area")["availability_pct"].mean()
        insights.append(
            f"<strong>Area Armada Perlu Perhatian:</strong> Area <strong>{eq_low.idxmin()}</strong> memiliki rata-rata "
            f"ketersediaan terendah sebesar <strong>{format_angka(eq_low.min(), 1)}%</strong>."
        )
    if not safety_f.empty:
        saf_top_area = safety_f.groupby("area")["incident_id"].count()
        sev_bf = int(safety_f["severity"].isin(["Berat", "Fatal"]).sum())
        insights.append(
            f"<strong>Evaluasi Keselamatan Kerja (K3):</strong> Area <strong>{saf_top_area.idxmax()}</strong> mencatat "
            f"insiden terbanyak ({format_angka(saf_top_area.max())} kasus). Terdapat <strong>{format_angka(sev_bf)}</strong> "
            f"insiden kategori Berat/Fatal yang wajib dievaluasi sesuai standar ISO 45001."
        )

    st.markdown(
        '<div class="mdis-panel"><ul style="margin:0;padding-left:1.25rem;line-height:1.7;color:#1E293B;">'
        + "".join(f"<li>{item}</li>" for item in insights)
        + "</ul></div>",
        unsafe_allow_html=True,
    )

    # =========================================================================
    # E. INVENTARIS DATASET (11 SHEET)
    # =========================================================================
    render_section_title("E. Inventaris Seluruh Dataset MDIS_DATA.xlsx")
    inv_df = get_dataset_inventory(clean=True)
    st.dataframe(inv_df, width="stretch", hide_index=True)

    render_footer()


if __name__ == "__main__":
    main()
