"""Halaman 4: Analitik Peralatan & Keandalan Armada Pertambangan."""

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
    plot_bar_chart,
    plot_box_plot,
    plot_donut_chart,
    plot_gauge,
    plot_scatter,
    render_filter_status,
    render_footer,
    render_header,
    render_interpretation,
    render_kpi_card,
    render_section_title,
)

st.set_page_config(page_title="Analitik Peralatan | MDIS", page_icon="🚜", layout="wide")
load_custom_css()


def main() -> None:
    render_header(
        "Analitik Peralatan & Keandalan Armada",
        "Pemantauan ketersediaan mekanis (availability), utilisasi jam operasi, downtime, kondisi alat, dan biaya pemeliharaan",
        icon_filename="equipment.png",
    )

    try:
        equip = load_sheet("equipment")
    except Exception as exc:
        st.error(f"Gagal memuat data peralatan: {exc}")
        return

    min_dt = equip["date"].min().date()
    max_dt = equip["date"].max().date()
    areas = sorted(equip["area"].dropna().unique().tolist())
    eq_types = sorted(equip["equipment_type"].dropna().unique().tolist())
    conditions = sorted(equip["condition"].dropna().unique().tolist())

    with st.sidebar:
        st.markdown("### Filter Peralatan")
        if st.button("Reset Filter", width="stretch"):
            st.session_state["eq_date"] = (min_dt, max_dt)
            st.session_state["eq_areas"] = areas
            st.session_state["eq_types"] = eq_types
            st.session_state["eq_cond"] = conditions
            st.rerun()

        date_range = st.date_input("Rentang Tanggal", value=st.session_state.get("eq_date", (min_dt, max_dt)), min_value=min_dt, max_value=max_dt, key="eq_date")
        sel_areas = st.multiselect("Area Operasi", options=areas, default=st.session_state.get("eq_areas", areas), key="eq_areas")
        sel_types = st.multiselect("Jenis Peralatan", options=eq_types, default=st.session_state.get("eq_types", eq_types), key="eq_types")
        sel_cond = st.multiselect("Kondisi Alat", options=conditions, default=st.session_state.get("eq_cond", conditions), key="eq_cond")

    dr = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else None
    eq_f = apply_common_filters(
        equip,
        dr,
        sel_areas,
        extra_filters={"equipment_type": sel_types, "condition": sel_cond},
    )

    render_filter_status(len(eq_f), len(equip), "catatan operasional peralatan")

    if eq_f.empty:
        st.warning("Tidak ada data peralatan yang sesuai dengan filter.")
        render_footer()
        return

    avg_avail = eq_f["availability_pct"].mean()
    total_op = eq_f["operating_hours"].sum()
    total_down = eq_f["downtime_hours"].sum()
    util_pct = (total_op / (total_op + total_down) * 100.0) if (total_op + total_down) > 0 else 0.0
    total_maint = eq_f["maintenance_cost_idr"].sum()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Rata-rata Availability", f"{format_angka(avg_avail, 1)}%", f"{eq_f['equipment_id'].nunique()} Unit Unik", "green" if avg_avail >= 85 else "yellow")
    with k2:
        render_kpi_card("Rasio Utilisasi Operasi", f"{format_angka(util_pct, 1)}%", f"Operasi: {format_angka(total_op, 0)} Jam", "navy")
    with k3:
        render_kpi_card("Total Downtime", f"{format_angka(total_down, 0)} Jam", "Akumulasi waktu henti alat", "red")
    with k4:
        render_kpi_card("Biaya Pemeliharaan", format_rupiah(total_maint), f"Rata-rata: {format_rupiah(eq_f['maintenance_cost_idr'].mean())}/catatan", "orange")

    render_section_title("Ketersediaan Mekanis, Kondisi & Hubungan Operasi vs Downtime")
    c1, c2, c3 = st.columns([0.9, 1.1, 1.1])

    with c1:
        st.plotly_chart(
            plot_gauge(avg_avail, "Availability Armada (%)", max_val=100.0, target_val=85.0, height=330),
            width="stretch",
        )
        render_interpretation(
            "Status Ketersediaan",
            f"Availability rata-rata armada tercatat sebesar <strong>{format_angka(avg_avail, 1)}%</strong> terhadap standar target 85,0%.",
        )

    with c2:
        cond_cnt = eq_f.groupby("condition", as_index=False)["equipment_id"].count().rename(columns={"equipment_id": "Jumlah"})
        st.plotly_chart(
            plot_donut_chart(
                cond_cnt,
                "condition",
                "Jumlah",
                title="Proporsi Kondisi Peralatan",
                color_map={"Baik": "#16A34A", "Perlu Perawatan": "#D97706", "Kritis": "#DC2626"},
                height=330,
            ),
            width="stretch",
        )
        kritis_pct = (eq_f["condition"] == "Kritis").mean() * 100.0
        render_interpretation(
            "Evaluasi Kondisi Alat",
            f"Sebanyak <strong>{format_angka(kritis_pct, 1)}%</strong> catatan berada pada kondisi <strong>Kritis</strong>.",
        )

    with c3:
        by_type = eq_f.groupby("equipment_type", as_index=False)["availability_pct"].mean().sort_values("availability_pct")
        st.plotly_chart(
            plot_bar_chart(by_type, "availability_pct", "equipment_type", orientation="h", title="Availability (%) per Jenis Alat", xaxis_title="Availability (%)", yaxis_title="Jenis Alat", height=330),
            width="stretch",
        )
        render_interpretation(
            "Peringkat Jenis Alat",
            f"Jenis alat dengan ketersediaan tertinggi adalah <strong>{by_type.iloc[-1]['equipment_type']}</strong> "
            f"(<strong>{format_angka(by_type.iloc[-1]['availability_pct'], 1)}%</strong>).",
        )

    c4, c5 = st.columns(2)
    with c4:
        st.plotly_chart(
            plot_scatter(eq_f, "operating_hours", "downtime_hours", color_col="condition", title="Scatter Plot Jam Operasi vs Jam Downtime", xaxis_title="Jam Operasi", yaxis_title="Downtime (Jam)"),
            width="stretch",
        )
    with c5:
        eq_box = eq_f.assign(biaya_juta=eq_f["maintenance_cost_idr"] / 1_000_000.0)
        st.plotly_chart(
            plot_box_plot(eq_box, "equipment_type", "biaya_juta", title="Box Plot Biaya Pemeliharaan (Juta IDR) per Jenis Alat", xaxis_title="Jenis Alat", yaxis_title="Biaya (Juta IDR)"),
            width="stretch",
        )

    render_section_title("Tabel Inventaris & Performa Unit (Top 25 Downtime Tertinggi)")
    top_down = (
        eq_f.groupby(["equipment_id", "equipment_type", "manufacturer"], as_index=False)
        .agg(
            total_operasi_jam=("operating_hours", "sum"),
            total_downtime_jam=("downtime_hours", "sum"),
            rata_availability=("availability_pct", "mean"),
            biaya_maintenance_idr=("maintenance_cost_idr", "sum"),
        )
        .sort_values("total_downtime_jam", ascending=False)
        .head(25)
        .round(2)
    )
    top_down.columns = [
        "ID Unit",
        "Jenis Alat",
        "Pabrikan",
        "Jam Operasi",
        "Downtime (Jam)",
        "Availability (%)",
        "Biaya Maintenance (IDR)",
    ]
    st.dataframe(top_down, width="stretch", hide_index=True)

    st.download_button(
        label="Unduh Laporan Peralatan (CSV)",
        data=top_down.to_csv(index=False).encode("utf-8"),
        file_name="laporan_peralatan_mdis.csv",
        mime="text/csv",
    )

    render_footer()


if __name__ == "__main__":
    main()
