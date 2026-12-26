"""Aplikasi utama MINING DATA INTELLIGENCE SYSTEM (MDIS) — Overview & Home Dashboard."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.data_loader import (
    DATA_PATH,
    MODELS_DIR,
    SHEET_NAMES,
    apply_common_filters,
    get_dataset_inventory,
    load_all_sheets,
)
from utils.prediction import check_models_ready
from utils.visualization import (
    apply_mdis_layout,
    format_angka,
    format_rupiah,
    get_asset_base64,
    load_custom_css,
    plot_area_chart,
    plot_bar_chart,
    plot_donut_chart,
    plot_trend_line,
    render_filter_status,
    render_footer,
    render_interpretation,
    render_kpi_card,
    render_section_title,
    render_status_badge,
)

st.set_page_config(
    page_title="MINING DATA INTELLIGENCE SYSTEM (MDIS)",
    page_icon="⛏️",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_custom_css()


def _render_sidebar(min_dt: dt.date, max_dt: dt.date, all_areas: list[str]) -> tuple[tuple[dt.date, dt.date] | None, list[str]]:
    """Menampilkan sidebar navigasi minimalis dan filter waktu/area global."""
    with st.sidebar:
        b64_logo = get_asset_base64("icons/analytics.png")
        if b64_logo:
            st.markdown(
                f'<div style="text-align:center;margin-bottom:0.5rem;">'
                f'<img src="data:image/png;base64,{b64_logo}" width="60" '
                'style="background:#FFFFFF;border-radius:12px;padding:6px;">'
                "</div>",
                unsafe_allow_html=True,
            )
        st.markdown("### MINING DATA INTELLIGENCE")
        st.caption("Enterprise Mining Analytics & Machine Learning Platform")
        st.divider()

        st.markdown("#### Filter Global Halaman Utama")
        if st.button("Reset Filter Global", width="stretch"):
            st.session_state["home_date"] = (min_dt, max_dt)
            st.session_state["home_areas"] = all_areas
            st.rerun()

        date_range = st.date_input(
            "Rentang Tanggal Operasional",
            value=st.session_state.get("home_date", (min_dt, max_dt)),
            min_value=min_dt,
            max_value=max_dt,
            key="home_date",
        )
        selected_areas = st.multiselect(
            "Area Operasi Tambang",
            options=all_areas,
            default=st.session_state.get("home_areas", all_areas),
            key="home_areas",
        )

        st.divider()
        st.markdown("**Modul Halaman:**")
        st.caption(
            "Gunakan menu navigasi di atas untuk berpindah ke halaman "
            "Analitik Produksi, Prediksi ML, Peralatan, Energi, K3, Bahaya, dan Evaluasi Model."
        )

    dr = date_range if isinstance(date_range, tuple) and len(date_range) == 2 else None
    return dr, selected_areas


def _render_hero_header(dataset_ok: bool, models_ready: bool) -> None:
    """1. Header utama MDIS bergaya Enterprise Mining BI."""
    now_str = dt.datetime.now().strftime("%d %B %Y • %H:%M WIB")
    b64_icon = get_asset_base64("icons/analytics.png")
    icon_html = (
        f'<img src="data:image/png;base64,{b64_icon}" '
        'style="width:54px;height:54px;border-radius:10px;background:#FFFFFF;padding:6px;object-fit:contain;">'
        if b64_icon
        else "⛏️"
    )
    sys_status = (
        render_status_badge("SISTEM AKTIF & SIAP", "good")
        if (dataset_ok and models_ready)
        else render_status_badge("PERLU PEMERIKSAAN MODEL/DATA", "warn")
    )

    st.markdown(
        f"""
        <div style="
            background: linear-gradient(135deg, #10243A 0%, #18365B 72%, #1E3A5F 100%);
            color: #FFFFFF;
            padding: 1.6rem 2rem;
            border-radius: 12px;
            border-left: 7px solid #F28C28;
            box-shadow: 0 6px 20px rgba(16, 36, 58, 0.18);
            margin-bottom: 1.4rem;
        ">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:1rem;">
                <div style="display:flex;align-items:center;gap:1rem;">
                    {icon_html}
                    <div>
                        <div style="font-size:0.75rem;letter-spacing:1.2px;color:#F28C28;font-weight:700;text-transform:uppercase;">
                            ENTERPRISE MINING BUSINESS INTELLIGENCE
                        </div>
                        <h1 style="color:#FFFFFF;margin:0.15rem 0;font-size:1.75rem;font-weight:800;">
                            MINING DATA INTELLIGENCE SYSTEM (MDIS)
                        </h1>
                        <p style="color:#CBD5E1;margin:0;font-size:0.95rem;">
                            Prediksi Produksi dan Analisis Keselamatan Kerja Pertambangan Menggunakan Machine Learning
                        </p>
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.82rem;color:#E2E8F0;margin-bottom:0.35rem;">{now_str}</div>
                    {sys_status}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_about_section() -> None:
    """2. Section Tentang Platform dan gambar operasional tambang terbuka."""
    col_left, col_right = st.columns([1.35, 1.0], gap="large")

    with col_left:
        st.markdown(
            """
            <div class="mdis-panel" style="height:100%;">
                <h3 style="color:#10243A;margin-top:0;border-left:4px solid #F28C28;padding-left:0.65rem;">
                    Tentang Platform MDIS
                </h3>
                <p style="color:#334155;line-height:1.6;font-size:0.93rem;">
                    <strong>MINING DATA INTELLIGENCE SYSTEM (MDIS)</strong> adalah platform analitik operasional
                    dan manajemen keselamatan pertambangan terpadu berbasis <em>Business Intelligence</em> dan
                    <em>Machine Learning</em>. Sistem ini mengintegrasikan 10 domain utama operasional tambang:
                </p>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.35rem 1rem;font-size:0.88rem;color:#1E293B;margin-bottom:0.75rem;">
                    <div>• <strong>Production Analytics</strong></div>
                    <div>• <strong>Near Miss Monitoring</strong></div>
                    <div>• <strong>Equipment Reliability</strong></div>
                    <div>• <strong>Environmental Monitoring</strong></div>
                    <div>• <strong>Fuel &amp; Energy Management</strong></div>
                    <div>• <strong>Geological Analytics</strong></div>
                    <div>• <strong>Occupational Health &amp; Safety (K3)</strong></div>
                    <div>• <strong>Human Resources Analytics</strong></div>
                    <div>• <strong>Hazard Detection</strong></div>
                    <div>• <strong>Financial Analytics</strong></div>
                </div>
                <p style="color:#64748B;font-size:0.82rem;margin-bottom:0;">
                    Kerangka acuan operasional: ISO 45001 (K3), ISO 14001 (Lingkungan), ISO 31000 (Risiko), dan CRISP-DM.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_right:
        b64_hero = get_asset_base64("images/mining_background.jpg")
        if b64_hero:
            st.markdown(
                f'<div class="mdis-panel" style="padding:0.5rem;">'
                f'<img src="data:image/jpeg;base64,{b64_hero}" '
                'style="width:100%;height:265px;object-fit:cover;border-radius:8px;display:block;">'
                '<div style="font-size:0.78rem;color:#64748B;text-align:center;padding-top:0.4rem;">'
                "Operasional Tambang Terbuka (Open-Pit Mining) &amp; Pemantauan Armada Terpadu"
                "</div></div>",
                unsafe_allow_html=True,
            )


def _render_status_cards(sheets: dict[str, pd.DataFrame]) -> None:
    """3. Kartu Status Dataset Utama dan Status Model Machine Learning aktual."""
    render_section_title("Status Infrastruktur Data & Model Machine Learning")
    dataset_ok = DATA_PATH.exists()
    total_rows = sum(len(df) for df in sheets.values())
    n_sheets = len(sheets)

    # Hitung status model aktual di folder models/
    domain_dirs = ("production", "safety", "hazard")
    total_model_files = 0
    trained_model_files = 0
    for d in domain_dirs:
        p = MODELS_DIR / d
        if p.exists():
            pkls = list(p.glob("*.pkl"))
            total_model_files += len(pkls)
            trained_model_files += sum(1 for f in pkls if f.stat().st_size > 0)

    prep_dir = MODELS_DIR / "preprocessing"
    prep_pkls = list(prep_dir.glob("*.pkl")) if prep_dir.exists() else []
    prep_ready = sum(1 for f in prep_pkls if f.stat().st_size > 0)
    ready_map = check_models_ready()
    all_ready = all(ready_map.values())

    c1, c2 = st.columns(2)
    with c1:
        badge_ds = render_status_badge("Tersedia & Tervalidasi" if dataset_ok else "Tidak Tersedia", "good" if dataset_ok else "crit")
        st.markdown(
            f"""
            <div class="mdis-panel">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                    <strong style="color:#10243A;font-size:1rem;">Status Dataset Utama</strong>
                    {badge_ds}
                </div>
                <div style="font-size:0.88rem;color:#334155;line-height:1.65;">
                    • Nama File: <code>data/MDIS_DATA.xlsx</code><br>
                    • Jumlah Sheet: <strong>{n_sheets} Sheet</strong><br>
                    • Total Data Terintegrasi: <strong>{format_angka(total_rows)} Baris</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        badge_ml = render_status_badge("Siap Digunakan" if all_ready else "Sebagian Belum Siap", "good" if all_ready else "warn")
        st.markdown(
            f"""
            <div class="mdis-panel">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                    <strong style="color:#10243A;font-size:1rem;">Status Model Machine Learning</strong>
                    {badge_ml}
                </div>
                <div style="font-size:0.88rem;color:#334155;line-height:1.65;">
                    • Model Terlatih: <strong>{trained_model_files} dari {total_model_files} file .pkl</strong> (Produksi, K3, Bahaya)<br>
                    • Artefak Preprocessing: <strong>{prep_ready} dari {len(prep_pkls)} file .pkl</strong> (Scaler, Encoder, Fitur)<br>
                    • Kesiapan Inferensi: <strong>{"Aktif" if all_ready else "Perlu Pelatihan"}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_kpi_grid(filtered: dict[str, pd.DataFrame], total_rows_all: int) -> None:
    """4. Ringkasan 6 Kartu KPI Utama dengan nilai aktual dari dataset."""
    render_section_title("Ringkasan Indikator Kinerja Utama (KPI)")

    prod = filtered["production"]
    equip = filtered["equipment"]
    safety = filtered["safety_k3"]
    hazard = filtered["hazard"]
    fuel = filtered["fuel_energy"]

    total_ton = prod["tonnage"].sum()
    target_ton = prod["target_tonnage"].sum()
    ach_pct = (total_ton / target_ton * 100.0) if target_ton > 0 else 0.0

    n_units = equip["equipment_id"].nunique() if not equip.empty else 0
    avg_avail = equip["availability_pct"].mean() if not equip.empty else 0.0

    berat_fatal = int(safety["severity"].isin(["Berat", "Fatal"]).sum()) if not safety.empty else 0
    ekstrem_haz = int((hazard["risk_level"] == "Ekstrem").sum()) if not hazard.empty else 0

    tot_kwh = fuel["energy_kwh"].sum()
    tot_liter = fuel["consumption_liter"].sum()

    filtered_sum = sum(len(df) for df in filtered.values())

    c1, c2, c3 = st.columns(3)
    with c1:
        render_kpi_card(
            "⛏️ Total Catatan Produksi",
            f"{format_angka(len(prod))} Catatan",
            f"Realisasi: {format_angka(total_ton, 0)} Ton ({format_angka(ach_pct, 1)}% dari target)",
            accent="orange",
        )
    with c2:
        render_kpi_card(
            "🚜 Total Unit Armada Terpantau",
            f"{format_angka(n_units)} Unit",
            f"Ketersediaan rata-rata: {format_angka(avg_avail, 1)}% ({format_angka(len(equip))} log)",
            accent="green" if avg_avail >= 85 else "yellow",
        )
    with c3:
        render_kpi_card(
            "🦺 Total Catatan Insiden K3",
            f"{format_angka(len(safety))} Kasus",
            f"Kategori Berat/Fatal: {format_angka(berat_fatal)} | Hari hilang: {format_angka(safety['lost_time_days'].sum())} hari",
            accent="red" if berat_fatal > 0 else "green",
        )

    st.markdown("<div style='height:0.65rem'></div>", unsafe_allow_html=True)
    c4, c5, c6 = st.columns(3)
    with c4:
        render_kpi_card(
            "⚠️ Total Laporan Potensi Bahaya",
            f"{format_angka(len(hazard))} Laporan",
            f"Risiko Ekstrem: {format_angka(ekstrem_haz)} | Skor rata-rata: {format_angka(hazard['risk_score'].mean() if not hazard.empty else 0, 1)}",
            accent="yellow",
        )
    with c5:
        render_kpi_card(
            "⚡ Total Konsumsi Energi & BBM",
            f"{format_angka(tot_kwh, 0)} kWh",
            f"Konsumsi BBM: {format_angka(tot_liter, 0)} Liter",
            accent="navy",
        )
    with c6:
        render_kpi_card(
            "🗄️ Total Data Operasional Terintegrasi",
            f"{format_angka(total_rows_all)} Baris",
            f"Cakupan filter aktif: {format_angka(filtered_sum)} baris pada 11 sheet",
            accent="green",
        )


def _render_dataset_inventory_and_preview(sheets: dict[str, pd.DataFrame]) -> None:
    """5. Inventaris 11 sheet dataset + Preview langsung tanpa meninggalkan halaman utama."""
    render_section_title("Inventaris & Pratinjau Seluruh Dataset (11 Sheet)")
    inv_df = get_dataset_inventory(clean=True)
    inv_df["Status Preprocessing"] = "Bersih (Deduplikasi & Validasi Tanggal)"
    st.dataframe(inv_df, width="stretch", hide_index=True)

    with st.expander("Pratinjau Langsung Isi Dataset per Sheet", expanded=False):
        selected_sheet = st.selectbox("Pilih Sheet untuk Pratinjau", options=list(SHEET_NAMES), key="preview_sheet_select")
        df_prev = sheets[selected_sheet]
        p1, p2, p3 = st.columns(3)
        p1.metric("Jumlah Baris", format_angka(len(df_prev)))
        p2.metric("Jumlah Kolom", format_angka(len(df_prev.columns)))
        p3.metric("Nilai Kosong", format_angka(int(df_prev.isna().sum().sum())))
        st.dataframe(df_prev.head(25), width="stretch", hide_index=True)


def _render_main_visualizations(filtered: dict[str, pd.DataFrame]) -> None:
    """6. Visualisasi utama lintas domain dengan variasi jenis grafik."""
    render_section_title("Visualisasi Analitik Utama Lintas Domain")

    prod = filtered["production"]
    equip = filtered["equipment"]
    fuel = filtered["fuel_energy"]
    safety = filtered["safety_k3"]
    hazard = filtered["hazard"]
    env = filtered["environmental"]
    fin = filtered["financial"]

    # Baris 1: Produksi (Line Chart) & Armada (Bar Chart)
    c1, c2 = st.columns(2)
    with c1:
        if not prod.empty:
            prod_m = (
                prod.assign(bulan=prod["date"].dt.to_period("M").astype(str))
                .groupby("bulan", as_index=False)[["tonnage", "target_tonnage"]]
                .sum()
                .sort_values("bulan")
            )
            pm_melt = prod_m.melt(id_vars="bulan", value_vars=["tonnage", "target_tonnage"], var_name="Seri", value_name="Tonase")
            pm_melt["Seri"] = pm_melt["Seri"].replace({"tonnage": "Aktual", "target_tonnage": "Target"})
            st.plotly_chart(
                plot_trend_line(pm_melt, "bulan", "Tonase", "Seri", "Tren Produksi Aktual vs Target Bulanan", "Bulan", "Tonase (Ton)", height=350),
                width="stretch",
            )
            peak_p = prod_m.loc[prod_m["tonnage"].idxmax()]
            render_interpretation(
                "Interpretasi Produksi",
                f"Puncak produksi tercatat pada <strong>{peak_p['bulan']}</strong> sebesar <strong>{format_angka(peak_p['tonnage'], 0)} Ton</strong>.",
            )

    with c2:
        if not equip.empty:
            eq_perf = equip.groupby("equipment_type", as_index=False)["availability_pct"].mean().sort_values("availability_pct")
            st.plotly_chart(
                plot_bar_chart(eq_perf, "availability_pct", "equipment_type", orientation="h", title="Kinerja Ketersediaan Armada (%) per Jenis Alat", xaxis_title="Availability (%)", yaxis_title="Jenis Alat Berat", height=350),
                width="stretch",
            )
            render_interpretation(
                "Interpretasi Armada",
                f"Unit dengan availability tertinggi adalah <strong>{eq_perf.iloc[-1]['equipment_type']}</strong> "
                f"(<strong>{format_angka(eq_perf.iloc[-1]['availability_pct'], 1)}%</strong>).",
            )

    # Baris 2: Energi (Area Chart) & K3 (Bar Chart)
    c3, c4 = st.columns(2)
    with c3:
        if not fuel.empty:
            fuel_m = (
                fuel.assign(bulan=fuel["date"].dt.to_period("M").astype(str))
                .groupby(["bulan", "fuel_type"], as_index=False)["energy_kwh"]
                .sum()
                .sort_values("bulan")
            )
            st.plotly_chart(
                plot_area_chart(fuel_m, "bulan", "energy_kwh", "fuel_type", "Tren Penggunaan Energi Bulanan (kWh)", "Bulan", "Energi (kWh)", height=350),
                width="stretch",
            )
            top_ft = fuel.groupby("fuel_type")["energy_kwh"].sum()
            render_interpretation(
                "Interpretasi Energi",
                f"Kontributor energi terbesar berasal dari <strong>{top_ft.idxmax()}</strong> "
                f"(<strong>{format_angka(top_ft.max(), 0)} kWh</strong>).",
            )

    with c4:
        if not safety.empty:
            sev_df = safety.groupby("severity", as_index=False)["incident_id"].count().rename(columns={"incident_id": "Jumlah"})
            st.plotly_chart(
                plot_bar_chart(
                    sev_df,
                    "severity",
                    "Jumlah",
                    "severity",
                    title="Distribusi Tingkat Keparahan Insiden K3",
                    xaxis_title="Tingkat Keparahan",
                    yaxis_title="Jumlah Insiden",
                    color_map={"Ringan": "#16A36A", "Sedang": "#D97706", "Berat": "#F28C28", "Fatal": "#DC3545"},
                    height=350,
                ),
                width="stretch",
            )
            render_interpretation(
                "Interpretasi K3",
                f"Mayoritas insiden berada pada tingkat <strong>{sev_df.sort_values('Jumlah', ascending=False).iloc[0]['severity']}</strong> "
                f"dari total <strong>{format_angka(len(safety))}</strong> kejadian.",
            )

    # Baris 3: Bahaya (Donut Chart), Lingkungan (Line Chart), Keuangan (Bar Chart)
    c5, c6, c7 = st.columns(3)
    with c5:
        if not hazard.empty:
            haz_df = hazard.groupby("risk_level", as_index=False)["hazard_id"].count().rename(columns={"hazard_id": "Jumlah"})
            st.plotly_chart(
                plot_donut_chart(
                    haz_df,
                    "risk_level",
                    "Jumlah",
                    title="Proporsi Tingkat Risiko Bahaya",
                    color_map={"Rendah": "#16A36A", "Sedang": "#D97706", "Tinggi": "#F28C28", "Ekstrem": "#DC3545"},
                    height=330,
                ),
                width="stretch",
            )

    with c6:
        if not env.empty:
            env_m = (
                env.assign(
                    bulan=env["date"].dt.to_period("M").astype(str),
                    memenuhi=(env["compliance_status"] == "Memenuhi").astype(float) * 100.0,
                )
                .groupby("bulan", as_index=False)["memenuhi"]
                .mean()
                .sort_values("bulan")
            )
            st.plotly_chart(
                plot_trend_line(env_m, "bulan", "memenuhi", title="Tren Kepatuhan Lingkungan Bulanan (%)", xaxis_title="Bulan", yaxis_title="Kepatuhan (%)", height=330),
                width="stretch",
            )

    with c7:
        if not fin.empty:
            fin_cc = fin.groupby("cost_center", as_index=False)["total_cost_idr"].sum().sort_values("total_cost_idr")
            fin_cc["Biaya (Miliar IDR)"] = fin_cc["total_cost_idr"] / 1_000_000_000.0
            st.plotly_chart(
                plot_bar_chart(fin_cc, "Biaya (Miliar IDR)", "cost_center", orientation="h", title="Ringkasan Biaya Operasional per Pusat Biaya", xaxis_title="Miliar IDR", yaxis_title="Pusat Biaya", height=330),
                width="stretch",
            )


def _render_area_zone_and_gallery(filtered: dict[str, pd.DataFrame]) -> None:
    """7. Visualisasi zona area tambang (tanpa koordinat palsu) & galeri operasional."""
    render_section_title("Pemetaan Zona Area Operasi & Galeri Aktivitas Pertambangan")
    st.caption(
        "Catatan Transparansi: Dataset MDIS_DATA.xlsx tidak memiliki kolom koordinat lintang/bujur (latitude/longitude), "
        "sehingga pemetaan disajikan berbasis agregasi zona area operasi aktual."
    )

    prod = filtered["production"]
    safety = filtered["safety_k3"]
    hazard = filtered["hazard"]

    p_area = prod.groupby("area")["tonnage"].sum().rename("Total Tonase (Ton)")
    s_area = safety.groupby("area")["incident_id"].count().rename("Insiden K3")
    h_area = hazard.groupby("area")["hazard_id"].count().rename("Laporan Bahaya")
    zone_df = pd.concat([p_area, s_area, h_area], axis=1).fillna(0).reset_index().rename(columns={"index": "Area", "area": "Area"})

    col_map, col_gal = st.columns([1.2, 1.0], gap="large")
    with col_map:
        st.dataframe(zone_df, width="stretch", hide_index=True)

    with col_gal:
        g1, g2, g3 = st.columns(3)
        for col_ui, img_file, caption in [
            (g1, "images/excavator.jpg", "Excavator Pit"),
            (g2, "images/mining_truck.jpg", "Hauling Truck"),
            (g3, "images/mining_safety.jpg", "Keselamatan K3"),
        ]:
            b64 = get_asset_base64(img_file)
            if b64:
                col_ui.markdown(
                    f'<div class="mdis-panel" style="padding:0.4rem;">'
                    f'<img src="data:image/jpeg;base64,{b64}" style="width:100%;height:125px;object-fit:cover;border-radius:6px;">'
                    f'<div style="font-size:0.75rem;text-align:center;color:#334155;padding-top:0.25rem;">{caption}</div>'
                    "</div>",
                    unsafe_allow_html=True,
                )


def _render_operational_summary(filtered: dict[str, pd.DataFrame]) -> None:
    """8. Ringkasan analitik operasional otomatis berbasis data aktual."""
    render_section_title("Ringkasan Analitik Operasional & Rekomendasi")

    prod = filtered["production"]
    equip = filtered["equipment"]
    safety = filtered["safety_k3"]
    fin = filtered["financial"]

    bullets: list[str] = []
    if not prod.empty:
        area_p = prod.groupby("area")["tonnage"].sum()
        bullets.append(
            f"<strong>Produktivitas Area:</strong> Area <strong>{area_p.idxmax()}</strong> menghasilkan output tertinggi "
            f"({format_angka(area_p.max(), 0)} Ton), sedangkan <strong>{area_p.idxmin()}</strong> terendah "
            f"({format_angka(area_p.min(), 0)} Ton)."
        )
    if not equip.empty:
        eq_a = equip.groupby("area")["availability_pct"].mean()
        bullets.append(
            f"<strong>Keandalan Armada:</strong> Area <strong>{eq_a.idxmin()}</strong> memiliki ketersediaan mekanis "
            f"terendah ({format_angka(eq_a.min(), 1)}%) dan perlu diprioritaskan untuk pemeliharaan preventif."
        )
    if not safety.empty:
        saf_a = safety.groupby("area")["incident_id"].count()
        bullets.append(
            f"<strong>Fokus Keselamatan (ISO 45001):</strong> Area <strong>{saf_a.idxmax()}</strong> mencatat insiden "
            f"terbanyak ({format_angka(saf_a.max())} kasus) dari total {format_angka(len(safety))} kejadian."
        )
    if not fin.empty:
        fin_c = fin.groupby("cost_center")["total_cost_idr"].sum()
        bullets.append(
            f"<strong>Efisiensi Biaya:</strong> Pusat biaya terbesar adalah <strong>{fin_c.idxmax()}</strong> "
            f"dengan nilai {format_rupiah(fin_c.max())}."
        )

    st.markdown(
        '<div class="mdis-panel"><ul style="margin:0;padding-left:1.25rem;line-height:1.7;color:#1E293B;">'
        + "".join(f"<li>{b}</li>" for b in bullets)
        + "</ul></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    """Entrypoint halaman utama MDIS."""
    try:
        sheets = load_all_sheets(clean=True)
    except Exception as exc:
        st.error(f"Gagal memuat dataset MDIS_DATA.xlsx: {exc}")
        return

    prod = sheets["production"]
    equip = sheets["equipment"]
    safety = sheets["safety_k3"]

    min_dt = prod["date"].min().date()
    max_dt = prod["date"].max().date()
    all_areas = sorted(
        set(prod["area"].dropna().unique())
        | set(equip["area"].dropna().unique())
        | set(safety["area"].dropna().unique())
    )

    dr, selected_areas = _render_sidebar(min_dt, max_dt, all_areas)

    filtered: dict[str, pd.DataFrame] = {}
    for name, df in sheets.items():
        areas_arg = selected_areas if "area" in df.columns else None
        filtered[name] = apply_common_filters(df, dr, areas_arg)

    total_rows_all = sum(len(df) for df in sheets.values())
    ready_map = check_models_ready()

    _render_hero_header(DATA_PATH.exists(), all(ready_map.values()))
    _render_about_section()
    _render_status_cards(sheets)

    render_filter_status(sum(len(df) for df in filtered.values()), total_rows_all, "baris data lintas 11 sheet")

    _render_kpi_grid(filtered, total_rows_all)
    _render_dataset_inventory_and_preview(sheets)
    _render_main_visualizations(filtered)
    _render_area_zone_and_gallery(filtered)
    _render_operational_summary(filtered)

    render_footer()


if __name__ == "__main__":
    main()
