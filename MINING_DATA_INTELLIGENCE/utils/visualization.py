"""Modul komponen visualisasi, gaya enterprise, dan grafik Plotly MDIS."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import ASSETS_DIR

MDIS_PALETTE: dict[str, str] = {
    "navy": "#10243A",
    "navy_light": "#18365B",
    "steel": "#334155",
    "gray": "#64748B",
    "orange": "#F28C28",
    "green": "#16A36A",
    "yellow": "#D97706",
    "red": "#DC3545",
    "blue": "#0284C7",
    "teal": "#0D9488",
}

MDIS_COLOR_SEQUENCE: list[str] = [
    "#10243A",
    "#F28C28",
    "#0284C7",
    "#16A36A",
    "#D97706",
    "#DC3545",
    "#64748B",
]


def load_custom_css() -> None:
    """Memuat stylesheet CSS kustom dari assets/css/style.css."""
    css_path = ASSETS_DIR / "css" / "style.css"
    if css_path.exists():
        css_text = css_path.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


def get_asset_base64(relative_path: str) -> str | None:
    """Mengonversi aset gambar menjadi base64 untuk disematkan pada HTML."""
    path = ASSETS_DIR / relative_path
    if not path.exists():
        return None
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def format_angka(value: float | int, decimals: int = 0) -> str:
    """Memformat angka dengan pemisah ribuan titik dan desimal koma (standar Indonesia)."""
    if pd.isna(value):
        return "-"
    formatted = f"{value:,.{decimals}f}"
    return formatted.replace(",", "X").replace(".", ",").replace("X", ".")


def format_rupiah(value: float | int) -> str:
    """Memformat nominal Rupiah secara ringkas dan mudah dibaca."""
    if pd.isna(value):
        return "-"
    abs_val = abs(value)
    sign = "-" if value < 0 else ""
    if abs_val >= 1_000_000_000_000:
        return f"{sign}Rp {format_angka(abs_val / 1_000_000_000_000, 2)} T"
    if abs_val >= 1_000_000_000:
        return f"{sign}Rp {format_angka(abs_val / 1_000_000_000, 2)} M"
    if abs_val >= 1_000_000:
        return f"{sign}Rp {format_angka(abs_val / 1_000_000, 2)} Jt"
    return f"{sign}Rp {format_angka(abs_val, 0)}"


def render_header(title: str, subtitle: str, icon_filename: str | None = None) -> None:
    """Menampilkan banner header halaman bergaya enterprise pertambangan."""
    icon_html = ""
    if icon_filename:
        b64 = get_asset_base64(f"icons/{icon_filename}")
        if b64:
            icon_html = (
                f'<img src="data:image/png;base64,{b64}" '
                'style="width:46px;height:46px;border-radius:8px;margin-right:14px;'
                'background:#FFFFFF;padding:4px;object-fit:contain;" />'
            )

    html = f"""
    <div class="mdis-header-banner">
        <div style="display:flex;align-items:center;">
            {icon_html}
            <div>
                <h1>{title}</h1>
                <p>{subtitle}</p>
            </div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_card(
    label: str,
    value: str,
    sub: str = "",
    accent: str = "navy",
) -> None:
    """Menampilkan kartu KPI dengan aksen warna status industrial."""
    accent_class = f"accent-{accent}" if accent in {"orange", "green", "yellow", "red"} else ""
    html = f"""
    <div class="mdis-kpi-card {accent_class}">
        <div class="mdis-kpi-label">{label}</div>
        <div class="mdis-kpi-value">{value}</div>
        <div class="mdis-kpi-sub">{sub}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_section_title(title: str) -> None:
    """Menampilkan judul sub-bagian dengan garis aksen oranye."""
    st.markdown(f'<div class="mdis-section-title">{title}</div>', unsafe_allow_html=True)


def render_status_badge(text: str, level: str = "info") -> str:
    """Mengembalikan HTML badge status (good, warn, crit, info)."""
    cls = f"mdis-badge mdis-badge-{level}"
    return f'<span class="{cls}">{text}</span>'


def render_footer() -> None:
    """Menampilkan footer standar aplikasi MDIS."""
    st.markdown(
        '<div class="mdis-footer">'
        "MINING DATA INTELLIGENCE SYSTEM (MDIS) &bull; "
        "Acuan Operasional: ISO 45001 (K3), ISO 14001 (Lingkungan), ISO 31000 (Risiko), CRISP-DM"
        "</div>",
        unsafe_allow_html=True,
    )


def apply_mdis_layout(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 380,
) -> go.Figure:
    """Menerapkan tata letak dan palet warna konsisten pada grafik Plotly."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=MDIS_PALETTE["navy"], family="Inter, sans-serif")),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        height=height,
        margin=dict(l=40, r=25, t=50, b=40),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(color=MDIS_PALETTE["steel"], size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="closest",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#E2E8F0", zeroline=False)
    return fig


def plot_trend_line(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 380,
) -> go.Figure:
    """Membuat grafik tren garis interaktif."""
    fig = px.line(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        markers=True,
        color_discrete_sequence=MDIS_COLOR_SEQUENCE,
    )
    return apply_mdis_layout(fig, title, xaxis_title, yaxis_title, height)


def plot_bar_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    orientation: str = "v",
    barmode: str = "group",
    color_map: dict[str, str] | None = None,
    height: int = 380,
) -> go.Figure:
    """Membuat grafik batang interaktif."""
    fig = px.bar(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        orientation=orientation,
        barmode=barmode,
        color_discrete_map=color_map,
        color_discrete_sequence=MDIS_COLOR_SEQUENCE,
    )
    return apply_mdis_layout(fig, title, xaxis_title, yaxis_title, height)


def plot_donut_chart(
    df: pd.DataFrame,
    names_col: str,
    values_col: str,
    title: str = "",
    color_map: dict[str, str] | None = None,
    height: int = 360,
) -> go.Figure:
    """Membuat grafik donat proporsi kategori."""
    fig = px.pie(
        df,
        names=names_col,
        values=values_col,
        hole=0.48,
        color=names_col,
        color_discrete_map=color_map,
        color_discrete_sequence=MDIS_COLOR_SEQUENCE,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return apply_mdis_layout(fig, title, height=height)


def plot_confusion_matrix(
    cm: np.ndarray | list[list[int]],
    labels: list[str],
    title: str = "Matriks Kebingungan (Confusion Matrix)",
    height: int = 400,
) -> go.Figure:
    """Membuat heatmap Confusion Matrix interaktif."""
    cm_arr = np.asarray(cm)
    fig = go.Figure(
        data=go.Heatmap(
            z=cm_arr,
            x=labels,
            y=labels,
            colorscale=[[0, "#F8FAFC"], [0.5, "#38BDF8"], [1, "#0B192C"]],
            text=cm_arr,
            texttemplate="%{text}",
            textfont={"size": 13},
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed")
    return apply_mdis_layout(fig, title, "Kelas Prediksi", "Kelas Aktual", height)


def render_filter_status(filtered_count: int, total_count: int, entity_name: str = "catatan") -> None:
    """Menampilkan jumlah data aktif yang sedang dianalisis setelah filter diterapkan."""
    pct = (filtered_count / total_count * 100.0) if total_count > 0 else 0.0
    st.markdown(
        f'<div style="background:#E0F2FE;border-left:4px solid #0284C7;padding:0.6rem 1rem;'
        f'border-radius:6px;margin-bottom:1rem;font-size:0.88rem;color:#075985;">'
        f"<strong>Cakupan Data Aktif:</strong> Menampilkan <strong>{format_angka(filtered_count)}</strong> "
        f"dari total <strong>{format_angka(total_count)}</strong> {entity_name} "
        f"({format_angka(pct, 1)}%)."
        f"</div>",
        unsafe_allow_html=True,
    )


def render_interpretation(title: str, body: str) -> None:
    """Menampilkan kotak interpretasi analitik berbasis data aktual di bawah grafik."""
    st.markdown(
        f'<div style="background:#F8FAFC;border:1px solid #E2E8F0;border-left:4px solid #F97316;'
        f'padding:0.75rem 1rem;border-radius:6px;margin-top:-0.35rem;margin-bottom:1.1rem;'
        f'font-size:0.88rem;color:#334155;line-height:1.5;">'
        f'<strong style="color:#0B192C;">{title}:</strong> {body}'
        f"</div>",
        unsafe_allow_html=True,
    )


def plot_area_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 380,
) -> go.Figure:
    """Membuat grafik area untuk tren akumulasi atau komposisi waktu."""
    fig = px.area(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        color_discrete_sequence=MDIS_COLOR_SEQUENCE,
    )
    return apply_mdis_layout(fig, title, xaxis_title, yaxis_title, height)


def plot_histogram(
    df: pd.DataFrame,
    x_col: str,
    nbins: int = 30,
    color_col: str | None = None,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "Frekuensi",
    height: int = 370,
) -> go.Figure:
    """Membuat histogram distribusi variabel numerik."""
    fig = px.histogram(
        df,
        x=x_col,
        nbins=nbins,
        color=color_col,
        color_discrete_sequence=MDIS_COLOR_SEQUENCE,
        opacity=0.85,
    )
    return apply_mdis_layout(fig, title, xaxis_title, yaxis_title, height)


def plot_box_plot(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 370,
) -> go.Figure:
    """Membuat box plot untuk melihat median, sebaran kuartil, dan pencilan."""
    fig = px.box(
        df,
        x=x_col,
        y=y_col,
        color=color_col or x_col,
        color_discrete_sequence=MDIS_COLOR_SEQUENCE,
    )
    fig.update_layout(showlegend=False)
    return apply_mdis_layout(fig, title, xaxis_title, yaxis_title, height)


def plot_scatter(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    color_col: str | None = None,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 380,
) -> go.Figure:
    """Membuat scatter plot untuk menganalisis hubungan dua variabel numerik."""
    fig = px.scatter(
        df,
        x=x_col,
        y=y_col,
        color=color_col,
        opacity=0.65,
        color_discrete_sequence=MDIS_COLOR_SEQUENCE,
    )
    return apply_mdis_layout(fig, title, xaxis_title, yaxis_title, height)


def plot_treemap(
    df: pd.DataFrame,
    path_cols: list[str],
    values_col: str,
    title: str = "",
    height: int = 380,
) -> go.Figure:
    """Membuat treemap untuk komposisi kontribusi kategori atau biaya."""
    fig = px.treemap(
        df,
        path=path_cols,
        values=values_col,
        color=values_col,
        color_continuous_scale=["#CBD5E1", "#0284C7", "#0B192C"],
    )
    fig.update_traces(textinfo="label+value+percent root")
    return apply_mdis_layout(fig, title, height=height)


def plot_gauge(
    value: float,
    title: str,
    max_val: float = 100.0,
    target_val: float = 85.0,
    suffix: str = "%",
    height: int = 290,
) -> go.Figure:
    """Membuat gauge chart pencapaian target atau ketersediaan."""
    bar_color = (
        MDIS_PALETTE["green"]
        if value >= target_val
        else (MDIS_PALETTE["yellow"] if value >= target_val * 0.8 else MDIS_PALETTE["red"])
    )
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(value, 1),
            number={"suffix": suffix, "font": {"size": 28, "color": MDIS_PALETTE["navy"]}},
            delta={"reference": target_val, "suffix": suffix},
            title={"text": title, "font": {"size": 14, "color": MDIS_PALETTE["navy"]}},
            gauge={
                "axis": {"range": [0, max_val]},
                "bar": {"color": bar_color},
                "bgcolor": "#F1F5F9",
                "steps": [
                    {"range": [0, target_val * 0.8], "color": "#FEE2E2"},
                    {"range": [target_val * 0.8, target_val], "color": "#FEF3C7"},
                    {"range": [target_val, max_val], "color": "#DCFCE7"},
                ],
                "threshold": {"line": {"color": MDIS_PALETTE["navy"], "width": 3}, "value": target_val},
            },
        )
    )
    fig.update_layout(height=height, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="#FFFFFF")
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame,
    cols: list[str],
    title: str = "Matriks Korelasi Variabel Numerik",
    height: int = 380,
) -> go.Figure:
    """Membuat heatmap korelasi Pearson antarvariabel numerik."""
    corr = df[cols].corr(numeric_only=True).round(2)
    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.index.tolist(),
            zmin=-1,
            zmax=1,
            colorscale=[[0, "#DC2626"], [0.5, "#F8FAFC"], [1, "#0B192C"]],
            text=corr.values,
            texttemplate="%{text:.2f}",
        )
    )
    return apply_mdis_layout(fig, title, height=height)
