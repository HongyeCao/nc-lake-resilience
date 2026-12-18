#!/usr/bin/env python3
"""
Stage 5.5 Supplementary Atlas — Part 1 (Figs. S01–S08).
Generates 8 independent publication-grade Supplementary Figures (183 mm width, PDF + 300 DPI PNG)
with strict PyMuPDF bbox audit.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize, TwoSlopeNorm
import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(".")
sys.path.insert(0, str(ROOT))

from src.stage5_5_carto_utils import (
    DOUBLE_COL_IN,
    PALETTE,
    add_tag,
    apply_nature_carto_style,
    audit_pdf_figure,
    make_div_cmap,
    make_seq_blue_cmap,
    make_seq_green_cmap,
    make_seq_warm_cmap,
    plot_dual_layer_lakes,
    save_pub_figure,
    setup_global_map_ax,
    style_ax,
)

DATA_PROC = ROOT / "data_proc"
CACHE_DIR = DATA_PROC / "stage5_5_cache"
OUTPUTS = ROOT / "outputs"
SI_DIR = OUTPUTS / "figures" / "supplementary"
SI_DIR.mkdir(parents=True, exist_ok=True)


def load_json(p: Path) -> dict[str, Any]:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# FIG S01: Enlarged Physical-Biogeochemical Mechanism & Causal Pipeline Schematic
# =============================================================================
def build_s01(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.20), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.15, 0.90], hspace=0.16, left=0.03, right=0.97, top=0.94, bottom=0.04)

    # Top panel: 3 physical pathways
    ax1 = fig.add_subplot(gs[0])
    ax1.set_xlim(0, 100); ax1.set_ylim(0, 100); ax1.axis("off")
    add_tag(ax1, "a", dx=0.0, dy=1.01)
    ax1.text(2.8, 100.5, "Physical–biogeochemical mechanisms of post-storm water clarity trajectories", fontsize=7.6, fontweight="bold", color=PALETTE["slate_dark"], va="bottom")

    rows = [
        (68, PALETTE["isolated"], "#EDF3F9", "Isolated\nrainstorm", ["Brief runoff &\nsediment pulse\n(days 1–15)", "Rapid particle\nsettling\n(days 16–45)", "Baseline clarity\nrapidly restored"]),
        (36, PALETTE["compound"], "#FBF0EE", "Warm / disturbed\ncompound shock", ["Antecedent heat\n+ stratification\n(−14 to −1 d)", "Storm nutrient &\nsediment loading\n(days 1–15)", "Secondary algal\nbloom relay\n(days 16–45 lag)"]),
        (4,  PALETTE["cold"],     "#ECF5F4", "Cold / alpine\nnatural lake", ["Energy-limited\noligotrophic\nbasin", "Warm meltwater\n& runoff\ndilution", "Buffered or\nclearer post-storm\nstate"]),
    ]
    bxs = [25.5, 51.0, 76.5]; bw = 22.0; rh = 27.0
    for y0, col, fl, tag, nodes in rows:
        yc = y0 + rh / 2
        ax1.add_patch(mpatches.FancyBboxPatch((0.5, y0 + 2), 21.5, rh - 4, boxstyle="round,pad=0.5,rounding_size=2.0", facecolor=col, edgecolor="none"))
        ax1.text(11.25, yc, tag, ha="center", va="center", fontsize=6.0, fontweight="bold", color="white")
        ax1.annotate("", xy=(bxs[0] - 0.5, yc), xytext=(22.4, yc), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", color=col, lw=0.95))
        for i, (bx, txt) in enumerate(zip(bxs, nodes)):
            ax1.add_patch(mpatches.FancyBboxPatch((bx, y0 + 1.5), bw, rh - 3, boxstyle="round,pad=0.4,rounding_size=1.8", facecolor=fl, edgecolor=col, lw=0.8))
            ax1.text(bx + bw / 2, yc, txt, ha="center", va="center", fontsize=5.8, color=PALETTE["slate_dark"])
            if i < 2:
                ax1.annotate("", xy=(bxs[i + 1] - 0.5, yc), xytext=(bx + bw + 0.5, yc), arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", color=col, lw=0.95))

    # Bottom panel: 5-stage causal & CMIP6 pipeline
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 100); ax2.set_ylim(0, 100); ax2.axis("off")
    add_tag(ax2, "b", dx=0.0, dy=1.01)
    ax2.text(2.8, 100.5, "End-to-end causal identification, survival modeling and CMIP6 attribution workflow", fontsize=7.6, fontweight="bold", color=PALETTE["slate_dark"], va="bottom")

    stages = [
        ("Stage 0–1\nData & Calibration", "3,559 pure-water lakes\n1.68M MODIS obs\n26,498 AquaSat CV\n338 GLORIA non-NA", PALETTE["navy"]),
        ("Stage 2\nWithin-Lake 1:1", "18,258 matched pairs\n3,444 paired lakes\nCore |SMD| < 0.01\nLag |Δt̄| = 0.031 d", PALETTE["isolated"]),
        ("Stage 3A–3B\nTWFE & Thresholds", "Pure-visible zero-NIR\nNear-year ≤3 yr & DID\n" + r"$T_{\mathrm{warm}}$" + "* = 14.75 °C\n1,000-boot & AFT", PALETTE["compound"]),
        ("Stage 4\nCMIP6 & Synergy", "10 NEX-GDDP GCMs\n631 HC flipped lakes\n13.6× lag surge\nR1/R2 + Mitigation", PALETTE["natveg"]),
    ]
    sw = 22.0; sxs = [1.0, 26.2, 51.4, 76.6]
    for i, (st_t, st_b, col) in enumerate(stages):
        bx = sxs[i]
        ax2.add_patch(mpatches.FancyBboxPatch((bx, 58), sw, 30, boxstyle="round,pad=0.4,rounding_size=2.0", facecolor=col, edgecolor="none"))
        ax2.text(bx + sw / 2, 73, st_t, ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")
        ax2.add_patch(mpatches.FancyBboxPatch((bx, 8), sw, 48, boxstyle="round,pad=0.4,rounding_size=2.0", facecolor="#F8F9FA", edgecolor=col, lw=0.75))
        ax2.text(bx + sw / 2, 32, st_b, ha="center", va="center", fontsize=5.7, color=PALETTE["slate_dark"], linespacing=1.32)
        if i < 3:
            ax2.annotate("", xy=(sxs[i + 1] - 0.5, 50), xytext=(bx + sw + 0.5, 50), arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.35", color=PALETTE["slate_mid"], lw=1.1))

    pdf_p, png_p = SI_DIR / "Fig_S01_mechanism_pipeline_schematic.pdf", SI_DIR / "Fig_S01_mechanism_pipeline_schematic.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S02: Global 3,559 Study Lakes Geography (Koppen Map + Depth & NatVeg Profiles)
# =============================================================================
def build_s02(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.20), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[2.05, 1.0], hspace=0.28, left=0.075, right=0.965, top=0.955, bottom=0.080)

    hs = pl.read_parquet(DATA_PROC / "stage4_plot_ready_lake_hotspots.parquet").to_pandas()
    k_cols = {"A_Tropical": "#C85A53", "B_Arid": "#D99B26", "C_Temperate": "#CC8E51", "D_Continental": "#4E79A7", "E_Polar_Alpine": "#5B9E9B"}
    k_lbls = {"A_Tropical": "Tropical (A, n=557)", "B_Arid": "Arid (B, n=286)", "C_Temperate": "Temperate (C, n=503)", "D_Continental": "Continental (D, n=1,443)", "E_Polar_Alpine": "Polar/Alpine (E, n=770)"}

    ax_m = fig.add_subplot(gs[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.04, dy=1.01)
    handles = []
    for k in ["D_Continental", "E_Polar_Alpine", "A_Tropical", "C_Temperate", "B_Arid"]:
        sub = hs[hs["koppen_major"] == k]
        ax_m.scatter(sub["core_lon"], sub["core_lat"], c=k_cols[k], s=6.2, alpha=0.85, edgecolors="white", linewidths=0.22, transform=ccrs.PlateCarree(), zorder=4.5)
        handles.append(plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=k_cols[k], ms=4.5, label=k_lbls[k]))
    ax_m.set_title("Global stratified pure-water-core study lakes (n = 3,559) by Köppen–Geiger climate zone", fontsize=7.4, pad=3.5)
    ax_m.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.50, -0.02), ncol=3, fontsize=5.6, columnspacing=1.0)

    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.30)
    cont_ord = ["North America", "Asia", "Europe", "South America", "Africa", "Oceania"]
    short_c = ["N. Amer.", "Asia", "Europe", "S. Amer.", "Africa", "Oceania"]

    ax_b1 = fig.add_subplot(gs_b[0])
    style_ax(ax_b1, grid_axis="y")
    add_tag(ax_b1, "b", dx=-0.16, dy=1.04)
    data_d = [np.log10(np.clip(hs[hs["Continent"] == c]["Depth_avg"].dropna(), 0.2, 300)) for c in cont_ord]
    vp1 = ax_b1.violinplot(data_d, positions=np.arange(6), widths=0.65, showmedians=True, showextrema=False)
    for b in vp1["bodies"]:
        b.set_facecolor(PALETTE["isolated"]); b.set_alpha(0.45); b.set_edgecolor(PALETTE["navy"]); b.set_linewidth(0.7)
    vp1["cmedians"].set_color(PALETTE["navy"]); vp1["cmedians"].set_linewidth(1.3)
    ax_b1.set_xticks(np.arange(6)); ax_b1.set_xticklabels(short_c, fontsize=5.8)
    ax_b1.set_yticks([np.log10(1), np.log10(3), np.log10(10), np.log10(30), np.log10(100)])
    ax_b1.set_yticklabels(["1", "3", "10", "30", "100"])
    ax_b1.set_ylabel("Mean lake depth (m)")
    ax_b1.set_title("Lake depth distribution by continent", fontsize=7.0)

    ax_b2 = fig.add_subplot(gs_b[1])
    style_ax(ax_b2, grid_axis="y")
    add_tag(ax_b2, "c", dx=-0.16, dy=1.04)
    data_v = [hs[hs["Continent"] == c]["ws_nat_veg_frac"].dropna() * 100.0 for c in cont_ord]
    vp2 = ax_b2.violinplot(data_v, positions=np.arange(6), widths=0.65, showmedians=True, showextrema=False)
    for b in vp2["bodies"]:
        b.set_facecolor(PALETTE["natveg"]); b.set_alpha(0.45); b.set_edgecolor("#2D5F27"); b.set_linewidth(0.7)
    vp2["cmedians"].set_color("#2D5F27"); vp2["cmedians"].set_linewidth(1.3)
    ax_b2.set_xticks(np.arange(6)); ax_b2.set_xticklabels(short_c, fontsize=5.8)
    ax_b2.set_ylim(0, 105)
    ax_b2.set_ylabel("Upstream natural vegetation (%)")
    ax_b2.set_title("LakeATLAS natural buffer by continent", fontsize=7.0)

    pdf_p, png_p = SI_DIR / "Fig_S02_global_study_lakes_geography.pdf", SI_DIR / "Fig_S02_global_study_lakes_geography.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S03: In-Situ Stations Map (AquaSat + GLORIA) & Optical Cross-Calibration
# =============================================================================
def build_s03(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.20), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.85, 1.15], hspace=0.28, left=0.085, right=0.965, top=0.955, bottom=0.080)

    ax_m = fig.add_subplot(gs[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.05, dy=1.01)

    aq_st = pl.read_parquet(CACHE_DIR / "fig3_aquasat_stations.parquet").to_pandas()
    gl_st = pl.read_parquet(CACHE_DIR / "fig3_gloria_stations.parquet").to_pandas()
    ax_m.scatter(aq_st["lon"], aq_st["lat"], c=PALETTE["isolated"], s=10.0, alpha=0.85, edgecolors="white", linewidths=0.25, transform=ccrs.PlateCarree(), zorder=4.5, label="AquaSat in-situ lakes (n=791; 156 calib.)")
    ax_m.scatter(gl_st["lon"], gl_st["lat"], c=PALETTE["coral_deep"], s=24.0, marker="D", alpha=0.95, edgecolors="white", linewidths=0.35, transform=ccrs.PlateCarree(), zorder=5.5, label="Non-NA GLORIA independent validation (n=87)")
    ax_m.set_title("Global distribution of in-situ Secchi depth calibration and validation lakes", fontsize=7.4, pad=3.5)
    ax_m.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=5.7, frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92)

    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.32)
    ticks_m = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]; ticks_l = [np.log10(v) for v in ticks_m]

    ax_b1 = fig.add_subplot(gs_b[0])
    style_ax(ax_b1, grid_axis="both")
    add_tag(ax_b1, "b", dx=-0.17, dy=1.04)
    aq = pl.read_parquet(DATA_PROC / "stage5_aquasat_oof_vis.parquet").to_pandas()
    hb = ax_b1.hexbin(np.log10(np.clip(aq["secchi_m"], 0.05, 35)), np.log10(np.clip(aq["zsd_vis_m"], 0.05, 35)), gridsize=34, cmap=make_seq_blue_cmap(), mincnt=1, norm=LogNorm(1, 500), linewidths=0.05, zorder=2)
    ax_b1.plot([-1, 1.3], [-1, 1.3], color=PALETTE["compound"], lw=1.0, ls="--", zorder=4)
    cv_m = ss["stage3b_formal_modeling"]["module1_visible_calibration"]["primary_visible_model"]["aquasat_5fold_lake_grouped_cv_pm2d"]
    ax_b1.text(0.04, 0.94, f"n = {cv_m['n_pairs']:,} pairs (156 lakes)\nR² (log) = {cv_m['r2_log_zsd']:.3f}; ρ = {cv_m['spearman_rho']:.3f}", transform=ax_b1.transAxes, fontsize=5.7, va="top", bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PALETTE["grid"], lw=0.55))
    ax_b1.set_xticks(ticks_l); ax_b1.set_xticklabels([str(v) for v in ticks_m])
    ax_b1.set_yticks(ticks_l); ax_b1.set_yticklabels([str(v) for v in ticks_m])
    ax_b1.set_xlim(np.log10(0.15), np.log10(18)); ax_b1.set_ylim(np.log10(0.15), np.log10(18))
    ax_b1.set_xlabel("In-situ Secchi depth (m)"); ax_b1.set_ylabel("MODIS visible Secchi (m)")
    ax_b1.set_title("AquaSat 5-fold lake-grouped CV", fontsize=7.0)

    ax_b2 = fig.add_subplot(gs_b[1])
    style_ax(ax_b2, grid_axis="both")
    add_tag(ax_b2, "c", dx=-0.17, dy=1.04)
    cal = pl.read_parquet(DATA_PROC / "stage1_calibration_matchups.parquet").filter(pl.col("dataset") == "GLORIA_non_NA").to_pandas()
    c_cols = {"Europe": "#5B9E9B", "Oceania": "#7E5F82", "Asia": "#C85A53", "Africa": "#D99B26", "South America": "#59A14F"}
    for c_n, col in c_cols.items():
        sub = cal[cal["hl_continent"] == c_n]
        if len(sub) > 0:
            ax_b2.scatter(np.log10(np.clip(sub["secchi_m"], 0.05, 35)), np.log10(np.clip(sub["zsd_sat_m"], 0.05, 35)), c=col, s=14, alpha=0.82, edgecolors="white", linewidths=0.28, label=f"{c_n} ({len(sub)})", zorder=3)
    ax_b2.plot([-1, 1.3], [-1, 1.3], color=PALETTE["compound"], lw=1.0, ls="--", zorder=4)
    gl_m = ss["stage1_global_calibration_and_mechanism"]["calibration"]["gloria_non_north_america_independent_validation_pm4d"]
    ax_b2.text(0.04, 0.94, f"n = {gl_m['n_pairs']} pairs (87 lakes)\nR² (log) = {gl_m['r2_log_zsd']:.3f}; ρ = {gl_m['spearman_rho']:.3f}", transform=ax_b2.transAxes, fontsize=5.7, va="top", bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PALETTE["grid"], lw=0.55))
    ax_b2.set_xticks(ticks_l); ax_b2.set_xticklabels([str(v) for v in ticks_m])
    ax_b2.set_yticks(ticks_l); ax_b2.set_yticklabels([str(v) for v in ticks_m])
    ax_b2.set_xlim(np.log10(0.10), np.log10(18)); ax_b2.set_ylim(np.log10(0.10), np.log10(18))
    ax_b2.set_xlabel("In-situ GLORIA Secchi depth (m)"); ax_b2.set_ylabel("MODIS calibrated Secchi (m)")
    ax_b2.set_title("Independent non-NA GLORIA validation", fontsize=7.0)
    ax_b2.legend(loc="lower right", fontsize=5.3)

    pdf_p, png_p = SI_DIR / "Fig_S03_insitu_stations_cross_calibration.pdf", SI_DIR / "Fig_S03_insitu_stations_cross_calibration.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S04: 791 Paired In-Situ Lakes Continuous Impulse-Response Ribbons (Secchi, Chl-a, TSS)
# =============================================================================
def build_s04(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.40), dpi=300)
    gs = gridspec.GridSpec(3, 1, figure=fig, hspace=0.40, left=0.105, right=0.965, top=0.945, bottom=0.090)

    tr = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_trajectories.parquet").filter(
        pl.col("source") == "InSitu_AquaSat_Stage0_TWFE"
    ).to_pandas()

    specs = [
        ("a", "insitu_delta_zsd_star", "Secchi clarity\n(Cmp − Iso)", PALETTE["compound"], (-0.068, 0.024), "Lag (16–45 d) = −0.0294 (P = 1.5 × 10⁻⁹, n = 791 lakes)"),
        ("b", "insitu_log_chla_anom", "ln(Chl-a)\n(Cmp − Iso)", PALETTE["natveg"], (-0.065, 0.175), "Lag (16–45 d) = +0.0850 (+8.9%, P = 2.3 × 10⁻⁹, n = 616 lakes)"),
        ("c", "insitu_log_tss_anom", "ln(TSS)\n(Cmp − Iso)", PALETTE["ochre"], (-0.19, 0.25), "Lag (16–45 d) = +0.0504 (n.s., P = 0.24, n = 152 lakes)"),
    ]
    for i, (tag, ch, ylbl, col, ylims, note) in enumerate(specs):
        ax = fig.add_subplot(gs[i])
        style_ax(ax, grid_axis="y")
        add_tag(ax, tag, dx=-0.10, dy=1.04)
        sub = tr[tr["channel"] == ch].sort_values("day_mid")
        ax.axvspan(1, 15, color="#F2EAE4", alpha=0.65, zorder=0)
        ax.axvspan(16, 45, color="#F7E4E1", alpha=0.55, zorder=0)
        ax.axvline(0, color=PALETTE["slate_mid"], lw=0.7, ls="--", zorder=1)
        ax.axhline(0, color=PALETTE["slate_dark"], lw=0.7, ls=":", zorder=1)
        ax.fill_between(sub["day_mid"], sub["ci_lo"], sub["ci_hi"], color=col, alpha=0.22, zorder=2)
        ax.plot(sub["day_mid"], sub["coef"], color=col, lw=1.45, marker="o", ms=3.5, markeredgecolor="white", markeredgewidth=0.45, zorder=4)
        ax.text(0.98, 0.90, note, transform=ax.transAxes, ha="right", va="top", fontsize=5.8, color=PALETTE["slate_dark"], bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PALETTE["grid"], lw=0.55))
        ax.set_xlim(-11, 45.5); ax.set_ylim(*ylims)
        ax.set_xticks([-7.5, 0, 10, 20, 30, 40]); ax.set_xticklabels(["Pre", "0", "10", "20", "30", "40"])
        ax.set_ylabel(ylbl, fontsize=6.4)
        if i == 2:
            ax.set_xlabel("Days relative to storm end")

    pdf_p, png_p = SI_DIR / "Fig_S04_insitu_chla_tss_clarity_ribbons.pdf", SI_DIR / "Fig_S04_insitu_chla_tss_clarity_ribbons.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S05: Polar Rose Seasonal Phase Diagrams (NH, Tropical, SH)
# =============================================================================
def build_s05(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 3.35), dpi=300)
    gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.34, left=0.055, right=0.955, top=0.84, bottom=0.13)

    ph = pl.read_parquet(CACHE_DIR / "figs05_seasonal_phase.parquet").to_pandas()
    months_lbl = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    width = 2 * np.pi / 12.0 * 0.82

    panels = [
        ("a", "NH_Extratropical", "Northern Hemisphere (≥23.5°N)"),
        ("b", "Tropical_Band", "Tropical Belt (23.5°S–23.5°N)"),
        ("c", "SH_Extratropical", "Southern Hemisphere (≤23.5°S)"),
    ]
    for i, (tag, bkey, title) in enumerate(panels):
        ax = fig.add_subplot(gs[i], projection="polar")
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        sub = ph[ph["hemisphere_band"] == bkey].set_index("month").reindex(range(1, 13)).fillna(0)
        p_cmp = 100.0 * sub["n_compound"].to_numpy() / max(sub["n_compound"].sum(), 1)
        p_iso = 100.0 * sub["n_isolated"].to_numpy() / max(sub["n_isolated"].sum(), 1)

        ax.bar(theta, p_iso, width=width, color=PALETTE["isolated"], alpha=0.45, edgecolor=PALETTE["isolated"], lw=0.7, label="Isolated storms" if i == 0 else None, zorder=2)
        ax.bar(theta, p_cmp, width=width * 0.62, color=PALETTE["compound"], alpha=0.82, edgecolor="white", lw=0.4, label="Compound HW–storms" if i == 0 else None, zorder=3)
        ax.set_xticks(theta)
        ax.set_xticklabels(months_lbl, fontsize=5.6)
        ax.tick_params(axis="x", pad=2.0)
        ax.tick_params(axis="y", labelsize=5.0)
        ax.set_rlabel_position(135)
        ax.grid(color=PALETTE["grid"], lw=0.5)
        ax.set_title(title, fontsize=6.9, pad=12.0)
        ax.text(-0.14, 1.10, tag, transform=ax.transAxes, fontsize=9.0, fontweight="bold", color="#111111")

    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=6.2, bbox_to_anchor=(0.50, 0.01))

    pdf_p, png_p = SI_DIR / "Fig_S05_polar_seasonal_phase_roses.pdf", SI_DIR / "Fig_S05_polar_seasonal_phase_roses.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S06: Antecedent 14-Day Drought Deficit Global Map & Dry-Day Anomaly
# =============================================================================
def build_s06(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.00), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[2.15, 0.95], hspace=0.26, left=0.075, right=0.965, top=0.955, bottom=0.080)

    df6 = pl.read_parquet(CACHE_DIR / "figs06_antecedent_drought_map.parquet").to_pandas()
    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.0, 0.050], hspace=0.04)
    ax_m = fig.add_subplot(gs_m[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.04, dy=1.01)

    cmap_d = LinearSegmentedColormap.from_list("drought_div", ["#8A4518", "#D18D4E", "#F5F2EC", "#7FAEC2", "#2C5E7B"], N=256)
    norm_d = TwoSlopeNorm(vmin=-35.0, vcenter=0.0, vmax=20.0)
    sc = plot_dual_layer_lakes(
        ax_m, df6["core_lon"].to_numpy(), df6["core_lat"].to_numpy(),
        np.clip(df6["mean_d_p14_mm"].to_numpy(), -35.0, 20.0),
        cmap=cmap_d, norm=norm_d, grid_res=2.5, bg_alpha=0.44, s_min=4.8, s_max=14.0, halo_lw=0.25,
    )
    ax_m.set_title("Global antecedent 14-day rainfall deficit before compound vs. isolated storms (3,444 lakes)", fontsize=7.3, pad=3.5)

    cax = fig.add_subplot(gs_m[1])
    pc = cax.get_position()
    cax.set_position([pc.x0 + pc.width * 0.18, pc.y0, pc.width * 0.64, pc.height])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-35, -20, -10, 0, 10, 20])
    cb.ax.tick_params(labelsize=5.8, length=2.0)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Antecedent 14-day rainfall difference, Compound − Isolated (mm)", fontsize=6.2, labelpad=1.6)

    # Bottom: Antecedent dry-day increase by Koppen zone
    ax_b = fig.add_subplot(gs[1])
    style_ax(ax_b, grid_axis="y")
    add_tag(ax_b, "b", dx=-0.08, dy=1.05)
    k_ord = ["A_Tropical", "B_Arid", "C_Temperate", "D_Continental", "E_Polar_Alpine"]
    k_lbl = ["Tropical (A)", "Arid (B)", "Temperate (C)", "Continental (D)", "Polar/Alpine (E)"]
    data_dry = [df6[df6["koppen_major"] == k]["mean_d_dry14_days"].dropna().to_numpy() for k in k_ord]
    bp = ax_b.boxplot(data_dry, positions=np.arange(5), widths=0.45, showfliers=False, patch_artist=True, medianprops=dict(color="#111111", lw=1.2))
    for patch, col in zip(bp["boxes"], ["#C85A53", "#D99B26", "#CC8E51", "#4E79A7", "#5B9E9B"]):
        patch.set_facecolor(col); patch.set_alpha(0.65); patch.set_edgecolor("#2F353B"); patch.set_linewidth(0.7)
    ax_b.axhline(0, color=PALETTE["slate_dark"], lw=0.75, ls="--")
    ax_b.set_xticks(np.arange(5)); ax_b.set_xticklabels(k_lbl, fontsize=6.4)
    ax_b.set_ylabel("Extra antecedent dry days\n(Compound − Isolated, d)")
    ax_b.set_title("Pre-storm drought co-occurrence across climate zones (controlled in TWFE models)", fontsize=7.1, pad=3.0)

    pdf_p, png_p = SI_DIR / "Fig_S06_antecedent_drought_deficit_map.pdf", SI_DIR / "Fig_S06_antecedent_drought_deficit_map.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S07: Matching Balance Love Plot & Post-Storm Acquisition Timing ECDFs
# =============================================================================
def build_s07(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 4.95), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.32, hspace=0.42, left=0.165, right=0.965, top=0.94, bottom=0.10)

    s2 = ss["stage2_matching_and_sampling_audit"]
    smd_pre = s2["covariate_balance_smd"]["before_matching_panel_a"]
    smd_post = s2["covariate_balance_smd"]["after_1to1_matching_panel_b"]
    smd_str = s2["covariate_balance_smd"]["strict_pre_balanced_subset"]

    ax_a = fig.add_subplot(gs[:, 0])
    style_ax(ax_a, grid_axis="x")
    add_tag(ax_a, "a", dx=-0.36, dy=1.02)
    covs = [("p3d_mm", "3-day storm rain"), ("log_p3d_mm", "Log storm rain"), ("doy_ws", "Warm-season DOY"),
            ("sin_doy", "Seasonality sin(DOY)"), ("cos_doy", "Seasonality cos(DOY)"),
            ("pre_clarity_anom", "Pre-storm clarity"), ("pre_log_clarity_anom", "Pre-storm log clarity")]
    ys = np.arange(len(covs))[::-1]
    vp = [abs(float(smd_pre[c[0]]["smd"])) for c in covs]
    vm = [abs(float(smd_post[c[0]]["smd"])) for c in covs]
    vs = [abs(float(smd_str[c[0]]["smd"])) for c in covs]
    for y_i, a_v, b_v in zip(ys, vp, vm):
        ax_a.plot([b_v, a_v], [y_i, y_i], color=PALETTE["slate_light"], lw=0.85, zorder=2)
    ax_a.scatter(vp, ys, s=34, facecolors="white", edgecolors=PALETTE["isolated"], linewidths=1.1, label="Unmatched (Panel A)", zorder=4)
    ax_a.scatter(vm, ys, s=34, color=PALETTE["compound"], edgecolors="white", linewidths=0.4, label="1:1 Matched (18,258)", zorder=5)
    ax_a.scatter(vs, ys, s=26, marker="^", color=PALETTE["natveg"], edgecolors="white", linewidths=0.35, label="Strict pre-bal. (5,560)", zorder=5)
    ax_a.axvline(0.05, color=PALETTE["amber"], lw=0.85, ls="--"); ax_a.axvline(0.01, color=PALETTE["natveg"], lw=0.85, ls=":")
    ax_a.set_yticks(ys); ax_a.set_yticklabels([c[1] for c in covs], fontsize=6.3)
    ax_a.set_xlim(-0.005, 0.13); ax_a.set_xlabel("Absolute standardized mean difference (|SMD|)")
    ax_a.set_title("Within-lake 1:1 matching balance", fontsize=7.3)
    ax_a.legend(loc="lower right", fontsize=5.6)

    pb_t = pl.read_parquet(DATA_PROC / "stage2_matched_pairs.parquet").select(["mean_t_shock_c", "mean_t_shock_i", "mean_t_lag_c", "mean_t_lag_i"]).to_pandas()
    for idx_e, (tag, c_col, i_col, title, rng_x, dt_txt) in enumerate([
        ("b", "mean_t_shock_c", "mean_t_shock_i", "Shock (1–15 d) acquisition ECDF", (1, 15.5), "Δt̄ = +0.015 d (SMD = +0.005)"),
        ("c", "mean_t_lag_c", "mean_t_lag_i", "Lag (16–45 d) acquisition ECDF", (16, 45.5), "Δt̄ = +0.031 d (SMD = +0.007)"),
    ]):
        ax_e = fig.add_subplot(gs[idx_e, 1])
        style_ax(ax_e, grid_axis="both")
        add_tag(ax_e, tag, dx=-0.20, dy=1.04)
        xc = np.sort(pb_t[c_col].dropna().to_numpy()); yc = np.linspace(0, 1, len(xc))
        xi = np.sort(pb_t[i_col].dropna().to_numpy()); yi = np.linspace(0, 1, len(xi))
        ax_e.plot(xi[::15], yi[::15], color=PALETTE["isolated"], lw=1.4, label="Isolated storms")
        ax_e.plot(xc[::15], yc[::15], color=PALETTE["compound"], lw=1.25, ls="--", label="Compound storms")
        ax_e.text(0.04, 0.90, dt_txt, transform=ax_e.transAxes, fontsize=5.7, va="top", bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["grid"], lw=0.55))
        ax_e.set_xlim(*rng_x); ax_e.set_ylim(0, 1.04)
        ax_e.set_xlabel("Exact MODIS acquisition day (d)"); ax_e.set_ylabel("ECDF")
        ax_e.set_title(title, fontsize=7.0)
        if idx_e == 0:
            ax_e.legend(loc="lower right", fontsize=5.6)

    pdf_p, png_p = SI_DIR / "Fig_S07_matching_balance_ecdf_timing.pdf", SI_DIR / "Fig_S07_matching_balance_ecdf_timing.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S08: Optical Ablation & NIR Pseudo-Hedging Spatial Difference Map
# =============================================================================
def build_s08(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.25), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[2.0, 1.05], hspace=0.28, left=0.085, right=0.965, top=0.955, bottom=0.085)

    lk_df = pl.read_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet").to_pandas()
    lk_df["nir_hedge_diff"] = lk_df["mean_d_lag_sat_raw"] - lk_df["mean_d_lag_vis_raw"]

    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.0, 0.052], hspace=0.04)
    ax_m = fig.add_subplot(gs_m[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.05, dy=1.01)

    cmap_n = LinearSegmentedColormap.from_list("nir_div", ["#406E96", "#A4C2D8", "#F5F3EF", "#C5A8C7", "#6B3A70"], N=256)
    norm_n = TwoSlopeNorm(vmin=-0.06, vcenter=0.0, vmax=0.06)
    sc = plot_dual_layer_lakes(
        ax_m, lk_df["core_lon"].to_numpy(), lk_df["core_lat"].to_numpy(),
        np.clip(lk_df["nir_hedge_diff"].to_numpy(), -0.06, 0.06),
        cmap=cmap_n, norm=norm_n, grid_res=2.5, bg_alpha=0.42, s_min=4.8, s_max=13.5, halo_lw=0.25,
    )
    ax_m.set_title("Spatial footprint of NIR positive pseudo-hedging (Full-band − Pure-visible lag clarity)", fontsize=7.3, pad=3.5)

    cax = fig.add_subplot(gs_m[1])
    pc = cax.get_position()
    cax.set_position([pc.x0 + pc.width * 0.18, pc.y0, pc.width * 0.64, pc.height])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-0.06, -0.03, 0.0, 0.03, 0.06])
    cb.ax.tick_params(labelsize=5.8, length=2.0)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Full-band minus Visible lag response (positive = NIR upward bias)", fontsize=6.1, labelpad=1.6)

    # Bottom: Optical channel weights & Lag variance decomposition (dot/lollipop, clean zero-bar or sleek paired dots)
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.32)
    s3b = ss["stage3b_formal_modeling"]
    chs = ["R_red", "red_blue_ratio", "nd_nir_red", "green_peak_height", "green_red_ratio"]
    chz = ["z_R_red", "z_red_blue_ratio", "z_nd_nir_red", "z_green_peak_height", "z_green_red_ratio"]
    clbl = ["Red\nrefl.", "Red/Blue", "NIR–Red", "Green\npeak", "Green/Red"]

    for idx_p, (tag, title, vis_d, sat_d, keys, ylbl) in enumerate([
        ("b", "Clarity index channel weights", s3b["module1_visible_calibration"]["physical_optical_channel_check"]["zsd_vis_m_log"]["std_betas"],
         s3b["module1_visible_calibration"]["physical_optical_channel_check"]["zsd_sat_m_log"]["std_betas"], chs, "Standardized β on ln(Secchi)"),
        ("c", "Lag (16–45 d) variance decomposition", s3b["module2_causal_twfe_did"]["panel_b_lag_optical_variance_decomposition"]["vis"]["std_betas"],
         s3b["module2_causal_twfe_did"]["panel_b_lag_optical_variance_decomposition"]["sat"]["std_betas"], chz, "Standardized β on lag clarity"),
    ]):
        ax = fig.add_subplot(gs_b[idx_p])
        style_ax(ax, grid_axis="y")
        add_tag(ax, tag, dx=-0.18, dy=1.04)
        x = np.arange(5)
        vv = [float(vis_d[k]) for k in keys]; sv = [float(sat_d[k]) for k in keys]
        for i in range(5):
            ax.plot([x[i], x[i]], [vv[i], sv[i]], color=PALETTE["slate_light"], lw=1.0, zorder=2)
        ax.scatter(x, vv, s=36, color=PALETTE["compound"], edgecolors="white", linewidths=0.45, zorder=4, label="Pure visible (zero NIR)")
        ax.scatter(x, sv, s=36, marker="s", facecolors="white", edgecolors=PALETTE["plum"], linewidths=1.1, zorder=4, label="Full-band (with NIR)")
        ax.axhline(0, color=PALETTE["slate_dark"], lw=0.7, ls="--")
        ax.set_xticks(x); ax.set_xticklabels(clbl, fontsize=5.8)
        ax.set_ylabel(ylbl, fontsize=6.4); ax.set_title(title, fontsize=7.0)
        ax.legend(loc="lower left" if idx_p == 1 else "upper left", fontsize=5.4)

    pdf_p, png_p = SI_DIR / "Fig_S08_optical_ablation_nir_bias_map.pdf", SI_DIR / "Fig_S08_optical_ablation_nir_bias_map.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


def main() -> None:
    t0 = time.time()
    print("=== Stage 5.5 Supplementary Atlas Part 1 (Figs. S01–S08) ===", flush=True)
    ss = load_json(OUTPUTS / "stats_summary.json")
    audits = {}
    for name, fn in [
        ("Fig_S01", build_s01), ("Fig_S02", build_s02), ("Fig_S03", build_s03), ("Fig_S04", build_s04),
        ("Fig_S05", build_s05), ("Fig_S06", build_s06), ("Fig_S07", build_s07), ("Fig_S08", build_s08),
    ]:
        t1 = time.time()
        aud = fn(ss)
        audits[name] = aud
        print(f"  [{name}] {aud['width_mm']:.1f}×{aud['height_mm']:.1f} mm | clipped={aud['clipped_words_count']} | overlaps={aud['overlapping_text_boxes_count']} | passed={aud['passed']} ({time.time()-t1:.1f}s)", flush=True)
        if not aud["passed"]:
            print(f"    DETAILS {name}: clipped={aud['clipped_words'][:4]} overlaps={aud['overlapping_text_boxes'][:4]}", flush=True)

    with open(CACHE_DIR / "audit_si_part1.json", "w", encoding="utf-8") as f:
        json.dump(audits, f, indent=2)
    print(f"=== SI Part 1 completed in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
