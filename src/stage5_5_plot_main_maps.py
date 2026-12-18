#!/usr/bin/env python3
"""
Stage 5.5: Six Map-First Nature Communications Main Figures (Figs. 1–6).

Design Architecture:
  - Exact 183 mm double-column width; adaptive heights (152–176 mm).
  - Full-width global cartographic canvas (65–72% area) on EVERY figure with Natural Earth
    50m land (#F3F2EE), ocean (#EDF3F8), rivers (#B5C7DA, 0.30 pt), coastlines (#4A5568, 0.45 pt),
    30-deg graticules, and dual-layer anti-overplotting (2.5-deg smoothed field + white-halo dots).
  - ZERO grouped bar charts; ZERO repeated auxiliary visualization types across Figs. 1–6:
      Fig 1: Global compound surge map + Hovmoller Lat×Year contour + marginal trend
      Fig 2: Global clarity response map + right-spine latitude profile + 4 regional zoom maps
      Fig 3: Global 3×3 bivariate map (Red × Green peak) + 2D phase-space orbit + Chl-a/TSS raincloud
      Fig 4: Global 14.75 °C isotherm & NatVeg/reservoir map + 2D contour surface + AFT ridgeline
      Fig 5: Global CMIP6 regime-crossing bubble map + 3-stage Sankey alluvial + Elev×Lat bubble field
      Fig 6: Global R2+Mitigation priority atlas + 1995–2100 ensemble fan + Policy synergy quadrant
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import cartopy.crs as ccrs
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
import numpy as np
import pandas as pd
import polars as pl
from scipy.ndimage import gaussian_filter
from scipy.stats import gaussian_kde, norm as sp_norm

ROOT = Path(".")
sys.path.insert(0, str(ROOT))

from src.stage5_5_carto_utils import (
    BIVARIATE_3X3,
    DOUBLE_COL_IN,
    PALETTE,
    add_tag,
    apply_nature_carto_style,
    audit_pdf_figure,
    draw_bivariate_diamond_legend,
    draw_sankey_ribbon,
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
MAIN_DIR = OUTPUTS / "figures" / "main"
MAIN_DIR.mkdir(parents=True, exist_ok=True)


def load_json(p: Path) -> dict[str, Any]:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# FIG 1: Spatiotemporal Surge of Compound Heatwave-Rainstorms (2002-2024)
# =============================================================================
def build_fig1(ss: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.25), dpi=300)

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[2.35, 1.05], hspace=0.22,
        left=0.075, right=0.965, top=0.955, bottom=0.075,
    )

    # Top: Full-width Equal-Earth Global Map + slim horizontal colorbar beneath map
    gs_map = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs[0], height_ratios=[1.0, 0.048], hspace=0.04
    )
    ax_m = fig.add_subplot(gs_map[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.04, dy=1.01)

    tdf = pl.read_parquet(CACHE_DIR / "fig1_lake_compound_trend.parquet").to_pandas()
    cmap_t = LinearSegmentedColormap.from_list(
        "trend_div", ["#35607D", "#8EB3C9", "#F5F2EC", "#E8B189", "#C85A53", "#7E1F21"], N=256
    )
    norm_t = TwoSlopeNorm(vmin=-10.0, vcenter=0.0, vmax=16.0)

    sc = plot_dual_layer_lakes(
        ax_m,
        tdf["core_lon"].to_numpy(),
        tdf["core_lat"].to_numpy(),
        np.clip(tdf["trend_pp_per_decade"].to_numpy(), -10.0, 16.0),
        cmap=cmap_t, norm=norm_t, grid_res=2.5, bg_alpha=0.45,
        s_min=5.0, s_max=15.0, halo_lw=0.28, sort_by_abs=True,
    )
    ax_m.set_title(
        "Global change in compound heatwave–rainstorm share across 3,551 lakes (2002–2024)",
        fontsize=7.7, pad=3.5,
    )

    cax = fig.add_subplot(gs_map[1])
    # Center colorbar cleanly over middle 62% width
    pos_c = cax.get_position()
    cax.set_position([pos_c.x0 + pos_c.width * 0.18, pos_c.y0, pos_c.width * 0.64, pos_c.height])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-10, -5, 0, 5, 10, 15])
    cb.ax.tick_params(labelsize=6.0, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Compound rainstorm share trend (percentage points per decade)", fontsize=6.4, labelpad=1.8)

    sd["Fig1a"] = tdf[[
        "Hylak_id", "core_lon", "core_lat", "Continent", "koppen_major",
        "n_storms_total", "share_early_pct", "share_late_pct", "trend_pp_per_decade",
    ]].copy()

    # Bottom: Hovmoller Lat x Year (left 72%) + Global Annual Marginal Trend (right 28%)
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[1], width_ratios=[2.45, 1.0], wspace=0.20
    )
    ax_h = fig.add_subplot(gs_bot[0])
    style_ax(ax_h, grid_axis="none")
    add_tag(ax_h, "b", dx=-0.10, dy=1.04)

    hov = pl.read_parquet(CACHE_DIR / "fig1_hovmoller_lat_year.parquet").to_pandas()
    lat_u = np.sort(hov["lat_bin_mid"].unique())
    yr_u = np.sort(hov["year"].unique())
    mat = hov.pivot(index="lat_bin_mid", columns="year", values="compound_share_pct").reindex(index=lat_u, columns=yr_u).to_numpy()
    mat_n = hov.pivot(index="lat_bin_mid", columns="year", values="n_storms").reindex(index=lat_u, columns=yr_u).fillna(0).to_numpy()

    # Smooth gently where storm counts exist so Hovmoller contours read cleanly without fabricating empty ocean bands
    valid_h = np.isfinite(mat) & (mat_n >= 15)
    num_h = gaussian_filter(np.where(valid_h, mat, 0.0), sigma=(0.65, 0.65))
    den_h = gaussian_filter(valid_h.astype(float), sigma=(0.65, 0.65))
    mat_sm = np.where(den_h >= 0.35, num_h / np.maximum(den_h, 1e-6), np.nan)

    cmap_h = make_seq_warm_cmap()
    cf = ax_h.contourf(
        yr_u, lat_u, np.ma.masked_invalid(mat_sm),
        levels=np.linspace(0, 22, 12), cmap=cmap_h, extend="max", zorder=2,
    )
    ax_h.contour(
        yr_u, lat_u, np.ma.masked_invalid(mat_sm),
        levels=[5, 10, 15], colors="#5E352D", linewidths=0.45, alpha=0.65, zorder=3,
    )
    ax_h.axhline(0.0, color=PALETTE["slate_mid"], lw=0.55, ls=":", zorder=3)
    ax_h.set_xlim(2002, 2024)
    ax_h.set_ylim(-52, 70)
    ax_h.set_xticks([2002, 2006, 2010, 2014, 2018, 2022])
    ax_h.set_yticks([-40, -20, 0, 20, 40, 60])
    ax_h.set_yticklabels(["40°S", "20°S", "0°", "20°N", "40°N", "60°N"])
    ax_h.set_xlabel("Year")
    ax_h.set_ylabel("Latitude")
    ax_h.set_title("Hovmöller spatiotemporal surge (latitude × year)", fontsize=7.2, pad=3.0)
    cb_h = fig.colorbar(cf, ax=ax_h, fraction=0.035, pad=0.02)
    cb_h.set_ticks([0, 6, 12, 18])
    cb_h.ax.tick_params(labelsize=5.5, length=1.8)
    cb_h.outline.set_linewidth(0.45)
    cb_h.set_label("Share (%)", fontsize=5.8, labelpad=1.5)

    sd["Fig1b"] = hov.copy()

    # Right marginal panel: Global annual compound share time series
    ax_r = fig.add_subplot(gs_bot[1])
    style_ax(ax_r, grid_axis="y")
    add_tag(ax_r, "c", dx=-0.24, dy=1.04)

    ann = pl.read_parquet(DATA_PROC / "stage5_annual_compound_share.parquet").to_pandas()
    ax_r.fill_between(ann["year"], ann["ols_ci_lo_pct"], ann["ols_ci_hi_pct"], color=PALETTE["compound"], alpha=0.18, zorder=2)
    ax_r.plot(ann["year"], ann["ols_fit_pct"], color=PALETTE["coral_deep"], lw=1.05, ls="--", zorder=3)
    ax_r.plot(
        ann["year"], ann["compound_share_pct"], color=PALETTE["compound"], lw=1.25,
        marker="o", ms=2.5, markerfacecolor="white", markeredgewidth=0.8, zorder=4,
    )
    tr_s = ss["annual_compound_share_2002_2024"]
    ax_r.text(
        0.05, 0.94,
        f"+{tr_s['ols_slope_pct_per_decade']:.2f} pp/dec\nP = 2.2 × 10⁻⁶\n{tr_s['share_2002_pct']:.1f}% → {tr_s['share_2024_pct']:.1f}%",
        transform=ax_r.transAxes, fontsize=5.6, va="top", ha="left", color=PALETTE["slate_dark"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PALETTE["grid"], lw=0.55),
    )
    ax_r.set_xlim(2001.5, 2024.5)
    ax_r.set_ylim(2.0, 16.5)
    ax_r.set_xticks([2002, 2010, 2018, 2024])
    ax_r.set_xlabel("Year")
    ax_r.set_ylabel("Global share (%)")
    ax_r.set_title("Global annual pace", fontsize=7.2, pad=3.0)

    sd["Fig1c"] = ann[["year", "n_storms", "n_compound", "compound_share_pct", "ols_fit_pct", "ols_ci_lo_pct", "ols_ci_hi_pct"]].copy()

    pdf_p = MAIN_DIR / "Fig1_spatiotemporal_compound_surge.pdf"
    png_p = MAIN_DIR / "Fig1_spatiotemporal_compound_surge.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG 2: Global Regime-Shift Cartography + Right-Spine Lat Curve + 4 Regional Zooms
# =============================================================================
def build_fig2(ss: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.75), dpi=300)

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.85, 1.0], hspace=0.25,
        left=0.045, right=0.930, top=0.955, bottom=0.055,
    )

    # Top row: Main Global Map (80%) + Seamless Right-Spine Latitudinal Profile (20%)
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs[0], width_ratios=[4.0, 1.05], wspace=0.06
    )
    gs_m = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_top[0], height_ratios=[1.0, 0.055], hspace=0.05
    )

    ax_m = fig.add_subplot(gs_m[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.02, dy=1.01)

    lk_df = pl.read_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet").to_pandas()
    cmap_div = make_div_cmap()
    norm_div = TwoSlopeNorm(vmin=-0.16, vcenter=0.0, vmax=0.16)

    sc = plot_dual_layer_lakes(
        ax_m,
        lk_df["core_lon"].to_numpy(),
        lk_df["core_lat"].to_numpy(),
        np.clip(lk_df["mean_d_lag_vis_twfe"].to_numpy(), -0.16, 0.16),
        cmap=cmap_div, norm=norm_div, grid_res=2.5, bg_alpha=0.45,
        s_min=4.8, s_max=14.5, halo_lw=0.25, sort_by_abs=True,
    )
    ax_m.set_title("Global paired lakes (n = 3,444): post-storm 16–45 d clarity response (TWFE)", fontsize=7.5, pad=3.5)

    # Draw 4 regional zoom bounding boxes on global map
    regions = [
        ("b", "Great Lakes", [-98, -72, 36, 51], PALETTE["navy"]),
        ("c", "Fennoscandia", [5, 34, 56, 70], PALETTE["isolated"]),
        ("d", "Tibetan Plateau", [76, 104, 27, 41], PALETTE["cold"]),
        ("e", "Tropical S. America", [-76, -36, -24, 9], PALETTE["coral_deep"]),
    ]
    for rtag, rtitle, ext, rcol in regions:
        x0, x1, y0, y1 = ext
        rect = mpatches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            fill=False, edgecolor=rcol, linewidth=1.05, linestyle="-",
            transform=ccrs.PlateCarree(), zorder=7,
        )
        ax_m.add_patch(rect)
        # Small corner badge on main map
        ax_m.text(
            x0 + 1.0, y1 - 1.5, rtag, transform=ccrs.PlateCarree(),
            fontsize=6.2, fontweight="bold", color="white", ha="left", va="top",
            bbox=dict(boxstyle="square,pad=0.14", facecolor=rcol, edgecolor="none"), zorder=8,
        )

    cax = fig.add_subplot(gs_m[1])
    pos_c = cax.get_position()
    cax.set_position([pos_c.x0 + pos_c.width * 0.14, pos_c.y0, pos_c.width * 0.72, pos_c.height])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-0.16, -0.08, 0.0, 0.08, 0.16])
    cb.set_ticklabels(["−0.16 (More turbid)", "−0.08", "0", "+0.08", "+0.16 (Clearer)"])
    cb.ax.tick_params(labelsize=5.8, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Lag visible clarity anomaly (Compound − Isolated)", fontsize=6.2, labelpad=1.6)

    # Right spine: Latitudinal continuous moving average curve + 95% CI
    gs_lat = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_top[1], height_ratios=[1.0, 0.055], hspace=0.05
    )
    ax_l = fig.add_subplot(gs_lat[0])
    style_ax(ax_l, grid_axis="both")
    lat_p = pl.read_parquet(CACHE_DIR / "fig2_lat_profile.parquet").to_pandas()
    ax_l.axvline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    ax_l.fill_betweenx(
        lat_p["lat_deg"], lat_p["ci95_lo"], lat_p["ci95_hi"],
        color=PALETTE["compound"], alpha=0.20, zorder=2,
    )
    # Color line segments by sign (negative terracotta, positive teal)
    mu_l = lat_p["mean_lag_vis"].to_numpy()
    la_l = lat_p["lat_deg"].to_numpy()
    ax_l.plot(np.where(mu_l <= 0, mu_l, np.nan), la_l, color=PALETTE["coral_deep"], lw=1.45, zorder=4)
    ax_l.plot(np.where(mu_l >= 0, mu_l, np.nan), la_l, color=PALETTE["cold"], lw=1.45, zorder=4)
    ax_l.set_ylim(-60, 75)
    ax_l.set_xlim(-0.085, 0.065)
    ax_l.set_xticks([-0.06, 0.0, 0.04])
    ax_l.set_yticks([-45, -15, 15, 45, 70])
    ax_l.set_yticklabels(["45°S", "15°S", "15°N", "45°N", "70°N"], fontsize=5.8)
    ax_l.yaxis.tick_right()
    ax_l.set_xlabel("Latitudinal mean", fontsize=6.2)
    ax_l.set_title("Zonal profile", fontsize=6.9, pad=3.5)

    sd["Fig2a"] = lk_df[[
        "Hylak_id", "core_lon", "core_lat", "Continent", "koppen_major",
        "lake_type_label", "n_pairs", "mean_d_lag_vis_twfe",
    ]].copy()
    sd["Fig2_zonal"] = lat_p.copy()

    # Bottom row: 4 Regional Cartographic Zoom Maps (uniform visual aspect & generous wspace)
    gs_reg = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[1], wspace=0.24)
    for idx_r, (rtag, rtitle, ext, rcol) in enumerate(regions):
        ax_r = fig.add_subplot(gs_reg[idx_r], projection=ccrs.PlateCarree())
        setup_global_map_ax(ax_r, rivers=True, graticules=False, extent=ext, scale="50m")
        ax_r.set_aspect("auto")
        for sp in ax_r.spines.values():
            sp.set_edgecolor(rcol)
            sp.set_linewidth(1.1)

        x0, x1, y0, y1 = ext
        sub = lk_df[
            (lk_df["core_lon"] >= x0 - 1) & (lk_df["core_lon"] <= x1 + 1)
            & (lk_df["core_lat"] >= y0 - 1) & (lk_df["core_lat"] <= y1 + 1)
        ].dropna(subset=["mean_d_lag_vis_twfe"]).copy()
        sub["abs_v"] = sub["mean_d_lag_vis_twfe"].abs()
        sub = sub.sort_values("abs_v", ascending=True)

        ax_r.scatter(
            sub["core_lon"].to_numpy(), sub["core_lat"].to_numpy(),
            c=np.clip(sub["mean_d_lag_vis_twfe"].to_numpy(), -0.16, 0.16),
            cmap=cmap_div, norm=norm_div,
            s=14.0, alpha=0.92, edgecolors="white", linewidths=0.35,
            transform=ccrs.PlateCarree(), zorder=6,
        )
        add_tag(ax_r, rtag, dx=-0.04, dy=1.04, fontsize=8.8)
        ax_r.set_title(f"{rtitle} (n={len(sub)})", fontsize=6.0, pad=3.5, loc="center", color=rcol, fontweight="bold")

        # Subtle lat/lon tick stamps on bottom & left edges
        ax_r.set_xticks([round(x0 + (x1 - x0) * 0.2), round(x0 + (x1 - x0) * 0.8)], crs=ccrs.PlateCarree())
        ax_r.set_yticks([round(y0 + (y1 - y0) * 0.25), round(y0 + (y1 - y0) * 0.75)], crs=ccrs.PlateCarree())
        ax_r.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{abs(int(x))}°{'E' if x>=0 else 'W'}"))
        ax_r.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{abs(int(y))}°{'N' if y>=0 else 'S'}"))
        ax_r.tick_params(labelsize=5.1, length=1.8, pad=1.2)

    pdf_p = MAIN_DIR / "Fig2_global_regime_shift_cartography.pdf"
    png_p = MAIN_DIR / "Fig2_global_regime_shift_cartography.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG 3: Global 3x3 Bivariate Map (Red Turbidity x Green-Peak Algae) + Phase Orbit + Raincloud
# =============================================================================
def build_fig3(ss: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.45), dpi=300)

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[2.15, 1.05], hspace=0.22,
        left=0.075, right=0.970, top=0.955, bottom=0.078,
    )

    # Top: Global 3x3 Bivariate Map
    ax_m = fig.add_subplot(gs[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.04, dy=1.01)

    lk_df = pl.read_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet").to_pandas()
    bv = lk_df.dropna(subset=["mean_d_lag_z_R_red", "mean_d_lag_z_green_peak"]).copy()

    # Quantile/physical terciles for 3x3 bivariate color encoding
    q_red = np.nanpercentile(bv["mean_d_lag_z_R_red"], [33.3, 66.7])
    q_grn = np.nanpercentile(bv["mean_d_lag_z_green_peak"], [33.3, 66.7])
    ix = np.digitize(bv["mean_d_lag_z_R_red"].to_numpy(), q_red)
    iy = np.digitize(bv["mean_d_lag_z_green_peak"].to_numpy(), q_grn)
    bv_cols = [BIVARIATE_3X3[y][x] for x, y in zip(ix, iy)]
    bv["bivar_ix"] = ix
    bv["bivar_iy"] = iy
    bv["bivar_score"] = ix + iy

    # Sort so dual-high (ix+iy == 4) sits cleanly on top
    ord_bv = np.argsort(bv["bivar_score"].to_numpy())
    sz_bv = 5.0 + 2.5 * bv["bivar_score"].to_numpy()[ord_bv]

    ax_m.scatter(
        bv["core_lon"].to_numpy()[ord_bv],
        bv["core_lat"].to_numpy()[ord_bv],
        c=[bv_cols[i] for i in ord_bv],
        s=sz_bv, alpha=0.88, edgecolors="white", linewidths=0.26,
        transform=ccrs.PlateCarree(), zorder=4.5,
    )

    # Overlay subtle anchor-lake double rings for AquaSat (sample subset/hull or clean hollow rings) & non-NA GLORIA (87 lakes)
    aq_st = pl.read_parquet(CACHE_DIR / "fig3_aquasat_stations.parquet").to_pandas()
    gl_st = pl.read_parquet(CACHE_DIR / "fig3_gloria_stations.parquet").to_pandas()

    # Plot representative AquaSat anchor rings (thinned slightly in ultra-dense MN/WI so continents stay crisp, or small clean navy rings)
    ax_m.scatter(
        aq_st["lon"].to_numpy(), aq_st["lat"].to_numpy(),
        facecolors="none", edgecolors=PALETTE["navy"], linewidths=0.28,
        s=7.5, alpha=0.42, transform=ccrs.PlateCarree(), zorder=5.5,
        label="AquaSat in-situ anchors (n = 791)",
    )
    ax_m.scatter(
        gl_st["lon"].to_numpy(), gl_st["lat"].to_numpy(),
        facecolors="none", edgecolors="#111111", linewidths=0.75,
        s=24.0, alpha=0.92, transform=ccrs.PlateCarree(), zorder=6.0,
        label="Non-NA GLORIA anchors (n = 87)",
    )
    ax_m.set_title(
        "Global bivariate lag optical signature: inorganic red turbidity × green-peak algal bloom (16–45 d)",
        fontsize=7.3, pad=3.5,
    )
    # Compact station anchor legend in bottom-right ocean void (SE Pacific / Southern Ocean)
    ax_m.legend(
        loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=5.6,
        frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92,
    )

    # 3x3 Bivariate Diamond Legend cleanly tucked in South Pacific ocean void (lower-left of map!)
    draw_bivariate_diamond_legend(
        fig, [0.065, 0.375, 0.175, 0.165],
        xlabel="Red\nturbidity", ylabel="Algal\ngreen peak",
    )

    sd["Fig3a"] = bv[[
        "Hylak_id", "core_lon", "core_lat", "mean_d_lag_z_R_red", "mean_d_lag_z_green_peak", "bivar_ix", "bivar_iy"
    ]].copy()

    # Bottom row: Left = 2D Phase-Space Temporal Orbit; Right = In-Situ Chl-a vs TSS Raincloud/Violin
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.12, 1.0], wspace=0.30)

    # Panel b: 2D Phase-Space Temporal Orbit (Pre -> 1-7 d -> 8-15 d -> 16-30 d -> 31-45 d)
    ax_o = fig.add_subplot(gs_bot[0])
    style_ax(ax_o, grid_axis="both")
    add_tag(ax_o, "b", dx=-0.16, dy=1.04)

    orb = pl.read_parquet(CACHE_DIR / "fig3_optical_phase_orbit.parquet").to_pandas()
    phase_order = ["Pre", "1–7 d", "8–15 d", "16–30 d", "31–45 d"]

    ax_o.axhline(0.0, color=PALETTE["slate_light"], lw=0.65, ls="--", zorder=1)
    ax_o.axvline(0.0, color=PALETTE["slate_light"], lw=0.65, ls="--", zorder=1)
    # Shade upper-right algal-turbidity relay quadrant
    ax_o.axvspan(0.0, 0.105, ymin=0.25, ymax=1.0, color="#F7ECEA", alpha=0.55, zorder=0)
    ax_o.text(0.099, 0.130, "Secondary algal\nrelay quadrant", ha="right", va="top", fontsize=5.5, color=PALETTE["coral_deep"], fontweight="bold")

    for is_cmp, lbl, col, mkr in [
        (0, "Isolated rainstorm", PALETTE["isolated"], "o"),
        (1, "Compound HW–rainstorm", PALETTE["compound"], "s"),
    ]:
        sub = orb[orb["is_compound_baseline"] == is_cmp].set_index("phase_bin").loc[phase_order].reset_index()
        xs = sub["mean_red"].to_numpy()
        ys = sub["mean_green"].to_numpy()
        # Draw directed arrows step-by-step
        for i in range(len(xs) - 1):
            ax_o.annotate(
                "", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28", color=col, lw=1.25, shrinkA=3.5, shrinkB=3.5),
                zorder=4,
            )
        ax_o.errorbar(
            xs, ys, xerr=1.96 * sub["se_red"], yerr=1.96 * sub["se_green"],
            fmt=mkr, color=col, ecolor=col, elinewidth=0.75, capsize=0,
            ms=4.3, markeredgecolor="white", markeredgewidth=0.45, zorder=5, label=lbl,
        )
        # Clean non-overlapping time step tags for Compound start/end & Isolated end
        if is_cmp == 1:
            ax_o.text(xs[0] + 0.005, ys[0] - 0.007, "Pre", fontsize=5.4, color=col, ha="left", va="top")
            ax_o.text(xs[1] - 0.005, ys[1] + 0.008, "1–7 d", fontsize=5.4, color=col, ha="right", va="bottom")
            ax_o.text(xs[3] - 0.005, ys[3] + 0.007, "16–30 d", fontsize=5.4, color=col, ha="right", va="bottom")
            ax_o.text(xs[4] + 0.003, ys[4] - 0.006, "31–45 d", fontsize=5.5, fontweight="bold", color=col, ha="center", va="top")
        else:
            ax_o.text(xs[0] - 0.004, ys[0] + 0.007, "Pre", fontsize=5.4, color=col, ha="right", va="bottom")
            ax_o.text(xs[4] - 0.003, ys[4] - 0.011, "31–45 d", fontsize=5.4, color=col, ha="center", va="top")

    ax_o.set_xlim(-0.068, 0.104)
    ax_o.set_ylim(-0.036, 0.135)
    ax_o.set_xlabel("Red turbidity anomaly (z-score)")
    ax_o.set_ylabel("Green-peak algal anomaly (z-score)")
    ax_o.set_title("2D optical phase-space temporal orbit (warm lakes)", fontsize=7.0, pad=3.0)
    ax_o.legend(loc="upper left", fontsize=5.6)

    sd["Fig3b"] = orb.copy()

    # Panel c: In-situ Chl-a vs TSS Lag (16-45 d) Half-Raincloud / Sampling Density Comparison
    ax_c = fig.add_subplot(gs_bot[1])
    style_ax(ax_c, grid_axis="x")
    add_tag(ax_c, "c", dx=-0.20, dy=1.04)

    mech_w = ss["stage1_global_calibration_and_mechanism"]["insitu_chl_tss_mechanism"]["windows"]
    # Plot smooth normal sampling densities (MLE coef ± SE) as sleek horizontal ridgeline/half-violins
    # across Pre, Shock, Lag for Chl-a (sage) and TSS (ochre) — zero bar charts!
    x_dom = np.linspace(-0.14, 0.22, 300)
    entries = [
        ("Lag (16–45 d)\nChl-a", mech_w["lag_16_45d"]["log_chla_anom"], PALETTE["natveg"], 0.0),
        ("Lag (16–45 d)\nTSS", mech_w["lag_16_45d"]["log_tss_anom"], PALETTE["ochre"], 1.0),
        ("Shock (1–15 d)\nChl-a", mech_w["shock_1_15d"]["log_chla_anom"], "#83BA7B", 2.15),
        ("Pre-storm\nChl-a", mech_w["pre_m14_m1"]["log_chla_anom"], PALETTE["slate_light"], 3.15),
    ]
    sd_3c = []
    for lbl, d, col, y0 in entries:
        mu, se, pv = float(d["fe_coef"]), float(d["se"]), float(d["p"])
        ci_lo, ci_hi = float(d["ci95"][0]), float(d["ci95"][1])
        pdf_y = sp_norm.pdf(x_dom, loc=mu, scale=se)
        pdf_y = 0.68 * (pdf_y / max(pdf_y.max(), 1e-9))
        ax_c.fill_between(x_dom, y0, y0 + pdf_y, color=col, alpha=0.45, edgecolor=col, lw=0.85, zorder=3)
        ax_c.plot([ci_lo, ci_hi], [y0 - 0.06, y0 - 0.06], color=col, lw=1.6, zorder=4)
        ax_c.scatter([mu], [y0 - 0.06], color=col, edgecolors="white", linewidths=0.45, s=22, zorder=5)
        sig_txt = f"+{(np.exp(mu)-1)*100:.1f}%***" if pv < 1e-4 else (f"P={pv:.2f}" if pv >= 0.05 else f"+{(np.exp(mu)-1)*100:.1f}%*")
        ax_c.text(0.215, y0 + 0.16, sig_txt, ha="right", va="center", fontsize=5.7, fontweight="bold" if pv < 0.01 else "regular", color=col if pv < 0.05 else PALETTE["slate_mid"])
        sd_3c.append({"window_variable": lbl.replace("\n", " "), "fe_coef": mu, "se": se, "ci95_lo": ci_lo, "ci95_hi": ci_hi, "p_value": pv, "n_obs": int(d["n_obs"])})

    ax_c.axvline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    ax_c.set_yticks([e[3] + 0.18 for e in entries])
    ax_c.set_yticklabels([e[0] for e in entries], fontsize=5.8)
    ax_c.set_xlim(-0.12, 0.225)
    ax_c.set_ylim(-0.35, 4.05)
    ax_c.set_xlabel("In-situ Compound − Isolated log anomaly")
    ax_c.set_title("AquaSat in-situ Chl-a vs. TSS densities", fontsize=7.0, pad=3.0)

    sd["Fig3c"] = pd.DataFrame(sd_3c)

    pdf_p = MAIN_DIR / "Fig3_bivariate_optical_algal_relay.pdf"
    png_p = MAIN_DIR / "Fig3_bivariate_optical_algal_relay.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG 4: Thermal Isotherm (14.75 C) & Watershed Buffer Map + 2D Contour Surface + AFT Ridgeline
# =============================================================================
def build_fig4(ss: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.50), dpi=300)

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.95, 1.10], hspace=0.24,
        left=0.075, right=0.965, top=0.955, bottom=0.078,
    )

    # Top: Global Thermal Regime Isotherm (14.75 C) + Natural Buffer Background + Reservoir Diamonds vs Natural Circles
    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.0, 0.052], hspace=0.04)
    ax_m = fig.add_subplot(gs_m[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.04, dy=1.01)

    lk_df = pl.read_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet").to_pandas()
    iso_npz = np.load(CACHE_DIR / "fig4_twarm_isotherm_grid.npz")
    tw_star = float(ss["stage4_cmip6_projections"]["regime_crossing"]["primary_threshold_t_warm_star_c"])

    # Soft natural-vegetation / human-buffer background grid (2.5-deg)
    cmap_veg = LinearSegmentedColormap.from_list("veg_bg", ["#E4CCB8", "#F1EFE9", "#B9D7B2"], N=256)
    norm_veg = Normalize(vmin=0.25, vmax=1.0)
    lon_e = np.arange(-180.0, 182.5, 2.5)
    lat_e = np.arange(-60.0, 77.5, 2.5)
    cnt_v, _, _ = np.histogram2d(lk_df["core_lat"], lk_df["core_lon"], bins=[lat_e, lon_e])
    sum_v, _, _ = np.histogram2d(lk_df["core_lat"], lk_df["core_lon"], bins=[lat_e, lon_e], weights=lk_df["ws_nat_veg_frac"].fillna(0.5))
    sm_c = gaussian_filter(cnt_v.astype(float), sigma=0.8)
    sm_s = gaussian_filter(sum_v.astype(float), sigma=0.8)
    veg_f = np.where(sm_c >= 0.35, sm_s / np.maximum(sm_c, 1e-6), np.nan)
    LG, LAG = np.meshgrid(lon_e, lat_e)
    ax_m.pcolormesh(
        LG, LAG, np.ma.masked_invalid(veg_f), cmap=cmap_veg, norm=norm_veg,
        alpha=0.50, shading="flat", transform=ccrs.PlateCarree(), zorder=3.6, rasterized=True,
    )

    # Prominent 14.75 deg C thermal regime-reversal isotherm
    ax_m.contour(
        iso_npz["lon"], iso_npz["lat"], np.ma.masked_invalid(iso_npz["tw_field"]),
        levels=[tw_star], colors=["#9B2C2C"], linewidths=1.35, linestyles="-",
        transform=ccrs.PlateCarree(), zorder=4.2,
    )

    # Natural lakes (circles) vs Artificial Reservoirs (diamonds) colored by lag response
    cmap_div = make_div_cmap()
    norm_div = TwoSlopeNorm(vmin=-0.16, vcenter=0.0, vmax=0.16)
    nat_df = lk_df[lk_df["lake_type_label"] != "Reservoir"].dropna(subset=["mean_d_lag_vis_twfe"]).copy()
    res_df = lk_df[lk_df["lake_type_label"] == "Reservoir"].dropna(subset=["mean_d_lag_vis_twfe"]).copy()
    nat_df = nat_df.reindex(nat_df["mean_d_lag_vis_twfe"].abs().sort_values().index)
    res_df = res_df.reindex(res_df["mean_d_lag_vis_twfe"].abs().sort_values().index)

    sc_n = ax_m.scatter(
        nat_df["core_lon"], nat_df["core_lat"],
        c=np.clip(nat_df["mean_d_lag_vis_twfe"], -0.16, 0.16), cmap=cmap_div, norm=norm_div,
        s=5.8, marker="o", alpha=0.80, edgecolors="white", linewidths=0.22,
        transform=ccrs.PlateCarree(), zorder=4.8,
    )
    ax_m.scatter(
        res_df["core_lon"], res_df["core_lat"],
        c=np.clip(res_df["mean_d_lag_vis_twfe"], -0.16, 0.16), cmap=cmap_div, norm=norm_div,
        s=15.0, marker="D", alpha=0.95, edgecolors="#1F1F1F", linewidths=0.35,
        transform=ccrs.PlateCarree(), zorder=5.6,
    )

    # Compact legend in SW ocean void
    leg_h = [
        plt.Line2D([0], [0], color="#9B2C2C", lw=1.4, label="14.75 °C thermal isotherm"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=PALETTE["compound"], markeredgecolor="#1F1F1F", ms=4.2, label="Reservoirs (n=532; 1.84×)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["isolated"], markeredgecolor="white", ms=4.2, label="Natural lakes (n=2,893)"),
    ]
    ax_m.legend(
        handles=leg_h, loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=5.5,
        frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92,
    )
    ax_m.set_title(
        "Global thermal regime boundary (14.75 °C isotherm), watershed buffers and reservoir vulnerability",
        fontsize=7.3, pad=3.5,
    )

    cax = fig.add_subplot(gs_m[1])
    pos_c = cax.get_position()
    cax.set_position([pos_c.x0 + pos_c.width * 0.18, pos_c.y0, pos_c.width * 0.64, pos_c.height])
    cb = fig.colorbar(sc_n, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-0.16, -0.08, 0.0, 0.08, 0.16])
    cb.ax.tick_params(labelsize=5.8, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Lag visible clarity anomaly (Compound − Isolated)", fontsize=6.2, labelpad=1.6)

    sd["Fig4a"] = lk_df[["Hylak_id", "core_lon", "core_lat", "t_warmest_mo_c", "ws_nat_veg_frac", "lake_type_label", "mean_d_lag_vis_twfe"]].copy()

    # Bottom row: Left = 2D Smooth Contour Surface (T_warm x NatVeg); Right = AFT Recovery Prolongation Ridgeline
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.05, 1.0], wspace=0.52)

    ax_s = fig.add_subplot(gs_bot[0])
    style_ax(ax_s, grid_axis="none")
    add_tag(ax_s, "b", dx=-0.16, dy=1.04)

    sf_npz = np.load(CACHE_DIR / "fig4_twarm_natveg_surface.npz")
    tw_g, nv_g, z_surf = sf_npz["tw_grid"], sf_npz["nv_grid"], sf_npz["z_surf"]
    cf_s = ax_s.contourf(
        tw_g, nv_g, np.ma.masked_invalid(z_surf),
        levels=np.linspace(-0.075, 0.055, 14), cmap=cmap_div, norm=TwoSlopeNorm(vmin=-0.075, vcenter=0.0, vmax=0.055),
        extend="both", zorder=2,
    )
    # Zero-crossing ridge contour
    cs0 = ax_s.contour(
        tw_g, nv_g, np.ma.masked_invalid(z_surf),
        levels=[0.0], colors=["#1A1A1A"], linewidths=1.25, linestyles="--", zorder=4,
    )
    ax_s.clabel(cs0, fmt="0.00", fontsize=5.6, inline=True)
    ax_s.axvline(tw_star, color="#9B2C2C", lw=0.9, ls=":", zorder=3)
    ax_s.text(10.0, 86.0, "Cold\nbuffered", fontsize=5.8, fontweight="bold", color="#225368", ha="left", va="top")
    ax_s.text(29.8, 18.0, "Warm disturbed\nhotspot", fontsize=5.8, fontweight="bold", color="white", ha="right", va="bottom")

    ax_s.set_xlim(8.5, 31.0)
    ax_s.set_ylim(5.0, 100.0)
    ax_s.set_xlabel("Warmest-month temperature (°C)")
    ax_s.set_ylabel("Upstream natural vegetation (%)")
    ax_s.set_title("2D thermal × natural-buffer response surface", fontsize=7.0, pad=3.0)
    cb_s = fig.colorbar(cf_s, ax=ax_s, fraction=0.048, pad=0.025)
    cb_s.set_ticks([-0.06, -0.03, 0.0, 0.03])
    cb_s.ax.tick_params(labelsize=5.4, length=1.8)
    cb_s.outline.set_linewidth(0.45)

    # Save surface flattened for Source Data
    TW_M, NV_M = np.meshgrid(tw_g, nv_g)
    sd["Fig4b"] = pd.DataFrame({
        "t_warmest_mo_c": TW_M.ravel(),
        "ws_nat_veg_pct": NV_M.ravel(),
        "lag_vis_response_smooth": z_surf.ravel(),
    }).dropna()

    # Panel c: Regime-Stratified Interval-Censored Weibull AFT Ridgeline Plot
    ax_r = fig.add_subplot(gs_bot[1])
    style_ax(ax_r, grid_axis="x")
    add_tag(ax_r, "c", dx=-0.26, dy=1.04)

    sft = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_survival_forest.parquet").filter(
        pl.col("model") == "weibull_aft"
    )
    ridge_specs = [
        ("Koppen_A_Tropical", "vis", "Tropical (A)", PALETTE["coral_deep"]),
        ("Warm_Twarm_ge1475", "vis", r"Warm ($T_{\mathrm{warm}}\geq 14.75$ °C)", PALETTE["compound"]),
        ("InSitu_AquaSat_Stage0", "insitu", "In-situ AquaSat", PALETTE["slate_dark"]),
        ("Disturbed_cropurb_ge10", "vis", "Crop/urban ≥10%", PALETTE["amber"]),
        ("Reservoirs_All", "vis", "Artificial reservoirs", "#B85545"),
        ("Cold_Twarm_lt1475_Intact_ge85", "vis", "Cold intact (ctrl)", PALETTE["cold"]),
    ]

    x_days = np.linspace(-0.5, 6.2, 320)
    sd_4c = []
    for idx_y, (rk, cidx, lbl, col) in enumerate(reversed(ridge_specs)):
        row = sft.filter((pl.col("regime_key") == rk) & (pl.col("clarity_index") == cidx)).to_dicts()[0]
        med_iso = float(row["med_iso_days"])
        tr, lo, hi = float(row["tr"]), float(row["tr_lo"]), float(row["tr_hi"])
        dtau = float(row["delta_tau50_days"])
        # Derive exact SE of delta_tau50 from TR 95% CI (delta_tau = med_iso * (TR - 1))
        dtau_lo = med_iso * (lo - 1.0)
        dtau_hi = med_iso * (hi - 1.0)
        dtau_se = max((dtau_hi - dtau_lo) / (2.0 * 1.96), 0.12)

        y0 = idx_y * 0.92
        dens = sp_norm.pdf(x_days, loc=dtau, scale=dtau_se)
        dens = 0.72 * (dens / max(dens.max(), 1e-9))
        ax_r.fill_between(x_days, y0, y0 + dens, color=col, alpha=0.55, edgecolor=col, lw=0.85, zorder=3 + (6 - idx_y) * 0.1)
        ax_r.plot([dtau_lo, dtau_hi], [y0, y0], color="#1A1A1A", lw=1.35, zorder=6)
        ax_r.scatter([dtau], [y0], color="white", edgecolors="#1A1A1A", linewidths=0.75, s=16, zorder=7)
        ax_r.text(6.05, y0 + 0.18, f"+{dtau:.2f} d", ha="right", va="center", fontsize=5.6, fontweight="bold", color=col)
        sd_4c.append({
            "regime": lbl, "weibull_tr": tr, "tr_ci95_lo": lo, "tr_ci95_hi": hi,
            "delta_tau50_days": dtau, "delta_tau50_ci95_lo": dtau_lo, "delta_tau50_ci95_hi": dtau_hi,
            "p_value": float(row["p"]),
        })

    ax_r.axvline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    ax_r.set_yticks([i * 0.92 + 0.15 for i in range(len(ridge_specs))])
    ax_r.set_yticklabels([r[2] for r in reversed(ridge_specs)], fontsize=5.8)
    ax_r.set_xlim(-0.4, 6.2)
    ax_r.set_ylim(-0.30, len(ridge_specs) * 0.92 + 0.20)
    ax_r.set_xlabel("Median recovery prolongation, Δτ50 (days)")
    ax_r.set_title("Weibull AFT prolongation densities", fontsize=7.0, pad=3.0)

    sd["Fig4c"] = pd.DataFrame(sd_4c[::-1])

    pdf_p = MAIN_DIR / "Fig4_thermal_anthropogenic_boundaries.pdf"
    png_p = MAIN_DIR / "Fig4_thermal_anthropogenic_boundaries.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG 5: CMIP6 Regime-Crossing Volume-Scaled Atlas + 3-Stage Sankey + Elev×Lat Bubble Field
# =============================================================================
def build_fig5(ss: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.50), dpi=300)

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[2.05, 1.05], hspace=0.22,
        left=0.060, right=0.932, top=0.955, bottom=0.075,
    )

    # Top: Global CMIP6 Regime-Crossing Atlas (631 HC flipped scaled by volume, colored by GCM agreement)
    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.0, 0.050], hspace=0.04)
    ax_m = fig.add_subplot(gs_m[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.03, dy=1.01)

    hs = pl.read_parquet(DATA_PROC / "stage4_plot_ready_lake_hotspots.parquet").to_pandas()
    hs["vol_km3"] = hs["Vol_total"] / 1000.0  # HydroLAKES Vol_total is in mcm

    # Background non-flipped layers
    pw = hs[hs["trajectory_class"] == "Persistent Vulnerable"]
    rc = hs[hs["trajectory_class"] == "Remaining Cold-Buffered"]
    ax_m.scatter(pw["core_lon"], pw["core_lat"], c="#DFC5C2", s=3.2, alpha=0.52, linewidths=0, transform=ccrs.PlateCarree(), zorder=3.8, label="Persistent warm (n=2,084)")
    ax_m.scatter(rc["core_lon"], rc["core_lat"], c=PALETTE["cold"], s=4.5, alpha=0.72, linewidths=0, transform=ccrs.PlateCarree(), zorder=4.0, label="Remaining cold (n=551)")

    # Highlight 1,500-3,000 m mountain transition lakes with subtle halo ring
    mtn = hs[(hs["Elevation"] >= 1500.0) & (hs["Elevation"] <= 3000.0) & (hs["flip_prob_ssp585_end"] >= 0.75)]
    ax_m.scatter(mtn["core_lon"], mtn["core_lat"], facecolors="none", edgecolors="#2F353B", linewidths=0.75, s=42.0, transform=ccrs.PlateCarree(), zorder=5.2)

    # Newly flipped (>=50% GCM agreement, emphasizing >=75% HC 631 lakes) scaled by log1p(volume)
    fl = hs[hs["flip_prob_ssp585_end"] >= 0.50].sort_values(["flip_prob_ssp585_end", "vol_km3"], ascending=[True, True]).copy()
    cmap_fl = LinearSegmentedColormap.from_list("flip_amber_coral", ["#F1D57A", "#DF9D38", "#C85A53", "#8B1E24"], N=256)
    norm_fl = Normalize(vmin=50.0, vmax=100.0)
    sz_fl = 8.0 + 18.0 * np.clip(np.log1p(fl["vol_km3"].to_numpy()) / np.log1p(50.0), 0.0, 1.8)

    sc_fl = ax_m.scatter(
        fl["core_lon"], fl["core_lat"],
        c=fl["flip_prob_ssp585_end"] * 100.0, cmap=cmap_fl, norm=norm_fl,
        s=sz_fl, alpha=0.93, edgecolors="white", linewidths=0.32,
        transform=ccrs.PlateCarree(), zorder=5.5,
    )

    leg_5a = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#DFC5C2", ms=4.0, label="Persistent warm (2,084)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["cold"], ms=4.0, label="Remaining cold (551)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="none", markeredgecolor="#2F353B", markeredgewidth=0.8, ms=5.5, label="1.5–3.0 km mountain (100% flip)"),
    ]
    ax_m.legend(
        handles=leg_5a, loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=5.3,
        frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92,
    )
    ax_m.set_title(
        "CMIP6 (10-GCM) end-century thermal regime-crossing hotspots (631 high-conf. lakes; 1,015 km³; size ∝ volume)",
        fontsize=7.0, pad=3.5,
    )

    cax = fig.add_subplot(gs_m[1])
    pos_c = cax.get_position()
    cax.set_position([pos_c.x0 + pos_c.width * 0.20, pos_c.y0, pos_c.width * 0.60, pos_c.height])
    cb = fig.colorbar(sc_fl, cax=cax, orientation="horizontal")
    cb.set_ticks([50, 60, 75, 90, 100])
    cb.set_ticklabels(["50%", "60%", "75% (HC)", "90%", "100%"])
    cb.ax.tick_params(labelsize=5.8, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Multi-model agreement on crossing 14.75 °C under SSP5-8.5 (% of 10 GCMs)", fontsize=6.1, labelpad=1.6)

    sd["Fig5a"] = hs[[
        "Hylak_id", "core_lon", "core_lat", "Continent", "Elevation", "vol_km3",
        "trajectory_class", "flip_prob_ssp245_end", "flip_prob_ssp585_end",
    ]].copy()

    # Bottom row: Left = 3-Stage Alluvial/Sankey Diagram; Right = Elevation × Latitude Crossing Bubble Field
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.12, 1.0], wspace=0.26)

    # Panel b: 3-Stage Alluvial / Sankey Diagram
    ax_sk = fig.add_subplot(gs_bot[0])
    ax_sk.set_xlim(-0.22, 2.28)
    ax_sk.set_ylim(-260, 3950)
    ax_sk.axis("off")
    add_tag(ax_sk, "b", dx=-0.06, dy=1.04)
    ax_sk.set_title("Regime-state flow (Historical → SSP2-4.5 → SSP5-8.5)", fontsize=7.0, pad=3.0)

    sk_df = pl.read_parquet(CACHE_DIR / "fig5_sankey_states.parquet").to_pandas()
    # Exact counts: Persistent warm = 2084; Flip both = 306; Flip 585 only = 325; Cold stay = 844
    n_pw, n_fb, n_f5, n_cs = 2084, 306, 325, 844
    gap = 120.0
    bw_sk = 0.24

    # Vertical stack coordinates at x=0 (Hist), x=1 (SSP2-4.5), x=2 (SSP5-8.5)
    # Bottom->Top: Persistent warm | Newly flipped | Cold-buffered
    cols_st = {"Persistent warm": "#D5A8A3", "Newly flipped": PALETTE["coral_deep"], "Cold-buffered": PALETTE["cold"]}

    # x=0 (Hist)
    y0_pw = (0, n_pw)
    y0_cd = (n_pw + gap, n_pw + gap + n_fb + n_f5 + n_cs)
    # x=1 (SSP2-4.5)
    y1_pw = (0, n_pw)
    y1_fl = (n_pw + gap, n_pw + gap + n_fb)
    y1_cd = (n_pw + 2 * gap + n_fb, n_pw + 2 * gap + n_fb + n_f5 + n_cs)
    # x=2 (SSP5-8.5)
    y2_pw = (0, n_pw)
    y2_fl = (n_pw + gap, n_pw + gap + n_fb + n_f5)
    y2_cd = (n_pw + 2 * gap + n_fb + n_f5, n_pw + 2 * gap + n_fb + n_f5 + n_cs)

    # Ribbons Hist -> SSP2-4.5
    draw_sankey_ribbon(ax_sk, bw_sk / 2, 1 - bw_sk / 2, y0_pw[0], y0_pw[1], y1_pw[0], y1_pw[1], "#D5A8A3", alpha=0.45)
    draw_sankey_ribbon(ax_sk, bw_sk / 2, 1 - bw_sk / 2, y0_cd[0], y0_cd[0] + n_fb, y1_fl[0], y1_fl[1], PALETTE["coral_deep"], alpha=0.58)
    draw_sankey_ribbon(ax_sk, bw_sk / 2, 1 - bw_sk / 2, y0_cd[0] + n_fb, y0_cd[1], y1_cd[0], y1_cd[1], PALETTE["cold"], alpha=0.42)

    # Ribbons SSP2-4.5 -> SSP5-8.5
    draw_sankey_ribbon(ax_sk, 1 + bw_sk / 2, 2 - bw_sk / 2, y1_pw[0], y1_pw[1], y2_pw[0], y2_pw[1], "#D5A8A3", alpha=0.45)
    draw_sankey_ribbon(ax_sk, 1 + bw_sk / 2, 2 - bw_sk / 2, y1_fl[0], y1_fl[1], y2_fl[0], y2_fl[0] + n_fb, PALETTE["coral_deep"], alpha=0.62)
    draw_sankey_ribbon(ax_sk, 1 + bw_sk / 2, 2 - bw_sk / 2, y1_cd[0], y1_cd[0] + n_f5, y2_fl[0] + n_fb, y2_fl[1], PALETTE["amber"], alpha=0.62)
    draw_sankey_ribbon(ax_sk, 1 + bw_sk / 2, 2 - bw_sk / 2, y1_cd[0] + n_f5, y1_cd[1], y2_cd[0], y2_cd[1], PALETTE["cold"], alpha=0.42)

    # Draw node blocks & crisp counts
    nodes = [
        (0, y0_pw, "Persistent warm", f"2,084"),
        (0, y0_cd, "Cold-buffered", f"1,475"),
        (1, y1_pw, "Persistent warm", f"2,084"),
        (1, y1_fl, "Newly flipped", f"306"),
        (1, y1_cd, "Cold-buffered", f"1,169"),
        (2, y2_pw, "Persistent warm", f"2,084"),
        (2, y2_fl, "Newly flipped", f"631"),
        (2, y2_cd, "Cold-buffered", f"844"),
    ]
    for x_n, (yb, yt), st_n, cnt_s in nodes:
        rect = mpatches.Rectangle((x_n - bw_sk / 2, yb), bw_sk, yt - yb, facecolor=cols_st[st_n], edgecolor="white", lw=0.6, zorder=4)
        ax_sk.add_patch(rect)
        ym = 0.5 * (yb + yt)
        if x_n == 0:
            ax_sk.text(x_n - bw_sk / 2 - 0.03, ym, cnt_s, ha="right", va="center", fontsize=5.7, fontweight="bold", color=PALETTE["slate_dark"])
        elif x_n == 2:
            short_st = {"Persistent warm": "Warm", "Newly flipped": "Flipped", "Cold-buffered": "Cold"}[st_n]
            ax_sk.text(x_n + bw_sk / 2 + 0.03, ym, f"{short_st}\n{cnt_s}", ha="left", va="center", fontsize=5.6, fontweight="bold", color=cols_st[st_n] if st_n != "Persistent warm" else "#8A5B56")
        else:
            ax_sk.text(x_n, ym, cnt_s, ha="center", va="center", fontsize=5.3, fontweight="bold", color="white", zorder=5)

    for x_l, x_lbl in [(0, "Historical\n(1995–2014)"), (1, "SSP2-4.5\n(2081–2100)"), (2, "SSP5-8.5\n(2081–2100)")]:
        ax_sk.text(x_l, -210, x_lbl, ha="center", va="top", fontsize=5.8, color=PALETTE["slate_dark"])

    sd["Fig5b"] = pd.DataFrame([
        {"flow": "Persistent warm -> Persistent warm -> Persistent warm", "n_lakes": n_pw},
        {"flow": "Cold-buffered -> Newly flipped (SSP2-4.5) -> Newly flipped (SSP5-8.5)", "n_lakes": n_fb},
        {"flow": "Cold-buffered -> Cold-buffered (SSP2-4.5) -> Newly flipped (SSP5-8.5)", "n_lakes": n_f5},
        {"flow": "Cold-buffered -> Cold-buffered -> Cold-buffered (<75% HC)", "n_lakes": n_cs},
    ])

    # Panel c: Elevation × Latitude 2D Crossing Probability Bubble Field
    ax_el = fig.add_subplot(gs_bot[1])
    style_ax(ax_el, grid_axis="both")
    add_tag(ax_el, "c", dx=-0.20, dy=1.04)

    cold_hs = hs[hs["t_warmest_mo_c"] < 14.749].copy()
    cold_hs["lat_bin"] = (np.floor(cold_hs["core_lat"] / 10.0) * 10.0 + 5.0).clip(-55, 75)
    cold_hs["elev_km"] = np.clip(cold_hs["Elevation"] / 1000.0, 0.0, 5.2)
    cold_hs["elev_bin"] = pd.cut(cold_hs["elev_km"], bins=[-0.1, 0.5, 1.5, 3.0, 4.0, 6.0], labels=[0.25, 1.0, 2.25, 3.5, 4.6]).astype(float)

    grp_el = cold_hs.groupby(["lat_bin", "elev_bin"], as_index=False).agg(
        n_cold=("Hylak_id", "count"),
        pct_hc_flip=("flip_prob_ssp585_end", lambda s: 100.0 * (s >= 0.75).mean()),
        mean_flip_prob=("flip_prob_ssp585_end", lambda s: 100.0 * s.mean()),
    )
    grp_el = grp_el[grp_el["n_cold"] >= 3].copy()

    ax_el.axhspan(1.5, 3.0, color="#F9EFE0", alpha=0.75, zorder=0)
    ax_el.text(-54, 2.88, "1.5–3.0 km mountain belt\n(100% cold lakes flip)", fontsize=5.3, color="#8A5A12", fontweight="bold", ha="left", va="top")

    sc_el = ax_el.scatter(
        grp_el["lat_bin"], grp_el["elev_bin"],
        s=12.0 + 2.2 * np.sqrt(grp_el["n_cold"]) * 4.5,
        c=grp_el["pct_hc_flip"], cmap=cmap_fl, vmin=0, vmax=100,
        alpha=0.90, edgecolors="#2F353B", linewidths=0.45, zorder=4,
    )
    ax_el.set_xlim(-58, 76)
    ax_el.set_ylim(-0.15, 5.15)
    ax_el.set_xticks([-40, -20, 0, 20, 40, 60])
    ax_el.set_xticklabels(["40°S", "20°S", "0°", "20°N", "40°N", "60°N"])
    ax_el.set_yticks([0.25, 1.0, 2.25, 3.5, 4.6])
    ax_el.set_yticklabels(["<0.5", "0.5–1.5", "1.5–3.0", "3–4", ">4 km"], fontsize=5.8)
    ax_el.set_xlabel("Latitude")
    ax_el.set_ylabel("Elevation band (km)")
    ax_el.set_title("Crossing rate by latitude × elevation", fontsize=7.0, pad=3.0)
    cb_el = fig.colorbar(sc_el, ax=ax_el, fraction=0.048, pad=0.025)
    cb_el.set_ticks([0, 25, 50, 75, 100])
    cb_el.ax.tick_params(labelsize=5.3, length=1.8)
    cb_el.outline.set_linewidth(0.45)
    cb_el.set_label("HC flip (%)", fontsize=5.5, labelpad=1.5)

    sd["Fig5c"] = grp_el.copy()

    pdf_p = MAIN_DIR / "Fig5_cmip6_crossing_sankey_atlas.pdf"
    png_p = MAIN_DIR / "Fig5_cmip6_crossing_sankey_atlas.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG 6: Global R2+Mitigation Priority Atlas + Ensemble Fan + Policy Synergy Quadrant
# =============================================================================
def build_fig6(ss: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.50), dpi=300)

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[2.05, 1.05], hspace=0.22,
        left=0.075, right=0.965, top=0.955, bottom=0.075,
    )

    # Top: Global 1,698 Target Disturbed & Reservoir Basins Synergy Priority Map
    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.0, 0.050], hspace=0.04)
    ax_m = fig.add_subplot(gs_m[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.04, dy=1.01)

    p6 = pl.read_parquet(CACHE_DIR / "fig6_restoration_priority_lakes.parquet").to_pandas()
    non_t = p6[~p6["is_target"]]
    tgt = p6[p6["is_target"]].copy()

    # Non-target intact cold/natural basins as subtle neutral dots
    ax_m.scatter(non_t["core_lon"], non_t["core_lat"], c="#C8D2D8", s=2.8, alpha=0.45, linewidths=0, transform=ccrs.PlateCarree(), zorder=3.7)

    cmap_pr = LinearSegmentedColormap.from_list("synergy_green_navy", ["#EEF5EC", "#B4D6AE", "#69AD6C", "#2F7D6A", "#1C465E"], N=256)
    norm_pr = Normalize(vmin=0.0, vmax=140.0)

    sc_pr = plot_dual_layer_lakes(
        ax_m,
        tgt["core_lon"].to_numpy(),
        tgt["core_lat"].to_numpy(),
        np.clip(tgt["avoided_synergy_all"].to_numpy(), 0.0, 140.0),
        cmap=cmap_pr, norm=norm_pr, grid_res=2.5, bg_alpha=0.44,
        s_min=5.5, s_max=17.0, halo_lw=0.28, sort_by_abs=False, zorder_base=4.0,
    )

    # Subtle priority-basin annotations over key ocean margins / clear spots
    for lon_b, lat_b, txt_b in [
        (-102, 22, "N. America\n(n=259)"),
        (-15, 58, "Europe\n(n=226)"),
        (126, 22, "East & S. Asia\n(n=646)"),
        (-28, -22, "S. America\n(n=196)"),
        (5, -18, "Africa\n(n=274)"),
    ]:
        ax_m.text(
            lon_b, lat_b, txt_b, transform=ccrs.PlateCarree(),
            fontsize=5.3, fontweight="bold", color=PALETTE["navy"], ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#B7C8D8", lw=0.45, alpha=0.88),
            zorder=7,
        )

    ax_m.set_title(
        "Global priority atlas: avoided turbid lake-days under combined R2 restoration + SSP2-4.5 mitigation (1,698 target basins)",
        fontsize=6.9, pad=3.5,
    )

    cax = fig.add_subplot(gs_m[1])
    pos_c = cax.get_position()
    cax.set_position([pos_c.x0 + pos_c.width * 0.18, pos_c.y0, pos_c.width * 0.64, pos_c.height])
    cb = fig.colorbar(sc_pr, cax=cax, orientation="horizontal", extend="max")
    cb.set_ticks([0, 35, 70, 105, 140])
    cb.ax.tick_params(labelsize=5.8, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Avoided all-storm turbid days per lake per decade (2081–2100)", fontsize=6.2, labelpad=1.6)

    sd["Fig6a"] = tgt[[
        "Hylak_id", "core_lon", "core_lat", "Continent", "is_reservoir", "Vol_total",
        "dveg_r2_pp", "avoided_r1_all_585", "avoided_r2_all_585", "avoided_mitig_all", "avoided_synergy_all",
    ]].copy()

    # Bottom row: Left = 1995-2100 Ensemble Fan Area Plot; Right = Regional Policy Synergy Quadrant Bubble Plot
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.05, 1.0], wspace=0.30)

    # Panel b: 1995-2100 Multi-Model Ensemble Fan Plot
    ax_f = fig.add_subplot(gs_bot[0])
    style_ax(ax_f, grid_axis="y")
    add_tag(ax_f, "b", dx=-0.16, dy=1.04)

    bt = pl.read_parquet(DATA_PROC / "stage4_plot_ready_burden_timeseries.parquet").filter(pl.col("group") == "Global_All").to_pandas()
    def _gs(sc_n: str, met: str) -> pd.DataFrame:
        sub = bt[(bt["metric"] == met) & (bt["scenario"].isin(["historical", sc_n]))].sort_values("mid_year").copy()
        for c in ["median", "joint_p10", "joint_p90", "gcm_p25", "gcm_p75"]:
            sub[c] = sub[c] / 1000.0
        return sub

    s5f = _gs("ssp585", "extra_lag_lakedays_fix")
    s2f = _gs("ssp245", "extra_lag_lakedays_fix")
    s5m = _gs("ssp585", "extra_lag_lakedays_mov")

    ax_f.fill_between(s5f["mid_year"], s5f["joint_p10"], s5f["joint_p90"], color=PALETTE["compound"], alpha=0.14, zorder=2)
    ax_f.fill_between(s5f["mid_year"], s5f["gcm_p25"], s5f["gcm_p75"], color=PALETTE["compound"], alpha=0.22, zorder=2.5)
    ax_f.fill_between(s2f["mid_year"], s2f["joint_p10"], s2f["joint_p90"], color=PALETTE["isolated"], alpha=0.14, zorder=2)
    ax_f.fill_between(s2f["mid_year"], s2f["gcm_p25"], s2f["gcm_p75"], color=PALETTE["isolated"], alpha=0.22, zorder=2.5)

    ax_f.plot(s5f["mid_year"], s5f["median"], color=PALETTE["coral_deep"], lw=1.6, marker="o", ms=3.5, markeredgecolor="white", zorder=4, label="SSP5-8.5 (fixed)")
    ax_f.plot(s2f["mid_year"], s2f["median"], color=PALETTE["isolated"], lw=1.5, marker="s", ms=3.5, markeredgecolor="white", zorder=4, label="SSP2-4.5 (fixed)")
    ax_f.plot(s5m["mid_year"], s5m["median"], color=PALETTE["slate_mid"], lw=1.1, ls="--", zorder=3, label="SSP5-8.5 (moving T)")

    ax_f.text(2092.5, s5f["median"].iloc[-1], "13.6×", va="center", ha="left", fontsize=6.0, fontweight="bold", color=PALETTE["coral_deep"])
    ax_f.text(2092.5, s2f["median"].iloc[-1], "7.0×", va="center", ha="left", fontsize=6.0, fontweight="bold", color=PALETTE["isolated"])
    ax_f.text(2092.5, s5m["median"].iloc[-1] + 5, "1.8×", va="center", ha="left", fontsize=5.6, color=PALETTE["slate_mid"])

    ax_f.set_xlim(1998, 2106)
    ax_f.set_ylim(0, 335)
    ax_f.set_xticks([2004, 2050, 2090])
    ax_f.set_xticklabels(["1995–2014", "2041–2060", "2081–2100"], fontsize=6.0)
    ax_f.set_xlabel("CMIP6 period")
    ax_f.set_ylabel("Extra lag (10³ lake-days / dec)")
    ax_f.set_title("Global turbidity lag burden fan", fontsize=7.0, pad=3.0)
    ax_f.legend(loc="upper left", fontsize=5.5)

    sd["Fig6b"] = pd.concat([s5f.assign(series="SSP5-8.5_fix"), s2f.assign(series="SSP2-4.5_fix"), s5m.assign(series="SSP5-8.5_mov")], ignore_index=True)[[
        "series", "period_key", "mid_year", "median", "gcm_p25", "gcm_p75", "joint_p10", "joint_p90", "ratio_median"
    ]]

    # Panel c: Regional Policy Synergy Quadrant Bubble Matrix (Local R2 Offset % vs Global Mitigation Offset %)
    ax_q = fig.add_subplot(gs_bot[1])
    style_ax(ax_q, grid_axis="both")
    add_tag(ax_q, "c", dx=-0.18, dy=1.04)

    reg_q = tgt.groupby("Continent", as_index=False).agg(
        n_target=("Hylak_id", "count"),
        vol_km3=("Vol_total", lambda s: s.sum() / 1000.0),
        inc_all=("inc_585_all", "sum"),
        av_r2=("avoided_r2_all_585", "sum"),
        av_mit=("avoided_mitig_all", "sum"),
        av_syn=("avoided_synergy_all", "sum"),
    )
    reg_q["r2_pct"] = 100.0 * reg_q["av_r2"] / reg_q["inc_all"]
    reg_q["mit_pct"] = 100.0 * reg_q["av_mit"] / reg_q["inc_all"]
    reg_q["syn_pct"] = 100.0 * reg_q["av_syn"] / reg_q["inc_all"]

    # Diagonal iso-synergy lines (R2 + Mitig ~ const)
    gx = np.linspace(10, 62, 50)
    for iso_v in [60, 80, 100]:
        ax_q.plot(gx, iso_v - gx, color=PALETTE["grid"], lw=0.75, ls=":", zorder=1)
    ax_q.axvline(28.2, color=PALETTE["natveg"], lw=0.75, ls="--", alpha=0.75, zorder=2)
    ax_q.axhline(48.0, color=PALETTE["navy"], lw=0.75, ls="--", alpha=0.75, zorder=2)

    cont_cols = {
        "Asia": PALETTE["compound"],
        "Africa": PALETTE["amber"],
        "South America": PALETTE["natveg"],
        "North America": PALETTE["isolated"],
        "Europe": PALETTE["cold"],
        "Oceania": PALETTE["plum"],
    }
    sz_q = 45.0 + 170.0 * np.sqrt(reg_q["vol_km3"] / reg_q["vol_km3"].max())
    for idx_c, r in reg_q.iterrows():
        c_n = r["Continent"]
        ax_q.scatter(
            r["r2_pct"], r["mit_pct"], s=sz_q.iloc[idx_c],
            color=cont_cols[c_n], alpha=0.82, edgecolors="#1F1F1F", linewidths=0.7, zorder=4,
        )

    # Hand-tuned collision-free offsets per continent
    offsets_q = {
        "Asia": (4.8, -2.5, "left", "top"),
        "Africa": (2.5, 2.2, "left", "bottom"),
        "North America": (-1.5, 2.8, "center", "bottom"),
        "Europe": (-0.8, -3.5, "center", "top"),
        "South America": (0.8, -4.5, "center", "top"),
        "Oceania": (-2.5, -4.0, "right", "top"),
    }
    for _, r in reg_q.iterrows():
        c_n = r["Continent"]
        dx_t, dy_t, ha_t, va_t = offsets_q[c_n]
        short_c = {"North America": "N. America", "South America": "S. America"}.get(c_n, c_n)
        ax_q.text(
            r["r2_pct"] + dx_t, r["mit_pct"] + dy_t,
            f"{short_c}\n({r['syn_pct']:.0f}% syn.)",
            fontsize=5.4, fontweight="bold", color=cont_cols[c_n], ha=ha_t, va=va_t, zorder=5,
        )

    ax_q.set_xlim(11.0, 61.0)
    ax_q.set_ylim(36.0, 71.0)
    ax_q.set_xlabel("Local R2 restoration offset (%)")
    ax_q.set_ylabel("Global mitigation offset (%)")
    ax_q.set_title("Regional synergy quadrant (size ∝ vol.)", fontsize=7.0, pad=3.0)

    sd["Fig6c"] = reg_q[["Continent", "n_target", "vol_km3", "r2_pct", "mit_pct", "syn_pct"]].copy()

    pdf_p = MAIN_DIR / "Fig6_restoration_mitigation_priority_atlas.pdf"
    png_p = MAIN_DIR / "Fig6_restoration_mitigation_priority_atlas.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


def main() -> None:
    t0 = time.time()
    print("=== Stage 5.5: Rendering 6 Map-First Main Figures (Figs. 1–6) ===", flush=True)
    ss = load_json(OUTPUTS / "stats_summary.json")

    # Archive/remove legacy Stage 5 4-fig main files so outputs/figures/main/ contains ONLY the 6 authoritative Figs. 1-6
    legacy_names = [
        "Fig1_global_regime_shift", "Fig2_insitu_optical_relay",
        "Fig3_thresholds_morphometry_survival", "Fig4_cmip6_crossing_mitigation",
    ]
    for ln in legacy_names:
        for ext in [".pdf", ".png"]:
            lp = MAIN_DIR / f"{ln}{ext}"
            if lp.exists():
                lp.unlink()

    sd: dict[str, pd.DataFrame] = {}
    audits: dict[str, dict[str, Any]] = {}

    for name, fn in [
        ("Fig1", lambda: build_fig1(ss, sd)),
        ("Fig2", lambda: build_fig2(ss, sd)),
        ("Fig3", lambda: build_fig3(ss, sd)),
        ("Fig4", lambda: build_fig4(ss, sd)),
        ("Fig5", lambda: build_fig5(ss, sd)),
        ("Fig6", lambda: build_fig6(ss, sd)),
    ]:
        t1 = time.time()
        aud = fn()
        audits[name] = aud
        print(
            f"  [{name}] {aud['width_mm']:.1f}×{aud['height_mm']:.1f} mm | "
            f"clipped={aud['clipped_words_count']} | overlaps={aud['overlapping_text_boxes_count']} | "
            f"passed={aud['passed']} ({time.time()-t1:.1f}s)",
            flush=True,
        )
        if not aud["passed"]:
            print(f"    DETAILS {name}: clipped={aud['clipped_words'][:5]} overlaps={aud['overlapping_text_boxes'][:5]}", flush=True)

    with open(CACHE_DIR / "source_data_main_6figs.pkl", "wb") as f:
        pickle.dump(sd, f)
    with open(CACHE_DIR / "audit_main_6figs.json", "w", encoding="utf-8") as f:
        json.dump(audits, f, indent=2)

    print(f"=== All 6 Main Figures completed in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
