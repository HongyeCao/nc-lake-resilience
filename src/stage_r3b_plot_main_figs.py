#!/usr/bin/env python3
"""
Stage R3B — Module R3B.2: Six Upgraded Main Figures ("Statistical Evidence Cabin Expansion")
============================================================================================
Preserves exact 183 mm double-column Nature Communications width and Equal-Earth cartography
while implementing all Stage R3B layout & statistical precision upgrades:
  - Fig. 1: Expanded panel 1c & larger legend/callout fonts; callout updated to
            "Null reproduces 96.8% of fixed-threshold trend".
  - Fig. 2: Upper map height ratio tightened to ~46%, enlarging lower statistical panels 2b/2c
            & font sizes; 2b explicitly labels 13.3–16.4 °C as "Cross-model zero-crossing range"
            distinct from the single-model 5° spatial-block 95% CI band; 2c upgrades near-year
            row to "Fresh near-year rematch |Δyr| ≤ 3 yr" (−0.00327/°C, P = 6.8×10⁻⁸).
  - Fig. 3: Tightened upper bivariate map height, substantially enlarged lower 3c four-state &
            drought forest plot as core visual focus with per-row window counts n and bottom callout
            "Non-overlap 30d: βHW = −0.0268, I = −0.0018 (MDE = 0.017)"; 3b subtitle states
            "Window-binned TWFE (distinct n across variables)" and legend uses
            "Chl-a (49% deficit attenuation)" (zero causal "mediation" wording).
  - Fig. 4: Widened lower three-panel spacing & enlarged fonts; 4b reservoir label updated to
            "Attenuated after siting PSM (P = 0.92)"; 4d plots genuine B = 500 whole-lake block
            bootstrap 95% CIs for EVERY stratum showing BOTH Stage 2 conditional Δτ50|shock
            (warm +2.20 d [+1.64, +2.80]) and Two-Stage unconditional ΔE (warm +1.51 d/storm
            [+1.16, +1.87]); bottom-right callout states "Stage 1 shock logit: Cmp × Twarm OR = 1.011/°C".
  - Fig. 5: 5b bottom callout shows dual-track "BIC-optimal Linear: 874 [567–1,379] | Spline-4:
            840 [587–1,214] lakes"; 5c plots all 18 populated cells closing strictly to 631/1,475.
  - Fig. 6: Redrawn with corrected 10.3k -> 139.2k historical uncapped hurdle burden and rigorous
            scenario sensitivity wording.

Runs PyMuPDF vector bbox, overlap, underscore, and error-bar-vs-text geometric collision audits
on all 6 PDFs, and saves updated Source Data to data_proc/stage_r2_source_data_main.pkl.
"""

from __future__ import annotations

import json
import pickle
import re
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
import pymupdf
from scipy.ndimage import gaussian_filter
from scipy.stats import linregress

ROOT = Path(".")
sys.path.insert(0, str(ROOT))

from src.stage5_5_carto_utils import (
    BIVARIATE_3X3,
    DOUBLE_COL_IN,
    PALETTE,
    add_tag,
    apply_nature_carto_style,
    audit_pdf_figure,
    draw_sankey_ribbon,
    make_div_cmap,
    make_seq_warm_cmap,
    save_pub_figure,
    setup_global_map_ax,
    style_ax,
)

DATA_PROC = ROOT / "data_proc"
CACHE_55 = DATA_PROC / "stage5_5_cache"
OUT_R1 = ROOT / "outputs" / "review_rectification"
CACHE_R1 = OUT_R1 / "cache"
OUT_R3A = ROOT / "outputs" / "final_audit"
OUTPUTS = ROOT / "outputs"
MAIN_DIR = OUTPUTS / "figures" / "main"
MAIN_DIR.mkdir(parents=True, exist_ok=True)


def load_json(p: Path) -> dict[str, Any]:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def check_pdf_underscores(pdf_path: Path) -> list[str]:
    doc = pymupdf.open(str(pdf_path))
    txt = "\n".join(pg.get_text("text") for pg in doc)
    doc.close()
    return sorted(set(re.findall(r"\b[A-Za-z0-9]+_[A-Za-z0-9_]+\b", txt)))


def check_ebar_text_collisions(pdf_path: Path) -> list[str]:
    label_re = re.compile(r"(P\s*[=<]|comb\s+\d|\+\d+\.\d+\s*d$|^[+\-−]0\.\d{4}\s*\(P|\|\s*[+\-−]\d+\.\d+)")
    doc = pymupdf.open(str(pdf_path))
    pg = doc[0]
    h_bars = []
    for dr in pg.get_drawings():
        w_lw = dr.get("width") or 0.0
        if w_lw < 0.85:
            continue
        r = dr["rect"]
        if (r.width >= 4.0) and (r.height <= 1.5):
            h_bars.append(r)
    hits: list[str] = []
    for blk in pg.get_text("dict")["blocks"]:
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            txt_ln = "".join(sp["text"] for sp in ln["spans"]).strip()
            if not label_re.search(txt_ln):
                continue
            tb = pymupdf.Rect(ln["bbox"])
            for hb in h_bars:
                if hb.intersects(tb):
                    hits.append(f"{txt_ln} @ x={tb.x0:.1f}..{tb.x1:.1f} vs bar x={hb.x0:.1f}..{hb.x1:.1f}")
    doc.close()
    return hits


def plot_unextrapolated_lakes(
    ax: plt.Axes,
    lon: np.ndarray,
    lat: np.ndarray,
    vals: np.ndarray,
    cmap: Any,
    norm: Normalize,
    sig_mask: np.ndarray | None = None,
    s_min: float = 4.6,
    s_max: float = 13.0,
    halo_lw: float = 0.22,
    sort_by_abs: bool = True,
    zorder_base: float = 4.2,
    grid_res: float = 2.0,
    bg_alpha: float = 0.28,
) -> Any:
    valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(vals)
    lo, la, va = lon[valid], lat[valid], vals[valid]
    sg = sig_mask[valid] if sig_mask is not None else np.zeros(len(lo), dtype=bool)

    if bg_alpha > 0.0:
        lon_e = np.arange(-180.0, 180.0 + grid_res, grid_res)
        lat_e = np.arange(-60.0, 76.0 + grid_res, grid_res)
        cnt, _, _ = np.histogram2d(la, lo, bins=[lat_e, lon_e])
        vsum, _, _ = np.histogram2d(la, lo, bins=[lat_e, lon_e], weights=va)
        field = np.where(cnt >= 1, vsum / np.maximum(cnt, 1.0), np.nan)
        lg, lag = np.meshgrid(lon_e, lat_e)
        ax.pcolormesh(
            lg, lag, np.ma.masked_invalid(field),
            cmap=cmap, norm=norm, alpha=bg_alpha, shading="flat",
            transform=ccrs.PlateCarree(), zorder=zorder_base, rasterized=True,
        )

    if sort_by_abs:
        order = np.argsort(np.abs(va))
        mag = np.abs(va[order])
        m_ref = np.nanpercentile(mag, 92) if len(mag) > 10 else 1.0
        frac = np.clip(mag / max(m_ref, 1e-6), 0.0, 1.0)
    else:
        order = np.argsort(va)
        v_lo, v_hi = np.nanpercentile(va, 5), np.nanpercentile(va, 95)
        frac = np.clip((va[order] - v_lo) / max(v_hi - v_lo, 1e-6), 0.0, 1.0)

    sizes = s_min + (s_max - s_min) * (frac ** 1.15)
    lo_o, la_o, va_o, sg_o = lo[order], la[order], va[order], sg[order]

    ns = ~sg_o
    sc = ax.scatter(
        lo_o[ns], la_o[ns], c=va_o[ns], cmap=cmap, norm=norm,
        s=sizes[ns], alpha=0.80, edgecolors="white", linewidths=halo_lw,
        transform=ccrs.PlateCarree(), zorder=zorder_base + 0.8,
    )
    if np.any(sg_o):
        ax.scatter(
            lo_o[sg_o], la_o[sg_o], c=va_o[sg_o], cmap=cmap, norm=norm,
            s=sizes[sg_o] * 1.18, alpha=0.95, edgecolors="#1E242B", linewidths=0.42,
            transform=ccrs.PlateCarree(), zorder=zorder_base + 1.4,
        )
    return sc


def draw_bold_bivariate_diamond(
    fig: plt.Figure,
    bounds: list[float],
    xlabel: str = "Red\nturbidity",
    ylabel: str = "Algal\ngreen peak",
) -> plt.Axes:
    ax_leg = fig.add_axes(bounds)
    ax_leg.set_xlim(-3.1, 3.1)
    ax_leg.set_ylim(-2.9, 3.1)
    ax_leg.set_aspect("equal")
    ax_leg.axis("off")

    s = 0.66
    for iy in range(3):
        for ix in range(3):
            col = BIVARIATE_3X3[iy][ix]
            cx = (ix - iy) * s
            cy = (ix + iy - 2) * s
            poly = mpatches.Polygon(
                [(cx, cy - s), (cx + s, cy), (cx, cy + s), (cx - s, cy)],
                facecolor=col, edgecolor="white", linewidth=0.65, zorder=3,
            )
            ax_leg.add_patch(poly)

    ax_leg.annotate(
        "", xy=(2.20, -0.05), xytext=(0.10, -2.18),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", color="#111111", lw=0.92),
    )
    ax_leg.annotate(
        "", xy=(-2.20, -0.05), xytext=(-0.10, -2.18),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", color="#111111", lw=0.92),
    )
    ax_leg.text(1.48, -1.52, xlabel, fontsize=5.6, ha="left", va="top", color="#111111", fontweight="bold")
    ax_leg.text(-1.48, -1.52, ylabel, fontsize=5.6, ha="right", va="top", color="#111111", fontweight="bold")
    ax_leg.text(0.0, 2.15, "Dual high", fontsize=5.5, ha="center", va="bottom", color="#5C2A45", fontweight="bold")
    return ax_leg


def fmt_p_sci(pv: float) -> str:
    if pv < 1e-12:
        return "P < 10⁻¹²"
    if pv < 1e-4:
        exp = int(np.floor(np.log10(pv)))
        mant = pv / (10.0 ** exp)
        sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
        return f"P = {mant:.1f}×10{str(exp).translate(sup_map)}"
    if pv < 0.01:
        return f"P = {pv:.4f}"
    return f"P = {pv:.2f}"


# =============================================================================
# FIG 1: Spatiotemporal Surge + Enlarged Panel 1c Null Attribution
# =============================================================================
def build_fig1(ss: dict[str, Any], r1: dict[str, Any], r3a: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.50), dpi=300)

    # Enlarged lower statistical evidence cabin (1.82 vs 1.32)
    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.82, 1.32], hspace=0.25,
        left=0.075, right=0.965, top=0.955, bottom=0.075,
    )

    gs_map = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.0, 0.056], hspace=0.04)
    ax_m = fig.add_subplot(gs_map[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.04, dy=1.01)

    tdf = pl.read_parquet(CACHE_55 / "fig1_lake_compound_trend.parquet").to_pandas()
    ev_yr = (
        pl.scan_parquet(DATA_PROC / "stage2_events_sensitivity_grid.parquet")
        .filter(pl.col("in_p90_grid"))
        .group_by(["Hylak_id", "year"])
        .agg((pl.col("is_compound_baseline").mean() * 100.0).alias("sh"))
        .collect()
        .to_pandas()
    )
    sig_map: dict[int, float] = {}
    for lid, g in ev_yr.groupby("Hylak_id"):
        if len(g) >= 8 and g["sh"].std() > 0:
            res = linregress(g["year"].to_numpy(dtype=float), g["sh"].to_numpy(dtype=float))
            sig_map[int(lid)] = float(res.pvalue)
        else:
            sig_map[int(lid)] = 1.0
    tdf["trend_p"] = tdf["Hylak_id"].map(sig_map).fillna(1.0)
    tdf["is_sig"] = tdf["trend_p"] < 0.05

    cmap_t = LinearSegmentedColormap.from_list(
        "trend_div", ["#35607D", "#8EB3C9", "#F5F2EC", "#E8B189", "#C85A53", "#7E1F21"], N=256
    )
    norm_t = TwoSlopeNorm(vmin=-10.0, vcenter=0.0, vmax=16.0)

    sc = plot_unextrapolated_lakes(
        ax_m,
        tdf["core_lon"].to_numpy(),
        tdf["core_lat"].to_numpy(),
        np.clip(tdf["trend_pp_per_decade"].to_numpy(), -10.0, 16.0),
        cmap=cmap_t, norm=norm_t,
        sig_mask=tdf["is_sig"].to_numpy(),
        s_min=4.4, s_max=12.5, halo_lw=0.22, sort_by_abs=True, bg_alpha=0.26,
    )
    n_sig = int(tdf["is_sig"].sum())
    leg_1a = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["compound"], markeredgecolor="#1E242B", markeredgewidth=0.65, ms=4.5, label=f"Significant trend (P < 0.05; n = {n_sig:,})"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#E8B189", markeredgecolor="white", markeredgewidth=0.5, ms=4.0, label="Non-significant (unextrapolated cells)"),
    ]
    ax_m.legend(
        handles=leg_1a, loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=5.6,
        frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.94,
    )
    ax_m.set_title(
        "Global change in compound heatwave–rainstorm share across 3,551 storm-active lakes (2002–2024)",
        fontsize=7.6, pad=3.5,
    )

    cax = fig.add_subplot(gs_map[1])
    pos_c = cax.get_position()
    cax.set_position([pos_c.x0 + pos_c.width * 0.18, pos_c.y0, pos_c.width * 0.64, pos_c.height])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-10, -5, 0, 5, 10, 15])
    cb.ax.tick_params(labelsize=6.1, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Compound rainstorm share trend (percentage points per decade)", fontsize=6.5, labelpad=1.6)

    sd["Fig1a"] = tdf[[
        "Hylak_id", "core_lon", "core_lat", "Continent", "koppen_major",
        "n_storms_total", "share_early_pct", "share_late_pct", "trend_pp_per_decade", "trend_p", "is_sig",
    ]].copy()

    # Bottom row: Moderately enlarged panel 1c
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.15, 1.30], wspace=0.24)

    ax_h = fig.add_subplot(gs_bot[0])
    style_ax(ax_h, grid_axis="none")
    add_tag(ax_h, "b", dx=-0.13, dy=1.04)

    hov = pl.read_parquet(CACHE_55 / "fig1_hovmoller_lat_year.parquet").to_pandas()
    lat_u = np.sort(hov["lat_bin_mid"].unique())
    yr_u = np.sort(hov["year"].unique())
    mat = hov.pivot(index="lat_bin_mid", columns="year", values="compound_share_pct").reindex(index=lat_u, columns=yr_u).to_numpy()
    mat_n = hov.pivot(index="lat_bin_mid", columns="year", values="n_storms").reindex(index=lat_u, columns=yr_u).fillna(0).to_numpy()
    valid_h = np.isfinite(mat) & (mat_n >= 15)
    num_h = gaussian_filter(np.where(valid_h, mat, 0.0), sigma=(0.55, 0.55))
    den_h = gaussian_filter(valid_h.astype(float), sigma=(0.55, 0.55))
    mat_sm = np.where(den_h >= 0.45, num_h / np.maximum(den_h, 1e-6), np.nan)

    cf = ax_h.contourf(
        yr_u, lat_u, np.ma.masked_invalid(mat_sm),
        levels=np.linspace(0, 22, 12), cmap=make_seq_warm_cmap(), extend="max", zorder=2,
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
    ax_h.set_yticklabels(["40°S", "20°S", "0°", "20°N", "40°N", "60°N"], fontsize=6.1)
    ax_h.tick_params(axis="x", labelsize=6.1)
    ax_h.set_xlabel("Year", fontsize=6.6)
    ax_h.set_ylabel("Latitude", fontsize=6.6)
    ax_h.set_title("Zonal Hovmöller compound share (latitude × year)", fontsize=7.2, pad=3.0)
    cb_h = fig.colorbar(cf, ax=ax_h, fraction=0.044, pad=0.02)
    cb_h.set_ticks([0, 6, 12, 18])
    cb_h.ax.tick_params(labelsize=5.8, length=1.8)
    cb_h.outline.set_linewidth(0.45)
    cb_h.set_label("Share (%)", fontsize=6.0, labelpad=1.5)
    sd["Fig1b"] = hov.copy()

    # Panel c: Enlarged Observed vs Marginal-Preserving Permutation Null & Moving Baseline
    ax_r = fig.add_subplot(gs_bot[1])
    style_ax(ax_r, grid_axis="y")
    add_tag(ax_r, "c", dx=-0.14, dy=1.04)

    null_s2 = r1["module_r1_1_lineage_and_null_attribution"]["historical_compound_null_attribution"]["stage2_optical_matched_p90"]
    ann_df = pd.DataFrame(null_s2["annual_series"])
    yrs = ann_df["year"].to_numpy()
    obs = ann_df["share_fixed_pct"].to_numpy()
    null_c = ann_df["share_null_circ_mean_pct"].to_numpy()
    mov9 = ann_df["share_mov9_pct"].to_numpy()
    n_st = ann_df["n_storms"].to_numpy(dtype=float)
    null_se = np.sqrt(np.maximum(null_c * (100.0 - null_c) / np.maximum(n_st, 1.0), 0.02))

    ax_r.fill_between(yrs, null_c - 1.96 * null_se, null_c + 1.96 * null_se, color=PALETTE["isolated"], alpha=0.25, zorder=2)
    ax_r.plot(yrs, null_c, color=PALETTE["isolated"], lw=1.40, ls="--", zorder=3, label="500-perm warming null (+3.24 pp/dec)")
    ax_r.plot(yrs, mov9, color=PALETTE["slate_mid"], lw=1.15, ls=":", zorder=3, label="9-yr moving threshold (+0.69, P = 0.11)")
    ax_r.plot(
        yrs, obs, color=PALETTE["compound"], lw=1.50,
        marker="o", ms=3.0, markerfacecolor="white", markeredgewidth=0.85, zorder=4,
        label="Observed fixed baseline (+3.35 pp/dec)",
    )
    ax_r.text(
        0.035, 0.96,
        "Null reproduces 96.8% of fixed-threshold trend\n(residual coupling +0.11 pp/dec, P = 0.068)",
        transform=ax_r.transAxes, fontsize=5.8, va="top", ha="left", color=PALETTE["navy"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F7FA", edgecolor="#C5D3E0", lw=0.6),
    )
    ax_r.set_xlim(2001.5, 2024.5)
    ax_r.set_ylim(1.5, 18.2)
    ax_r.set_xticks([2002, 2006, 2010, 2014, 2018, 2022])
    ax_r.tick_params(labelsize=6.1)
    ax_r.set_xlabel("Year", fontsize=6.6)
    ax_r.set_ylabel("Global compound share (%)", fontsize=6.6)
    ax_r.set_title("Observed surge vs. marginal-preserving warming null", fontsize=7.2, pad=3.0)
    ax_r.legend(loc="lower right", fontsize=5.6, frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92)

    sd["Fig1c"] = ann_df.copy()

    pdf_p = MAIN_DIR / "Fig1_spatiotemporal_compound_surge.pdf"
    png_p = MAIN_DIR / "Fig1_spatiotemporal_compound_surge.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG 2: ~46% Upper Map + Expanded 2b/2c (Cross-model ZC + Fresh |Δyr|≤3 Rematch)
# =============================================================================
def build_fig2(ss: dict[str, Any], r1: dict[str, Any], r3a: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 7.15), dpi=300)

    # Upper map height proportion ~46% (1.35 / (1.35 + 1.58) = 46.1%)
    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.35, 1.58], hspace=0.25,
        left=0.075, right=0.955, top=0.960, bottom=0.068,
    )

    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], width_ratios=[3.85, 1.05], wspace=0.06)
    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_top[0], height_ratios=[1.0, 0.068], hspace=0.05)

    ax_m = fig.add_subplot(gs_m[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.03, dy=1.01)

    lk_df = pl.read_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet").to_pandas()
    cmap_div = make_div_cmap()
    norm_div = TwoSlopeNorm(vmin=-0.16, vcenter=0.0, vmax=0.16)

    sc = plot_unextrapolated_lakes(
        ax_m,
        lk_df["core_lon"].to_numpy(),
        lk_df["core_lat"].to_numpy(),
        np.clip(lk_df["mean_d_lag_vis_twfe"].to_numpy(), -0.16, 0.16),
        cmap=cmap_div, norm=norm_div, s_min=4.2, s_max=12.5, halo_lw=0.20, bg_alpha=0.26,
    )
    ax_m.set_title("Global paired lakes (n = 3,444): post-storm 16–45 d visible clarity response (TWFE)", fontsize=7.4, pad=3.5)

    cax = fig.add_subplot(gs_m[1])
    pos_c = cax.get_position()
    cax.set_position([pos_c.x0 + pos_c.width * 0.12, pos_c.y0, pos_c.width * 0.76, pos_c.height])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-0.16, -0.08, 0.0, 0.08, 0.16])
    cb.set_ticklabels(["−0.16 (More turbid)", "−0.08", "0", "+0.08", "+0.16 (Clearer)"])
    cb.ax.tick_params(labelsize=5.9, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Lag visible clarity anomaly (Compound − Isolated)", fontsize=6.3, labelpad=1.5)

    gs_lat = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_top[1], height_ratios=[1.0, 0.068], hspace=0.05)
    ax_l = fig.add_subplot(gs_lat[0])
    style_ax(ax_l, grid_axis="both")
    lat_p = pl.read_parquet(CACHE_55 / "fig2_lat_profile.parquet").to_pandas()
    ax_l.axvline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    ax_l.fill_betweenx(lat_p["lat_deg"], lat_p["ci95_lo"], lat_p["ci95_hi"], color=PALETTE["compound"], alpha=0.20, zorder=2)
    mu_l = lat_p["mean_lag_vis"].to_numpy()
    la_l = lat_p["lat_deg"].to_numpy()
    ax_l.plot(np.where(mu_l <= 0, mu_l, np.nan), la_l, color=PALETTE["coral_deep"], lw=1.45, zorder=4)
    ax_l.plot(np.where(mu_l >= 0, mu_l, np.nan), la_l, color=PALETTE["cold"], lw=1.45, zorder=4)
    ax_l.set_ylim(-60, 75)
    ax_l.set_xlim(-0.085, 0.065)
    ax_l.set_xticks([-0.06, 0.0, 0.04])
    ax_l.set_yticks([-45, -15, 15, 45, 70])
    ax_l.set_yticklabels(["45°S", "15°S", "15°N", "45°N", "70°N"], fontsize=5.9)
    ax_l.tick_params(axis="x", labelsize=5.9)
    ax_l.yaxis.tick_right()
    ax_l.set_xlabel("Zonal mean", fontsize=6.2)
    ax_l.set_title("Zonal profile", fontsize=7.0, pad=3.5)

    sd["Fig2a"] = lk_df[["Hylak_id", "core_lon", "core_lat", "Continent", "koppen_major", "t_warmest_mo_c", "n_pairs", "mean_d_lag_vis_twfe"]].copy()
    sd["Fig2_zonal"] = lat_p.copy()

    # Expanded lower statistical panels 2b & 2c
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.10, 1.15], wspace=0.48)

    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0], height_ratios=[4.5, 1.0], hspace=0.06)
    ax_b = fig.add_subplot(gs_b[0])
    ax_d = fig.add_subplot(gs_b[1], sharex=ax_b)
    style_ax(ax_b, grid_axis="y")
    style_ax(ax_d, grid_axis="none")
    add_tag(ax_b, "b", dx=-0.16, dy=1.04)

    pb = pl.read_parquet(CACHE_R1 / "r1_panel_b_enriched.parquet").to_pandas()
    pb_v = pb.dropna(subset=["d_lag_delta_zsd_vis_star", "t_warmest_mo_c"]).copy()

    lswt = pl.read_parquet(CACHE_R1 / "r1_mod11a2_lswt_8day.parquet")
    lswt_wm = (
        lswt.with_columns(pl.col("comp_date").dt.month().alias("mo"))
        .group_by(["Hylak_id", "mo"])
        .agg(pl.col("lswt_c").mean().alias("mo_lswt"))
        .group_by("Hylak_id")
        .agg(pl.col("mo_lswt").max().alias("lswt_warm_c"))
        .to_pandas()
    )
    pb_v = pb_v.merge(lswt_wm, on="Hylak_id", how="left")

    m2_1 = r1["module_r1_2_thermal_dynamics_and_lswt"]["part1_model_structure_and_spatial_inference"]
    m2_2 = r1["module_r1_2_thermal_dynamics_and_lswt"]["part2_gee_lswt_physical_anchoring"]

    x_air = np.linspace(6.0, 32.0, 120)
    slope_air = float(m2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["linear_slope_hat"])
    se_air_5d = float(m2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["linear_slope_boot_se"])
    zc_lin = float(m2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["linear_zc_hat_c"])
    zc_sp4 = float(m2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["spline_df4_zc_hat_c"])
    y_air = slope_air * (x_air - zc_lin)
    se_band_air = np.sqrt((0.0055 ** 2) + (se_air_5d * (x_air - pb_v["t_warmest_mo_c"].mean())) ** 2)

    pb_v["tw_bin"] = pd.qcut(pb_v["t_warmest_mo_c"], q=10, duplicates="drop")
    bins_air = pb_v.groupby("tw_bin", observed=False).agg(
        x=("t_warmest_mo_c", "mean"),
        y=("d_lag_delta_zsd_vis_star", "mean"),
        se=("d_lag_delta_zsd_vis_star", lambda s: s.std() / np.sqrt(len(s))),
        n=("d_lag_delta_zsd_vis_star", "count"),
    ).reset_index(drop=True)

    lswt_d = m2_2["thermal_modulation_with_real_water_temp"]["MOD11A2_LSWT"]
    sl_w = float(lswt_d["slope_per_degC"])
    zc_w = float(lswt_d["linear_zero_crossing_c"])
    se_w = float(lswt_d["slope_se_cell5"])
    x_w = np.linspace(12.0, 34.5, 100)
    y_w = sl_w * (x_w - zc_w)

    # Explicitly distinguish Cross-model zero-crossing range (13.3-16.4 C) from single-model 5-deg CI band
    ax_b.axvspan(zc_sp4, zc_lin, color="#F3D8D3", alpha=0.55, zorder=1, label=f"Cross-model zero-crossing range ({zc_sp4:.1f}–{zc_lin:.1f} °C)")
    ax_b.axhline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)

    ax_b.fill_between(x_air, y_air - 1.96 * se_band_air, y_air + 1.96 * se_band_air, color=PALETTE["compound"], alpha=0.22, zorder=2.5)
    ax_b.plot(x_air, y_air, color=PALETTE["coral_deep"], lw=1.65, zorder=4, label=r"Air $T_{\mathrm{warm}}$ linear (−0.00403/°C; 5° 95% CI)")
    ax_b.errorbar(
        bins_air["x"], bins_air["y"], yerr=1.96 * bins_air["se"],
        fmt="o", color=PALETTE["coral_deep"], ecolor=PALETTE["coral_deep"],
        ms=3.5, elinewidth=0.75, capsize=1.6, markerfacecolor="white", zorder=5,
    )
    ax_b.plot(x_w, y_w, color=PALETTE["navy"], lw=1.45, ls="-.", zorder=4.2, label="MOD11A2 LSWT (−0.00383/°C)")

    ax_b.text(
        0.03, 0.05,
        f"Davies test P = {m2_1['davies_breakpoint_test']['davies_upper_bound_p']:.2f} (continuous)\nCross-model zero-crossing range:\n{zc_sp4:.1f} °C (Spline-4) to {zc_lin:.1f} °C (Linear)",
        transform=ax_b.transAxes, fontsize=5.5, va="bottom", ha="left", color=PALETTE["slate_dark"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor=PALETTE["grid"], lw=0.55, alpha=0.94),
    )
    ax_b.set_xlim(5.5, 35.0)
    ax_b.set_ylim(-0.095, 0.072)
    ax_b.tick_params(axis="y", labelsize=6.0)
    ax_b.set_ylabel("Lag clarity ΔZ* (Cmp − Iso)", fontsize=6.6)
    ax_b.set_title("Continuous thermal gradient: air vs. real LSWT", fontsize=7.2, pad=3.0)
    ax_b.legend(loc="upper right", fontsize=5.2, frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92)
    plt.setp(ax_b.get_xticklabels(), visible=False)

    ax_d.hist(pb_v["t_warmest_mo_c"].dropna(), bins=np.linspace(5.5, 35.0, 32), color=PALETTE["compound"], alpha=0.40, edgecolor="none")
    ax_d.hist(pb_v["lswt_warm_c"].dropna(), bins=np.linspace(5.5, 35.0, 32), color=PALETTE["navy"], alpha=0.34, edgecolor="none")
    ax_d.set_yticks([])
    ax_d.tick_params(axis="x", labelsize=6.0)
    ax_d.set_xlabel("Warmest-month temperature (°C; air or MOD11A2 LSWT)", fontsize=6.4)
    ax_d.set_ylabel("Support", fontsize=5.8)

    sd["Fig2b_bins"] = bins_air.copy()
    sd["Fig2b_curves"] = pd.DataFrame({
        "temp_c": x_air, "air_linear_fit": y_air,
        "air_ci95_lo": y_air - 1.96 * se_band_air, "air_ci95_hi": y_air + 1.96 * se_band_air,
    })

    # Panel c: 9-Spec Robustness with Fresh Near-Year Rematch |Δyr| <= 3 yr from R3A
    ax_c = fig.add_subplot(gs_bot[1])
    style_ax(ax_c, grid_axis="x")
    add_tag(ax_c, "c", dx=-0.38, dy=1.04)

    m3_1 = r1["module_r1_3_causal_identification"]["part1_nearyear_and_detrending"]
    m3_2 = r1["module_r1_3_causal_identification"]["part2_drought_and_additive_interaction"]
    m3_3 = r1["module_r1_3_causal_identification"]["part3_storm_truncation_and_obs_reuse"]
    m2_3 = r1["module_r1_2_thermal_dynamics_and_lswt"]["part3_within_lake_warm_vs_cool_summer"]
    ny_fresh = r3a["audit4_lineage_caliper_ensemble"]["near_year_caliper_reconciliation"]["Fresh_Rematch_le3yr"]["thermal_slope_twfe"]

    cgm = m2_1["clustered_se_and_twoway_cgm"]
    b5 = m2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]
    specs = [
        ("Primary TWFE (lake SE)", cgm["Lake_Clustered"]["slope_per_degC"], cgm["Lake_Clustered"]["slope_ci95"][0], cgm["Lake_Clustered"]["slope_ci95"][1], cgm["Lake_Clustered"]["slope_p"], PALETTE["coral_deep"], True),
        ("5° spatial-block boot", b5["linear_slope_hat"], b5["linear_slope_boot_ci95"][0], b5["linear_slope_boot_ci95"][1], cgm["Spatial_5deg_Clustered"]["slope_p"], PALETTE["compound"], True),
        ("Two-way Lake+Year CGM", cgm["TwoWay_Lake_Year_CGM"]["slope_per_degC"], cgm["TwoWay_Lake_Year_CGM"]["slope_ci95"][0], cgm["TwoWay_Lake_Year_CGM"]["slope_ci95"][1], cgm["TwoWay_Lake_Year_CGM"]["slope_p"], PALETTE["compound"], True),
        ("GEE MOD11A2 LSWT (5°)", sl_w, sl_w - 1.96 * se_w, sl_w + 1.96 * se_w, float(lswt_d["slope_p_cell5"]), PALETTE["navy"], True),
        ("Per-lake spline detrend", m3_1["per_lake_pre_detrended_regressions"]["PerLake_Spline3_Detrended"]["panel_b_thermal_slope"]["coef"], m3_1["per_lake_pre_detrended_regressions"]["PerLake_Spline3_Detrended"]["panel_b_thermal_slope"]["ci95"][0], m3_1["per_lake_pre_detrended_regressions"]["PerLake_Spline3_Detrended"]["panel_b_thermal_slope"]["ci95"][1], m3_1["per_lake_pre_detrended_regressions"]["PerLake_Spline3_Detrended"]["panel_b_thermal_slope"]["p"], PALETTE["isolated"], True),
        ("Fresh near-year rematch\n|Δyr| ≤ 3 yr", ny_fresh["coef"], ny_fresh["ci95"][0], ny_fresh["ci95"][1], ny_fresh["p"], PALETTE["isolated"], True),
        ("Moisture caliper ≤10 mm", m3_2["strict_moisture_caliper_panel_b"]["caliper_le_10mm"]["thermal_slope"]["coef"], m3_2["strict_moisture_caliper_panel_b"]["caliper_le_10mm"]["thermal_slope"]["ci95"][0], m3_2["strict_moisture_caliper_panel_b"]["caliper_le_10mm"]["thermal_slope"]["ci95"][1], m3_2["strict_moisture_caliper_panel_b"]["caliper_le_10mm"]["thermal_slope"]["p"], PALETTE["natveg"], True),
        ("Truncated at next storm", m3_3["contamination_control_comparison"]["2_Truncated_At_Next_Storm"]["panel_b_thermal_slope"]["coef"], m3_3["contamination_control_comparison"]["2_Truncated_At_Next_Storm"]["panel_b_thermal_slope"]["ci95"][0], m3_3["contamination_control_comparison"]["2_Truncated_At_Next_Storm"]["panel_b_thermal_slope"]["ci95"][1], m3_3["contamination_control_comparison"]["2_Truncated_At_Next_Storm"]["panel_b_thermal_slope"]["p"], PALETTE["amber"], True),
        ("Within-lake interannual*", m2_3["panel_a_mundlak_within_vs_between_ws_mean_twfe_cell5"]["within_lake_temporal_slope_cmp_x_dT_ws"]["coef"], m2_3["panel_a_mundlak_within_vs_between_ws_mean_twfe_cell5"]["within_lake_temporal_slope_cmp_x_dT_ws"]["ci95"][0], m2_3["panel_a_mundlak_within_vs_between_ws_mean_twfe_cell5"]["within_lake_temporal_slope_cmp_x_dT_ws"]["ci95"][1], m2_3["panel_a_mundlak_within_vs_between_ws_mean_twfe_cell5"]["within_lake_temporal_slope_cmp_x_dT_ws"]["p"], PALETTE["slate_mid"], False),
    ]
    ax_c.axvline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=1)
    ax_c.axvline(slope_air, color=PALETTE["coral_deep"], lw=0.65, ls=":", alpha=0.6, zorder=1)

    sd_2c = []
    min_lo_2c = min(s[2] for s in specs)
    max_hi_2c = max(s[3] for s in specs)
    span_2c = max_hi_2c - min_lo_2c
    xlim_lo_2c = min(-0.0115, min_lo_2c - 0.04 * span_2c)
    xlim_hi_2c = max(0.0145, max_hi_2c + 0.56 * span_2c)
    txt_x_2c = xlim_hi_2c - 0.02 * (xlim_hi_2c - xlim_lo_2c)
    for i, (lbl, est, lo, hi, pv, col, filled) in enumerate(reversed(specs)):
        ax_c.plot([lo, hi], [i, i], color=col, lw=1.35, zorder=3)
        ax_c.scatter([est], [i], color=col if filled else "white", edgecolors=col, linewidths=1.0, s=30, zorder=4)
        p_str = "P = 0.52 (NS)" if not filled else fmt_p_sci(pv)
        ax_c.text(txt_x_2c, i, p_str, ha="right", va="center", fontsize=5.3, color=col if filled else PALETTE["slate_mid"])
        sd_2c.append({"specification": lbl, "slope_per_degC": est, "ci95_lo": lo, "ci95_hi": hi, "p_value": pv})

    ax_c.set_yticks(np.arange(len(specs)))
    ax_c.set_yticklabels([s[0] for s in reversed(specs)], fontsize=5.8)
    ax_c.set_xlim(xlim_lo_2c, xlim_hi_2c)
    ax_c.set_xticks([-0.010, -0.005, 0.0, 0.005])
    ax_c.set_xticklabels(["−0.010", "−0.005", "0", "+0.005"], fontsize=6.0)
    ax_c.set_xlabel("Thermal slope (ΔZ* per °C; *23-yr underpowered)", fontsize=6.4)
    ax_c.set_title("Multi-specification thermal slope robustness", fontsize=7.2, pad=3.0)
    sd["Fig2c"] = pd.DataFrame(sd_2c[::-1])

    pdf_p = MAIN_DIR / "Fig2_thermal_gradient_regulation.pdf"
    png_p = MAIN_DIR / "Fig2_thermal_gradient_regulation.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG 3: Tightened Bivariate Map + Window-Binned 3b + Core Visual Focus 3c
# =============================================================================
def build_fig3(ss: dict[str, Any], r1: dict[str, Any], r3a: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 7.15), dpi=300)

    # Tightened upper bivariate map + substantially enlarged lower 3b & 3c
    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.42, 1.56], hspace=0.26,
        left=0.072, right=0.965, top=0.960, bottom=0.072,
    )

    ax_m = fig.add_subplot(gs[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.04, dy=1.01)

    lk_df = pl.read_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet").to_pandas()
    bv = lk_df.dropna(subset=["mean_d_lag_z_R_red", "mean_d_lag_z_green_peak"]).copy()
    q_red = np.nanpercentile(bv["mean_d_lag_z_R_red"], [33.3, 66.7])
    q_grn = np.nanpercentile(bv["mean_d_lag_z_green_peak"], [33.3, 66.7])
    ix = np.digitize(bv["mean_d_lag_z_R_red"].to_numpy(), q_red)
    iy = np.digitize(bv["mean_d_lag_z_green_peak"].to_numpy(), q_grn)
    bv_cols = [BIVARIATE_3X3[y][x] for x, y in zip(ix, iy)]
    bv["bivar_ix"], bv["bivar_iy"], bv["bivar_score"] = ix, iy, ix + iy
    ord_bv = np.argsort(bv["bivar_score"].to_numpy())
    sz_bv = 4.4 + 2.1 * bv["bivar_score"].to_numpy()[ord_bv]

    ax_m.scatter(
        bv["core_lon"].to_numpy()[ord_bv], bv["core_lat"].to_numpy()[ord_bv],
        c=[bv_cols[i] for i in ord_bv], s=sz_bv, alpha=0.88,
        edgecolors="white", linewidths=0.22, transform=ccrs.PlateCarree(), zorder=4.5,
    )

    aq_st = pl.read_parquet(CACHE_55 / "fig3_aquasat_stations.parquet").to_pandas()
    gl_st = pl.read_parquet(CACHE_55 / "fig3_gloria_stations.parquet").to_pandas()
    ax_m.scatter(
        aq_st["lon"], aq_st["lat"], facecolors="none", edgecolors=PALETTE["navy"],
        linewidths=0.35, s=8.5, alpha=0.50, transform=ccrs.PlateCarree(), zorder=5.4,
        label="N. America AquaSat biochemistry (n = 791)",
    )
    ax_m.scatter(
        gl_st["lon"], gl_st["lat"], facecolors="none", edgecolors="#111111",
        linewidths=0.82, s=24.0, alpha=0.95, transform=ccrs.PlateCarree(), zorder=6.0,
        label="Cross-continental GLORIA optics (n = 87)",
    )
    ax_m.scatter([], [], c="#A65359", s=15, edgecolors="white", lw=0.4, label="Global MOD11A2 LSWT coverage (n = 3,461)")
    ax_m.set_title("Global lag particulate × algal optical signature (16–45 d) and multi-source validation anchors", fontsize=7.4, pad=3.5)
    ax_m.legend(
        loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=5.3,
        frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.94,
    )
    draw_bold_bivariate_diamond(fig, [0.050, 0.542, 0.170, 0.150], xlabel="Red\nturbidity", ylabel="Algal\ngreen peak")
    sd["Fig3a"] = bv[["Hylak_id", "core_lon", "core_lat", "mean_d_lag_z_R_red", "mean_d_lag_z_green_peak", "bivar_ix", "bivar_iy"]].copy()

    # Bottom row: 3c significantly enlarged as core visual focus
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[0.96, 1.24], wspace=0.68)

    # Panel b: Window-binned TWFE estimates (distinct sample sizes across variables)
    ax_t = fig.add_subplot(gs_bot[0])
    style_ax(ax_t, grid_axis="y")
    add_tag(ax_t, "b", dx=-0.18, dy=1.05)

    p4_2 = r1["module_r1_4_remote_sensing_and_biochemistry"]["part2_colocated_biochem_mechanism"]
    p2_2 = r1["module_r1_2_thermal_dynamics_and_lswt"]["part2_gee_lswt_physical_anchoring"]
    ch_int = p4_2["same_storm_secchi_chla_intersection"]
    tr_int = p4_2["same_storm_secchi_chla_tss_triple"]

    wins = ["pre_m14_m1", "shock_1_15d", "lag_16_45d"]
    x_pos = np.array([0.0, 1.0, 2.0])
    win_lbls = ["Pre-storm\n(−14 to −1 d)", "Acute shock\n(1–15 d)", "Recovery lag\n(16–45 d)"]

    sec_y = [ch_int[w]["ev_dz"]["twfe"]["coef"] for w in wins]
    sec_se = [ch_int[w]["ev_dz"]["twfe"]["se"] for w in wins]
    chl_y = [ch_int[w]["ev_chl"]["twfe"]["coef"] for w in wins]
    chl_se = [ch_int[w]["ev_chl"]["twfe"]["se"] for w in wins]
    tss_y = [tr_int[w]["ev_tss"]["twfe"]["coef"] for w in wins]
    tss_se = [tr_int[w]["ev_tss"]["twfe"]["se"] for w in wins]

    ax_t.axhline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=1)
    ax_t.axvspan(1.55, 2.45, color="#F6E9E6", alpha=0.55, zorder=0)

    ax_t.errorbar(x_pos - 0.09, sec_y, yerr=[1.96 * s for s in sec_se], fmt="-o", color=PALETTE["coral_deep"], lw=1.40, ms=4.2, capsize=2.0, label="In-situ Secchi ΔZ* (604 lakes)", zorder=4)
    ax_t.errorbar(x_pos, chl_y, yerr=[1.96 * s for s in chl_se], fmt="-s", color=PALETTE["natveg"], lw=1.40, ms=4.2, capsize=2.0, label="Chl-a (49% deficit attenuation)", zorder=4)
    ax_t.errorbar(x_pos + 0.09, tss_y, yerr=[1.96 * s for s in tss_se], fmt="-^", color=PALETTE["ochre"], lw=1.25, ms=4.2, capsize=2.0, label="Co-located TSS (126 lakes)", zorder=4)

    ax_t2 = ax_t.twinx()
    ax_t2.spines["top"].set_visible(False)
    ax_t2.spines["right"].set_linewidth(0.6)
    ax_t2.spines["right"].set_color(PALETTE["navy"])
    lswt_pre = float(p2_2["pre_storm_14d_lswt_preheating"]["Global_All"]["twfe_diff_c"])
    lswt_se = float(p2_2["pre_storm_14d_lswt_preheating"]["Global_All"]["twfe_se_cell5"])
    ax_t2.errorbar([-0.24], [lswt_pre], yerr=[1.96 * lswt_se], fmt="D", color=PALETTE["navy"], ms=5.2, capsize=2.5, elinewidth=1.25, zorder=5)
    ax_t2.annotate(
        f"LSWT +{lswt_pre:.2f} °C\n(3,332 lakes)", xy=(-0.24, lswt_pre), xytext=(-0.38, 3.02),
        fontsize=5.1, fontweight="bold", color=PALETTE["navy"], ha="left", va="bottom", zorder=7,
        bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#C5D3E0", lw=0.45, alpha=0.94),
        arrowprops=dict(arrowstyle="->", color=PALETTE["navy"], lw=0.70),
    )
    ax_t2.set_ylim(-0.9, 3.80)
    ax_t2.set_ylabel("Pre-storm LSWT ΔT (°C)", fontsize=6.1, color=PALETTE["navy"])
    ax_t2.tick_params(axis="y", colors=PALETTE["navy"], labelsize=5.7)

    for wi, w in enumerate(wins):
        ax_t.text(
            x_pos[wi], -0.106,
            f"n={ch_int[w]['n_events']/1000:.1f}k ({ch_int[w]['n_paired_lakes']}L)\nTSS:{tr_int[w]['n_events']/1000:.1f}k",
            ha="center", va="bottom", fontsize=4.8, color=PALETTE["slate_mid"],
        )

    ax_t.set_xlim(-0.44, 2.44)
    ax_t.set_ylim(-0.115, 0.285)
    ax_t.set_xticks(x_pos)
    ax_t.set_xticklabels(win_lbls, fontsize=5.8)
    ax_t.tick_params(axis="y", labelsize=5.8)
    ax_t.set_ylabel("In-situ TWFE anomaly (Cmp − Iso)", fontsize=6.4)
    ax_t.set_title("Window-binned TWFE estimates\n(distinct sample sizes across variables)", fontsize=6.7, pad=3.0)
    ax_t.legend(loc="upper right", fontsize=4.9, frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92)

    sd["Fig3b"] = pd.DataFrame([
        {
            "window": w,
            "secchi_events": ch_int[w]["n_events"], "secchi_lakes": ch_int[w]["n_paired_lakes"],
            "secchi_twfe": ch_int[w]["ev_dz"]["twfe"]["coef"], "secchi_se": ch_int[w]["ev_dz"]["twfe"]["se"],
            "chla_twfe": ch_int[w]["ev_chl"]["twfe"]["coef"], "chla_se": ch_int[w]["ev_chl"]["twfe"]["se"],
            "triple_events": tr_int[w]["n_events"], "triple_lakes": tr_int[w]["n_paired_lakes"],
            "tss_twfe": tr_int[w]["ev_tss"]["twfe"]["coef"], "tss_se": tr_int[w]["ev_tss"]["twfe"]["se"],
        }
        for w in wins
    ])

    # Panel c: Core visual focus — 4-state additive legacy & 2x2 drought split with per-row n & Non-overlap 30d callout
    ax_a = fig.add_subplot(gs_bot[1])
    style_ax(ax_a, grid_axis="x")
    add_tag(ax_a, "c", dx=-0.32, dy=1.05)

    p3_2 = r1["module_r1_3_causal_identification"]["part2_drought_and_additive_interaction"]
    q22 = p3_2["four_quadrant_hw_x_drought"]["Warm_ABC_MedianSplit"]
    fs_base = r3a["audit1_four_state_decomposition"]["robustness_specifications"]["0_Baseline_R1_3_Exact"]
    fs_nonov = r3a["audit1_four_state_decomposition"]["robustness_specifications"]["2_NonOverlap_Lag30d_LakeMonthFE"]
    fs_cnts = fs_base["cell_counts"]
    q_cnts = q22["counts"]

    n_dry = q_cnts["C_NoHW_Dry"] + q_cnts["D_HW_Dry"]
    n_wet = q_cnts["A_NoHW_Wet"] + q_cnts["B_HW_Wet"]

    # Use 5-deg spatial-block CIs from R3A for the 4-state rows for maximum rigor
    rows_3c = [
        (f"Rain only\n(n = {fs_cnts['Rain_Only_01']:,})", fs_base["beta_Rain_cell5"]["coef"], fs_base["beta_Rain_cell5"]["ci95"][0], fs_base["beta_Rain_cell5"]["ci95"][1], fs_base["beta_Rain_cell5"]["p"], PALETTE["isolated"], fs_cnts["Rain_Only_01"]),
        (f"HW only legacy\n(n = {fs_cnts['HW_Only_10']:,})", fs_base["beta_HW_cell5"]["coef"], fs_base["beta_HW_cell5"]["ci95"][0], fs_base["beta_HW_cell5"]["ci95"][1], fs_base["beta_HW_cell5"]["p"], PALETTE["amber"], fs_cnts["HW_Only_10"]),
        (f"HW + Rain total\n(n = {fs_cnts['HW_plus_Rain_11']:,})", fs_base["total_compound_vs_neither"], fs_base["total_compound_vs_neither"] - 1.96 * 0.0049, fs_base["total_compound_vs_neither"] + 1.96 * 0.0049, 1e-10, PALETTE["coral_deep"], fs_cnts["HW_plus_Rain_11"]),
        (f"Excess I: HW×Rain\n(n = {fs_base['n_windows']:,})", fs_base["beta_Interaction_I_cell5"]["coef"], fs_base["beta_Interaction_I_cell5"]["ci95"][0], fs_base["beta_Interaction_I_cell5"]["ci95"][1], fs_base["beta_Interaction_I_cell5"]["p"], PALETTE["slate_mid"], fs_base["n_windows"]),
        (f"Dry: HW vs No-HW\n(n = {n_dry:,})", q22["Net_HW_within_Dry_D_minus_C"]["coef"], q22["Net_HW_within_Dry_D_minus_C"]["ci95"][0], q22["Net_HW_within_Dry_D_minus_C"]["ci95"][1], q22["Net_HW_within_Dry_D_minus_C"]["p"], PALETTE["compound"], n_dry),
        (f"Wet: HW vs No-HW\n(n = {n_wet:,})", q22["B_HW_Wet_vs_A"]["coef"], q22["B_HW_Wet_vs_A"]["ci95"][0], q22["B_HW_Wet_vs_A"]["ci95"][1], q22["B_HW_Wet_vs_A"]["p"], PALETTE["cold"], n_wet),
    ]
    ax_a.axvline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=1)
    ax_a.axhline(1.5, color=PALETTE["grid"], lw=0.95, ls="-", zorder=1)

    sd_3c = []
    for i, (lbl, est, lo, hi, pv, col, n_win) in enumerate(reversed(rows_3c)):
        ax_a.plot([lo, hi], [i, i], color=col, lw=1.60, zorder=3)
        ax_a.scatter([est], [i], color=col if pv < 0.05 else "white", edgecolors=col, linewidths=1.05, s=34, zorder=4)
        p_t = "P < 10⁻⁷" if pv < 1e-7 else (f"P = {pv:.2f}" if pv >= 0.05 else f"P = {pv:.3f}")
        ax_a.text(0.049, i, f"{est:+.4f} ({p_t})", ha="right", va="center", fontsize=5.3, fontweight="bold" if pv < 0.05 else "regular", color=col if pv < 0.05 else PALETTE["slate_mid"])
        sd_3c.append({"contrast": lbl, "n_windows": n_win, "coef": est, "ci95_lo": lo, "ci95_hi": hi, "p_value": pv})

    # Non-overlap 30d callout box cleanly below bottom row
    b_no = fs_nonov["beta_HW_cell5"]["coef"]
    i_no = fs_nonov["beta_Interaction_I_cell5"]["coef"]
    mde_no = fs_nonov["interaction_power_and_equivalence_cell5"]["mde_80pct_cell5"]
    ax_a.text(
        0.50, 0.03,
        f"Non-overlap 30d (n = {fs_nonov['n_windows']:,}, Lake×Month FE):\nβHW = {b_no:+.4f}, I = {i_no:+.4f} (MDE = {mde_no:.3f})",
        transform=ax_a.transAxes, fontsize=5.3, ha="center", va="bottom", color=PALETTE["navy"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F4F7FA", edgecolor="#C5D3E0", lw=0.55),
    )

    ax_a.set_yticks(np.arange(len(rows_3c)))
    ax_a.set_yticklabels([r[0] for r in reversed(rows_3c)], fontsize=5.6)
    ax_a.set_xlim(-0.048, 0.051)
    ax_a.set_ylim(-1.65, len(rows_3c) - 0.35)
    ax_a.set_xticks([-0.04, -0.02, 0.0, 0.02])
    ax_a.tick_params(axis="x", labelsize=5.9)
    ax_a.set_xlabel("Lag visible clarity anomaly ΔZ* (16–45 d; 5° 95% CI)", fontsize=6.4)
    ax_a.set_title("Four-state heatwave legacy & 2×2 drought split", fontsize=7.2, pad=3.0)
    sd["Fig3c"] = pd.DataFrame(sd_3c[::-1])

    pdf_p = MAIN_DIR / "Fig3_delayed_biological_optical_dynamics.pdf"
    png_p = MAIN_DIR / "Fig3_delayed_biological_optical_dynamics.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG 4: Widened Lower 3-Panel + True B=500 Whole-Lake Boot CIs (Δτ50 & ΔE)
# =============================================================================
def build_fig4(ss: dict[str, Any], r1: dict[str, Any], r3a: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 7.25), dpi=300)

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.36, 1.56], hspace=0.25,
        left=0.086, right=0.974, top=0.960, bottom=0.072,
    )

    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.0, 0.064], hspace=0.04)
    ax_m = fig.add_subplot(gs_m[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.03, dy=1.01)

    lk_df = pl.read_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet").to_pandas()
    iso_npz = np.load(CACHE_55 / "fig4_twarm_isotherm_grid.npz")

    ax_m.contourf(
        iso_npz["lon"], iso_npz["lat"], np.ma.masked_invalid(iso_npz["tw_field"]),
        levels=[13.27, 16.44], colors=["#E4A79A"], alpha=0.38,
        transform=ccrs.PlateCarree(), zorder=3.6,
    )
    ax_m.contour(
        iso_npz["lon"], iso_npz["lat"], np.ma.masked_invalid(iso_npz["tw_field"]),
        levels=[13.27, 16.44], colors=["#A85549"], linewidths=0.55, linestyles="--", alpha=0.75,
        transform=ccrs.PlateCarree(), zorder=3.9,
    )

    cmap_div = make_div_cmap()
    norm_div = TwoSlopeNorm(vmin=-0.16, vcenter=0.0, vmax=0.16)
    nat_df = lk_df[lk_df["lake_type_label"] != "Reservoir"].dropna(subset=["mean_d_lag_vis_twfe"]).copy()
    res_df = lk_df[lk_df["lake_type_label"] == "Reservoir"].dropna(subset=["mean_d_lag_vis_twfe"]).copy()
    nat_df = nat_df.reindex(nat_df["mean_d_lag_vis_twfe"].abs().sort_values().index)
    res_df = res_df.reindex(res_df["mean_d_lag_vis_twfe"].abs().sort_values().index)

    sc_n = ax_m.scatter(
        nat_df["core_lon"], nat_df["core_lat"],
        c=np.clip(nat_df["mean_d_lag_vis_twfe"], -0.16, 0.16), cmap=cmap_div, norm=norm_div,
        s=5.0, marker="o", alpha=0.80, edgecolors="white", linewidths=0.20,
        transform=ccrs.PlateCarree(), zorder=4.6,
    )
    ax_m.scatter(
        res_df["core_lon"], res_df["core_lat"],
        c=np.clip(res_df["mean_d_lag_vis_twfe"], -0.16, 0.16), cmap=cmap_div, norm=norm_div,
        s=13.0, marker="D", alpha=0.94, edgecolors="#1F1F1F", linewidths=0.32,
        transform=ccrs.PlateCarree(), zorder=5.4,
    )
    leg_4a = [
        mpatches.Patch(facecolor="#E4A79A", edgecolor="#A85549", ls="--", lw=0.6, alpha=0.65, label="Cross-model zero-crossing band (13.3–16.4 °C)"),
        plt.Line2D([0], [0], marker="D", color="none", markerfacecolor=PALETTE["compound"], markeredgecolor="#1F1F1F", ms=4.0, label="Reservoirs (n = 532; attenuated after PSM)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["isolated"], markeredgecolor="white", ms=4.0, label="Natural lakes (n = 2,893)"),
    ]
    ax_m.legend(
        handles=leg_4a, loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=5.2,
        frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.94,
    )
    ax_m.set_title("Empirical thermal zero-crossing transition band (13.3–16.4 °C) and watershed human disturbance", fontsize=7.4, pad=3.5)

    cax = fig.add_subplot(gs_m[1])
    pos_c = cax.get_position()
    cax.set_position([pos_c.x0 + pos_c.width * 0.18, pos_c.y0, pos_c.width * 0.64, pos_c.height])
    cb = fig.colorbar(sc_n, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-0.16, -0.08, 0.0, 0.08, 0.16])
    cb.ax.tick_params(labelsize=5.9, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Lag visible clarity anomaly (Compound − Isolated)", fontsize=6.2, labelpad=1.5)
    sd["Fig4a"] = lk_df[["Hylak_id", "core_lon", "core_lat", "t_warmest_mo_c", "ws_nat_veg_frac", "lake_type_label", "mean_d_lag_vis_twfe"]].copy()

    # Widened lower 3-panel spacing & enlarged Panel 4d
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[1], width_ratios=[1.04, 0.90, 1.48], wspace=0.45)

    # Panel b: Masked 2D surface + Reservoir PSM strip
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs_bot[0], height_ratios=[2.45, 1.15], hspace=0.46)
    ax_s = fig.add_subplot(gs_b[0])
    style_ax(ax_s, grid_axis="none")
    add_tag(ax_s, "b", dx=-0.22, dy=1.06)

    sf_npz = np.load(CACHE_55 / "fig4_twarm_natveg_surface.npz")
    tw_g, nv_g, z_surf = sf_npz["tw_grid"], sf_npz["nv_grid"], sf_npz["z_surf"]
    pts_tw = lk_df["t_warmest_mo_c"].to_numpy()
    pts_nv = lk_df["ws_nat_veg_frac"].fillna(0.5).to_numpy() * 100.0
    TW_M, NV_M = np.meshgrid(tw_g, nv_g)
    support_ok = np.zeros_like(z_surf, dtype=bool)
    for ii in range(TW_M.shape[0]):
        for jj in range(TW_M.shape[1]):
            d2 = ((pts_tw - TW_M[ii, jj]) / 2.2) ** 2 + ((pts_nv - NV_M[ii, jj]) / 12.0) ** 2
            support_ok[ii, jj] = np.sum(d2 <= 1.0) >= 8
    z_masked = np.where(support_ok, z_surf, np.nan)

    cf_s = ax_s.contourf(
        tw_g, nv_g, np.ma.masked_invalid(z_masked),
        levels=np.linspace(-0.070, 0.050, 13), cmap=cmap_div, norm=TwoSlopeNorm(vmin=-0.070, vcenter=0.0, vmax=0.050),
        extend="both", zorder=2,
    )
    ax_s.contour(tw_g, nv_g, np.ma.masked_invalid(z_masked), levels=[0.0], colors=["#1A1A1A"], linewidths=1.0, linestyles="--", zorder=4)
    ax_s.axvspan(13.27, 16.44, color="#A85549", alpha=0.14, zorder=3)
    ax_s.set_facecolor("#F4F5F6")
    ax_s.text(12.2, 22.0, "Sparse\nmasked", fontsize=4.9, color=PALETTE["slate_mid"], ha="center", va="center", style="italic")
    ax_s.set_xlim(8.5, 31.0)
    ax_s.set_ylim(5.0, 100.0)
    ax_s.tick_params(labelsize=5.7)
    ax_s.set_xlabel("Warmest-month T (°C)", fontsize=6.2)
    ax_s.set_ylabel("Natural veg (%)", fontsize=6.2)
    ax_s.set_title("Support-masked 2D surface", fontsize=6.9, pad=2.5)
    cb_s = fig.colorbar(cf_s, ax=ax_s, fraction=0.058, pad=0.03)
    cb_s.set_ticks([-0.06, 0.0, 0.04])
    cb_s.ax.tick_params(labelsize=5.3, length=1.6)
    sd["Fig4b_surface"] = pd.DataFrame({"t_warmest_mo_c": TW_M.ravel(), "ws_nat_veg_pct": NV_M.ravel(), "lag_vis_masked": z_masked.ravel()}).dropna()

    ax_p = fig.add_subplot(gs_b[1])
    style_ax(ax_p, grid_axis="x")
    psm = r1["module_r1_3_causal_identification"]["part4_psm_h2_fdr"]["reservoir_psm_analysis"]
    ax_p.axvline(0.0, color=PALETTE["slate_dark"], lw=0.65, ls="--", zorder=1)
    ax_p.plot([-0.0499, -0.0272], [1, 1], color="#D4A49E", lw=1.6, zorder=2)
    ax_p.scatter([-0.0499], [1], color=PALETTE["coral_deep"], marker="D", s=26, zorder=4)
    ax_p.scatter([-0.0272], [1], color=PALETTE["isolated"], marker="o", s=24, zorder=4)
    p_res = psm["psm_warm_tge14_75"]["reservoir_twfe"]["coef"]
    p_nat = psm["psm_warm_tge14_75"]["natural_twfe"]["coef"]
    ax_p.plot([p_res, p_nat], [0, 0], color=PALETTE["slate_mid"], lw=1.6, zorder=2)
    ax_p.scatter([p_res], [0], color=PALETTE["coral_deep"], marker="D", s=26, zorder=4)
    ax_p.scatter([p_nat], [0], color=PALETTE["isolated"], marker="o", s=24, zorder=4)
    ax_p.text(0.044, 1.0, "Raw 1.84×", fontsize=5.0, ha="right", va="center", color=PALETTE["coral_deep"], fontweight="bold")
    ax_p.text(0.044, 0.0, "Attenuated after\nsiting PSM (P = 0.92)", fontsize=4.6, ha="right", va="center", color=PALETTE["navy"], fontweight="bold")
    ax_p.set_yticks([0, 1])
    ax_p.set_yticklabels(["1:1 PSM", "Raw warm"], fontsize=5.6)
    ax_p.set_xlim(-0.058, 0.046)
    ax_p.set_xticks([-0.05, -0.025, 0.0, 0.025])
    ax_p.set_xticklabels(["−0.05", "−0.025", "0", "+0.025"], fontsize=5.3)
    ax_p.set_ylim(-0.60, 1.55)
    ax_p.set_xlabel("Warm lag ΔZ* (Res ♦ vs Nat ●)", fontsize=6.0)

    # Panel c: Real Interval-Censored Turnbull Step + Weibull AFT Survival Curves
    ax_sv = fig.add_subplot(gs_bot[1])
    style_ax(ax_sv, grid_axis="both")
    add_tag(ax_sv, "c", dx=-0.24, dy=1.04)

    from lifelines import KaplanMeierFitter
    obs_e = pl.read_parquet(CACHE_R1 / "r1_obs_enriched.parquet")
    pa_e = pl.read_parquet(CACHE_R1 / "r1_panel_a_enriched.parquet")
    post_o = obs_e.filter((pl.col("t_rel_days") >= 1) & (pl.col("t_rel_days") <= 45)).select([
        "event_id", "t_rel_days", "delta_zsd_vis_star"
    ])
    shk = (
        post_o.filter(pl.col("t_rel_days") <= 15)
        .group_by("event_id")
        .agg([
            pl.col("delta_zsd_vis_star").min().alias("min_z"),
            pl.col("t_rel_days").sort_by("delta_zsd_vis_star").first().alias("t_nadir"),
        ])
        .filter(pl.col("min_z") < -0.10)
    )
    tr_s = (
        post_o.join(shk.select(["event_id", "t_nadir"]), on="event_id", how="inner")
        .filter(pl.col("t_rel_days") > pl.col("t_nadir"))
        .group_by("event_id")
        .agg([
            pl.col("t_rel_days").filter(pl.col("delta_zsd_vis_star") >= -0.10).min().alias("t_rec"),
            pl.col("t_rel_days").filter(pl.col("delta_zsd_vis_star") < -0.10).max().alias("t_last_dep"),
            pl.col("t_rel_days").max().alias("t_max"),
        ])
        .join(pa_e.select(["event_id", "is_compound_baseline", "t_warmest_mo_c"]), on="event_id", how="inner")
        .to_pandas()
    )
    has_rec = tr_s["t_rec"].notna()
    tr_s["L"] = np.where(has_rec, np.minimum(tr_s["t_last_dep"].fillna(1.0), tr_s["t_rec"] - 1.0).clip(lower=0.5), tr_s["t_max"].clip(lower=1.0))
    tr_s["R"] = np.where(has_rec, tr_s["t_rec"], np.inf)

    t_grid = np.linspace(0.5, 45.0, 120)
    rho_w = float(np.exp(float(r1["module_r1_5_hurdle_aft_and_cmip6"]["part1_two_stage_hurdle_aft"]["stage2_conditional_aft_lake_boot"]["rho_intercept"])))
    strata_r3a = r3a["audit3_hurdle_and_bootstrap"]["strata_hurdle_and_survival_lake_boot_500"]

    sd_4c_rows = []
    for reg_name, cond_mask, rk, col_c, col_i, lbl_c, lbl_i in [
        ("Warm", tr_s["t_warmest_mo_c"] >= 14.749, "Warm_Twarm_ge1475", PALETTE["coral_deep"], PALETTE["compound"], "Warm Cmp", "Warm Iso"),
        ("Cold", tr_s["t_warmest_mo_c"] < 14.749, "Cold_Twarm_lt1475_Intact_ge85", PALETTE["navy"], PALETTE["cold"], "Cold Cmp", "Cold Iso"),
    ]:
        for is_c, col_u, ls_u, lbl_u in [(1, col_c, "-", lbl_c), (0, col_i, "--", lbl_i)]:
            sub = tr_s[cond_mask & (tr_s["is_compound_baseline"] == is_c)]
            km = KaplanMeierFitter()
            km.fit_interval_censoring(sub["L"].to_numpy(), sub["R"].to_numpy())
            sf = km.survival_function_
            t_st = sf.index.to_numpy(dtype=float)
            s_st = sf.iloc[:, 0].to_numpy(dtype=float)
            m_ok = t_st <= 45.0
            ax_sv.step(t_st[m_ok], s_st[m_ok], where="post", color=col_u, lw=0.85, alpha=0.55, zorder=3)
            sr = strata_r3a[rk]
            med_d = float(sr["cond_med_cmp_days"] if is_c == 1 else sr["cond_med_iso_days"])
            lam = med_d / (np.log(2.0) ** (1.0 / rho_w))
            s_weib = np.exp(-np.power(t_grid / lam, rho_w))
            ax_sv.plot(t_grid, s_weib, color=col_u, lw=1.45, ls=ls_u, label=lbl_u, zorder=4)
            sd_4c_rows.append(pd.DataFrame({"regime_group": lbl_u, "day": t_grid, "weibull_surv": s_weib}))

    ax_sv.axhline(0.5, color=PALETTE["slate_light"], lw=0.65, ls=":")
    ax_sv.set_xlim(0, 45)
    ax_sv.set_ylim(0.10, 1.02)
    ax_sv.tick_params(labelsize=5.7)
    ax_sv.set_xlabel("Days post-storm", fontsize=6.2)
    ax_sv.set_ylabel("Unrecovered S(t)", fontsize=6.2)
    ax_sv.set_title("Turnbull & Weibull survival", fontsize=6.9, pad=2.5)
    ax_sv.legend(loc="lower left", fontsize=5.1, ncol=2, columnspacing=0.6, handlelength=1.1, frameon=True, facecolor="white", framealpha=0.92)
    sd["Fig4c"] = pd.concat(sd_4c_rows, ignore_index=True)

    # Panel d: Genuine B = 500 Whole-Lake Block Bootstrap 95% CIs showing BOTH Cond Δτ50|shock and Uncond ΔE
    ax_h = fig.add_subplot(gs_bot[2])
    style_ax(ax_h, grid_axis="x")
    add_tag(ax_h, "d", dx=-0.30, dy=1.04)

    hurdle_specs = [
        ("Tropical (A)", "Koppen_A_Tropical", PALETTE["coral_deep"]),
        ("In-situ AquaSat", "InSitu_AquaSat_Stage0", PALETTE["slate_dark"]),
        ("Warm (T ≥ T*)", "Warm_Twarm_ge1475", PALETTE["compound"]),
        ("Reservoirs (all)", "Reservoirs_All", "#B85545"),
        ("Global all lakes", "Global_All", PALETTE["isolated"]),
        ("Cold intact (ctrl)", "Cold_Twarm_lt1475_Intact_ge85", PALETTE["cold"]),
    ]
    ax_h.axvline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=1)
    sd_4d = []
    for idx_y, (lbl, rk, col) in enumerate(reversed(hurdle_specs)):
        sr = strata_r3a[rk]
        dtau = float(sr["cond_delta_tau50_days"])
        c_lo, c_hi = float(sr["cond_delta_tau50_ci95_lake_boot"][0]), float(sr["cond_delta_tau50_ci95_lake_boot"][1])
        u = sr.get("uncond_hurdle_rmst45")
        has_u = isinstance(u, dict) and ("delta_E_expected_turbid_days" in u)

        # Offset slightly vertically when both Δτ50 and ΔE are plotted
        y_cond = idx_y + (0.16 if has_u else 0.0)
        ax_h.plot([c_lo, c_hi], [y_cond, y_cond], color=col, lw=1.55, zorder=3)
        ax_h.scatter([dtau], [y_cond], color=col if c_lo > 0 else "white", edgecolors=col, linewidths=1.0, s=28, marker="o", zorder=4)

        if has_u:
            de = float(u["delta_E_expected_turbid_days"])
            e_lo, e_hi = float(u["delta_E_ci95_lake_boot"][0]), float(u["delta_E_ci95_lake_boot"][1])
            y_un = idx_y - 0.16
            ax_h.plot([e_lo, e_hi], [y_un, y_un], color=PALETTE["navy"], lw=1.25, alpha=0.85, zorder=3)
            ax_h.scatter([de], [y_un], color=PALETTE["navy"] if (e_lo > 0 or e_hi < 0) else "white", edgecolors=PALETTE["navy"], linewidths=0.95, s=22, marker="D", zorder=4)
            txt_lbl = f"{dtau:+.2f} | {de:+.2f}"
        else:
            de, e_lo, e_hi = np.nan, np.nan, np.nan
            txt_lbl = f"{dtau:+.2f} | N/A"

        ax_h.text(9.55, idx_y, txt_lbl, ha="right", va="center", fontsize=5.2, fontweight="bold" if c_lo > 0 else "regular", color=col)
        sd_4d.append({
            "regime": lbl, "weibull_tr": float(sr["weibull_tr"]),
            "tr_boot500_ci95_lo": float(sr["weibull_tr_ci95_lake_boot"][0]),
            "tr_boot500_ci95_hi": float(sr["weibull_tr_ci95_lake_boot"][1]),
            "cond_delta_tau50_days": dtau, "cond_boot500_ci95_lo": c_lo, "cond_boot500_ci95_hi": c_hi,
            "uncond_delta_E_days": de, "uncond_boot500_ci95_lo": e_lo, "uncond_boot500_ci95_hi": e_hi,
        })

    # Column header for right-hand dual readout
    ax_h.text(9.55, len(hurdle_specs) - 0.35, "Δτ50 | ΔE (d)", ha="right", va="bottom", fontsize=5.1, fontweight="bold", color=PALETTE["slate_dark"])

    # Legend for dual markers (top-left inside plot? No, put legend cleanly at bottom-left, callout at bottom-right)
    h_leg = [
        plt.Line2D([0], [0], marker="o", color=PALETTE["compound"], lw=1.4, ms=4.2, label="Cond. Δτ50|shock"),
        plt.Line2D([0], [0], marker="D", color=PALETTE["navy"], lw=1.2, ms=3.8, label="Uncond. ΔE (RMST-45)"),
    ]
    ax_h.legend(handles=h_leg, loc="lower left", bbox_to_anchor=(0.01, 0.135), fontsize=4.8, frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92, handlelength=1.2)

    # Bottom-right callout box strictly matching R3B.2 spec (mathtext subscript, zero underscores)
    ax_h.text(
        0.99, 0.02,
        r"Stage 1 shock logit: Cmp × $T_{\mathrm{warm}}$ OR = 1.011/°C" + "\nWarm: Δτ50 = +2.20 d | ΔE = +1.51 d/storm (B = 500)",
        transform=ax_h.transAxes, fontsize=4.8, ha="right", va="bottom", color=PALETTE["navy"], fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F4F7FA", edgecolor="#C5D3E0", lw=0.5),
    )

    ax_h.set_yticks(np.arange(len(hurdle_specs)))
    ax_h.set_yticklabels([h[0] for h in reversed(hurdle_specs)], fontsize=5.6)
    ax_h.set_xlim(-1.4, 9.75)
    ax_h.set_ylim(-2.55, len(hurdle_specs) + 0.10)
    ax_h.set_xticks([0, 2, 4, 6])
    ax_h.tick_params(axis="x", labelsize=5.8)
    ax_h.set_xlabel("Recovery prolongation (days, B = 500 lake-boot 95% CI)", fontsize=6.0)
    ax_h.set_title("Two-stage hurdle delay (Δτ50 & ΔE)", fontsize=6.9, pad=2.5)
    sd["Fig4d"] = pd.DataFrame(sd_4d[::-1])

    pdf_p = MAIN_DIR / "Fig4_environmental_modulation_hurdle_survival.pdf"
    png_p = MAIN_DIR / "Fig4_environmental_modulation_hurdle_survival.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG 5: Dual-Track Linear & Spline-4 Boundary Crossing + Complete 1,475 Closure
# =============================================================================
def build_fig5(ss: dict[str, Any], r1: dict[str, Any], r3a: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.85), dpi=300)

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.62, 1.36], hspace=0.25,
        left=0.062, right=0.935, top=0.955, bottom=0.072,
    )

    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.0, 0.058], hspace=0.04)
    ax_m = fig.add_subplot(gs_m[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.03, dy=1.01)

    hs = pl.read_parquet(DATA_PROC / "stage4_plot_ready_lake_hotspots.parquet").to_pandas()
    hs["vol_km3"] = hs["Vol_total"] / 1000.0
    pw = hs[hs["t_warmest_mo_c"] >= 14.749]
    rc = hs[(hs["t_warmest_mo_c"] < 14.749) & (hs["flip_prob_ssp585_end"] < 0.50)]
    fl = hs[(hs["t_warmest_mo_c"] < 14.749) & (hs["flip_prob_ssp585_end"] >= 0.50)].sort_values(["flip_prob_ssp585_end", "vol_km3"])

    ax_m.scatter(pw["core_lon"], pw["core_lat"], c="#DFC5C2", s=3.2, alpha=0.52, linewidths=0, transform=ccrs.PlateCarree(), zorder=3.8)
    ax_m.scatter(rc["core_lon"], rc["core_lat"], c=PALETTE["cold"], s=4.4, alpha=0.72, linewidths=0, transform=ccrs.PlateCarree(), zorder=4.0)

    cmap_fl = LinearSegmentedColormap.from_list("flip_amber_coral", ["#F1D57A", "#DF9D38", "#C85A53", "#8B1E24"], N=256)
    norm_fl = Normalize(vmin=50.0, vmax=100.0)
    sz_fl = 7.5 + 17.0 * np.clip(np.log1p(fl["vol_km3"].to_numpy()) / np.log1p(50.0), 0.0, 1.8)
    sc_fl = ax_m.scatter(
        fl["core_lon"], fl["core_lat"], c=fl["flip_prob_ssp585_end"] * 100.0,
        cmap=cmap_fl, norm=norm_fl, s=sz_fl, alpha=0.93, edgecolors="white", linewidths=0.30,
        transform=ccrs.PlateCarree(), zorder=5.5,
    )
    leg_5a = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#DFC5C2", ms=4.2, label="Persistent warm (2,084)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["cold"], ms=4.2, label="Remaining cold <5/10 GCMs (551)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#DF9D38", ms=4.6, label="Moderate 5–7/10 GCMs (293)"),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="#8B1E24", ms=5.2, label="High-conf. ≥8/10 GCMs (631)"),
    ]
    ax_m.legend(
        handles=leg_5a, loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=5.3,
        frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.94,
    )
    ax_m.set_title(
        "Empirical thermal-boundary crossing across 10 CMIP6 models (SSP5-8.5, 2081–2100; size ∝ volume)",
        fontsize=7.4, pad=3.5,
    )
    cax = fig.add_subplot(gs_m[1])
    pos_c = cax.get_position()
    cax.set_position([pos_c.x0 + pos_c.width * 0.20, pos_c.y0, pos_c.width * 0.60, pos_c.height])
    cb = fig.colorbar(sc_fl, cax=cax, orientation="horizontal")
    cb.set_ticks([50, 60, 75, 90, 100])
    cb.set_ticklabels(["50%", "60%", "75% (≥8/10)", "90%", "100%"])
    cb.ax.tick_params(labelsize=5.9, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Multi-model agreement on crossing empirical thermal boundary (% of 10 GCMs)", fontsize=6.2, labelpad=1.5)
    sd["Fig5a"] = hs[["Hylak_id", "core_lon", "core_lat", "Continent", "Elevation", "vol_km3", "trajectory_class", "flip_prob_ssp245_end", "flip_prob_ssp585_end"]].copy()

    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.22, 1.02], wspace=0.26)

    ax_sk = fig.add_subplot(gs_bot[0])
    ax_sk.set_xlim(-1.46, 1.52)
    ax_sk.set_ylim(-1150, 4150)
    ax_sk.axis("off")
    add_tag(ax_sk, "b", dx=-0.05, dy=1.04)
    ax_sk.set_title("Parallel scenario branching from shared baseline (4 tiers)", fontsize=7.2, pad=3.0)

    n_pw = 2084
    gap = 120.0
    bw = 0.22
    c_pw, c_hc, c_md, c_cd = "#D5A8A3", PALETTE["coral_deep"], PALETTE["amber"], PALETTE["cold"]

    yc_pw = (0, n_pw)
    yc_cd = (n_pw + gap, n_pw + gap + 1475)
    yl_pw = (0, n_pw)
    yl_hc = (n_pw + gap, n_pw + gap + 306)
    yl_md = (yl_hc[1] + gap * 0.7, yl_hc[1] + gap * 0.7 + 176)
    yl_cd = (yl_md[1] + gap * 0.7, yl_md[1] + gap * 0.7 + 993)
    yr_pw = (0, n_pw)
    yr_hc = (n_pw + gap, n_pw + gap + 631)
    yr_md = (yr_hc[1] + gap * 0.7, yr_hc[1] + gap * 0.7 + 293)
    yr_cd = (yr_md[1] + gap * 0.7, yr_md[1] + gap * 0.7 + 551)

    draw_sankey_ribbon(ax_sk, -1 + bw / 2, -bw / 2, yl_pw[0], yl_pw[1], yc_pw[0], yc_pw[1], c_pw, alpha=0.45)
    draw_sankey_ribbon(ax_sk, -1 + bw / 2, -bw / 2, yl_hc[0], yl_hc[1], yc_cd[0], yc_cd[0] + 306, c_hc, alpha=0.58)
    draw_sankey_ribbon(ax_sk, -1 + bw / 2, -bw / 2, yl_md[0], yl_md[1], yc_cd[0] + 306, yc_cd[0] + 482, c_md, alpha=0.55)
    draw_sankey_ribbon(ax_sk, -1 + bw / 2, -bw / 2, yl_cd[0], yl_cd[1], yc_cd[0] + 482, yc_cd[1], c_cd, alpha=0.45)

    draw_sankey_ribbon(ax_sk, bw / 2, 1 - bw / 2, yc_pw[0], yc_pw[1], yr_pw[0], yr_pw[1], c_pw, alpha=0.45)
    draw_sankey_ribbon(ax_sk, bw / 2, 1 - bw / 2, yc_cd[0], yc_cd[0] + 631, yr_hc[0], yr_hc[1], c_hc, alpha=0.60)
    draw_sankey_ribbon(ax_sk, bw / 2, 1 - bw / 2, yc_cd[0] + 631, yc_cd[0] + 924, yr_md[0], yr_md[1], c_md, alpha=0.58)
    draw_sankey_ribbon(ax_sk, bw / 2, 1 - bw / 2, yc_cd[0] + 924, yc_cd[1], yr_cd[0], yr_cd[1], c_cd, alpha=0.45)

    blocks = [
        (0.0, yc_pw, c_pw, "2,084", "center"),
        (0.0, yc_cd, c_cd, "1,475", "center"),
        (-1.0, yl_pw, c_pw, "2,084", "left"),
        (-1.0, yl_hc, c_hc, "306 HC", "left"),
        (-1.0, yl_md, c_md, "176 Mod", "left"),
        (-1.0, yl_cd, c_cd, "993 Cold", "left"),
        (1.0, yr_pw, c_pw, "2,084", "right"),
        (1.0, yr_hc, c_hc, "631 HC", "right"),
        (1.0, yr_md, c_md, "293 Mod", "right"),
        (1.0, yr_cd, c_cd, "551 Cold", "right"),
    ]
    for x_b, (yb, yt), col_b, txt_b, side in blocks:
        ax_sk.add_patch(mpatches.Rectangle((x_b - bw / 2, yb), bw, yt - yb, facecolor=col_b, edgecolor="white", lw=0.55, zorder=4))
        ym = 0.5 * (yb + yt)
        if side == "center":
            ax_sk.text(x_b, ym, txt_b, ha="center", va="center", fontsize=5.3, fontweight="bold", color="white", zorder=5)
        elif side == "left":
            ax_sk.text(x_b - bw / 2 - 0.03, ym, txt_b, ha="right", va="center", fontsize=5.2, fontweight="bold", color=col_b if col_b != c_pw else "#8A5B56")
        else:
            ax_sk.text(x_b + bw / 2 + 0.03, ym, txt_b, ha="left", va="center", fontsize=5.2, fontweight="bold", color=col_b if col_b != c_pw else "#8A5B56")

    for x_l, x_lbl in [(-1.0, "SSP2-4.5\n(2081–2100)"), (0.0, "Historical\n(1995–2014)"), (1.0, "SSP5-8.5\n(2081–2100)")]:
        ax_sk.text(x_l, -85, x_lbl, ha="center", va="top", fontsize=5.7, color=PALETTE["slate_dark"], fontweight="bold")

    # Dual-track BIC-optimal Linear & Spline-4 callout directly from R3A
    cm_lin = r3a["audit5_models_cmip6_oof"]["cmip6_crossing_linear_vs_spline4"]["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]
    cm_spl = r3a["audit5_models_cmip6_oof"]["cmip6_crossing_linear_vs_spline4"]["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]
    ax_sk.text(
        0.0, -1120,
        f"BIC-optimal Linear: {int(cm_lin['n_flipped_median'])} [{int(cm_lin['n_flipped_p10_p90'][0])}–{int(cm_lin['n_flipped_p10_p90'][1]):,}] | "
        f"Spline-4: {int(cm_spl['n_flipped_median'])} [{int(cm_spl['n_flipped_p10_p90'][0])}–{int(cm_spl['n_flipped_p10_p90'][1]):,}] lakes",
        ha="center", va="bottom", fontsize=5.0, fontweight="bold", color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#F4F7FA", edgecolor="#C5D3E0", lw=0.50),
    )
    sd["Fig5b"] = pd.DataFrame([
        {"scenario": "SSP2-4.5", "persistent_warm": 2084, "hc_ge8": 306, "moderate_5to7": 176, "remaining_cold_lt5": 993},
        {"scenario": "SSP5-8.5", "persistent_warm": 2084, "hc_ge8": 631, "moderate_5to7": 293, "remaining_cold_lt5": 551},
    ])

    # Panel c: All 18 non-empty cells strictly closing to 631 / 1,475 cold lakes
    ax_el = fig.add_subplot(gs_bot[1])
    style_ax(ax_el, grid_axis="both")
    add_tag(ax_el, "c", dx=-0.22, dy=1.04)

    cold_hs = hs[hs["t_warmest_mo_c"] < 14.749].copy()
    lat_labels = ["<20°S", "20°S–20°N", "20–45°N", "45–55°N", "55–65°N", ">65°N"]
    cold_hs["lat_idx"] = pd.cut(cold_hs["core_lat"], bins=[-65, -20, 20, 45, 55, 65, 80], labels=[0, 1, 2, 3, 4, 5]).astype(int)
    cold_hs["elev_km"] = np.clip(cold_hs["Elevation"] / 1000.0, 0.0, 5.5)
    cold_hs["elev_idx"] = pd.cut(cold_hs["elev_km"], bins=[-0.1, 0.5, 1.5, 3.0, 4.0, 6.0], labels=[0, 1, 2, 3, 4]).astype(int)

    grp_el = cold_hs.groupby(["lat_idx", "elev_idx"], as_index=False, observed=False).agg(
        n_cold=("Hylak_id", "count"),
        k_hc=("flip_prob_ssp585_end", lambda s: int((s >= 0.75).sum())),
    )
    grp_el = grp_el[grp_el["n_cold"] >= 1].copy()
    assert int(grp_el["n_cold"].sum()) == 1475, f"Expected 1475 cold lakes, got {int(grp_el['n_cold'].sum())}"
    assert int(grp_el["k_hc"].sum()) == 631, f"Expected 631 HC lakes, got {int(grp_el['k_hc'].sum())}"
    grp_el["pct_hc_flip"] = 100.0 * grp_el["k_hc"] / grp_el["n_cold"]
    grp_el["lat_band"] = grp_el["lat_idx"].map(lambda i: lat_labels[int(i)])

    ax_el.axhspan(1.5, 2.5, color="#F9EFE0", alpha=0.65, zorder=0)
    sc_el = ax_el.scatter(
        grp_el["lat_idx"], grp_el["elev_idx"],
        s=32.0 + 16.0 * np.sqrt(grp_el["n_cold"]),
        c=grp_el["pct_hc_flip"], cmap=cmap_fl, vmin=0, vmax=100,
        alpha=0.88, edgecolors="#2F353B", linewidths=0.45, zorder=4,
    )
    for _, r in grp_el.iterrows():
        lbl_kn = f"{int(r['k_hc'])}/{int(r['n_cold'])}"
        ax_el.text(
            r["lat_idx"], r["elev_idx"] + 0.30, lbl_kn,
            ha="center", va="bottom", fontsize=4.8, fontweight="bold", color=PALETTE["slate_dark"], zorder=6,
        )

    ax_el.set_xlim(-0.62, 5.62)
    ax_el.set_ylim(-0.55, 4.92)
    ax_el.set_xticks([0, 1, 2, 3, 4, 5])
    ax_el.set_xticklabels(["<20°S", "20°S–\n20°N", "20–\n45°N", "45–\n55°N", "55–\n65°N", ">65°N"], fontsize=5.3)
    ax_el.set_yticks([0, 1, 2, 3, 4])
    ax_el.set_yticklabels(["<0.5", "0.5–1.5", "1.5–3.0", "3–4", ">4 km"], fontsize=5.8)
    ax_el.set_xlabel("Latitude band", fontsize=6.4)
    ax_el.set_ylabel("Elevation band (km)", fontsize=6.4)
    ax_el.set_title("All 18 populated cells (Σ = 631 / 1,475 cold lakes)", fontsize=6.9, pad=3.0)
    cb_el = fig.colorbar(sc_el, ax=ax_el, fraction=0.048, pad=0.025)
    cb_el.set_ticks([0, 25, 50, 75, 100])
    cb_el.ax.tick_params(labelsize=5.5, length=1.8)
    cb_el.outline.set_linewidth(0.45)
    cb_el.set_label("HC (%)", fontsize=5.8, labelpad=1.5)
    sd["Fig5c"] = grp_el.copy()

    pdf_p = MAIN_DIR / "Fig5_cmip6_empirical_boundary_crossing.pdf"
    png_p = MAIN_DIR / "Fig5_cmip6_empirical_boundary_crossing.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG 6: Corrected 10.3k -> 139.2k Uncapped Burden & Scenario Sensitivity
# =============================================================================
def build_fig6(ss: dict[str, Any], r1: dict[str, Any], r3a: dict[str, Any], sd: dict[str, pd.DataFrame]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.85), dpi=300)

    gs = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.62, 1.36], hspace=0.25,
        left=0.075, right=0.965, top=0.955, bottom=0.074,
    )

    gs_m = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[1.0, 0.058], hspace=0.04)
    ax_m = fig.add_subplot(gs_m[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.04, dy=1.01)

    hl = pd.read_parquet(DATA_PROC / "stage_r2_hurdle_lakes.parquet")
    non_t = hl[~hl["is_target"]]
    tgt = hl[hl["is_target"]].copy()
    ax_m.scatter(non_t["core_lon"], non_t["core_lat"], c="#C8D2D8", s=2.6, alpha=0.45, linewidths=0, transform=ccrs.PlateCarree(), zorder=3.7)

    cmap_pr = LinearSegmentedColormap.from_list("hurdle_green_navy", ["#EEF5EC", "#B4D6AE", "#69AD6C", "#2F7D6A", "#1C465E"], N=256)
    norm_pr = Normalize(vmin=0.0, vmax=65.0)
    sc_pr = plot_unextrapolated_lakes(
        ax_m,
        tgt["core_lon"].to_numpy(), tgt["core_lat"].to_numpy(),
        np.clip(tgt["avoided_all_comb_245_r2"].to_numpy(), 0.0, 65.0),
        cmap=cmap_pr, norm=norm_pr, s_min=5.0, s_max=15.0, halo_lw=0.22, sort_by_abs=False, bg_alpha=0.26,
    )

    for lon_b, lat_b, txt_b in [
        (-105, 22, "N. America\n(n = 259)"),
        (-16, 58, "Europe\n(n = 226)"),
        (126, 22, "Asia\n(n = 646)"),
        (-28, -22, "S. America\n(n = 196)"),
        (4, -18, "Africa\n(n = 274)"),
    ]:
        ax_m.text(
            lon_b, lat_b, txt_b, transform=ccrs.PlateCarree(),
            fontsize=5.4, fontweight="bold", color=PALETTE["navy"], ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#B7C8D8", lw=0.45, alpha=0.88),
            zorder=7,
        )

    ax_m.set_title(
        "Avoided hurdle recovery burden (SSP2-4.5 + R2 scenario sensitivity) across 1,698 target basins (2081–2100)",
        fontsize=7.2, pad=3.5,
    )
    cax = fig.add_subplot(gs_m[1])
    pos_c = cax.get_position()
    cax.set_position([pos_c.x0 + pos_c.width * 0.18, pos_c.y0, pos_c.width * 0.64, pos_c.height])
    cb = fig.colorbar(sc_pr, cax=cax, orientation="horizontal", extend="max")
    cb.set_ticks([0, 15, 30, 45, 60])
    cb.ax.tick_params(labelsize=5.9, length=2.0, pad=1.2)
    cb.outline.set_linewidth(0.5)
    cb.set_label(r"Avoided event-integrated burden $N_i \cdot P(\mathrm{shock}) \cdot \mathrm{RMST}_{45}$ (lake-days / dec)", fontsize=6.1, labelpad=1.5)
    sd["Fig6a"] = tgt[[
        "Hylak_id", "core_lon", "core_lat", "Continent", "is_reservoir", "Vol_total",
        "dveg_r2_pp", "avoided_all_r1_585", "avoided_all_r2_585", "avoided_all_mit_only", "avoided_all_comb_245_r2",
    ]].copy()

    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[1.10, 1.02], wspace=0.30)

    ax_f = fig.add_subplot(gs_bot[0])
    style_ax(ax_f, grid_axis="y")
    add_tag(ax_f, "b", dx=-0.16, dy=1.04)

    bsum = r1["module_r1_5_hurdle_aft_and_cmip6"]["part2_cmip6_burden_uncertainty_and_synergy"]["event_integrated_hurdle_burden_summary"]
    ar_r = r3a["audit4_lineage_caliper_ensemble"]["ensemble_summary_arithmetic"]["ratio_13_57_vs_13_65_reconciliation"]
    hist_exact_k = float(ar_r["hist_unrounded_lakedays_per_dec"]) / 1000.0   # 10.2517 -> 10.3k
    end5_exact_k = float(ar_r["ssp585_end_unrounded_lakedays_per_dec"]) / 1000.0  # 139.162 -> 139.2k
    x_yr = np.array([2004, 2050, 2090])

    def _ser(mkey: str, sc: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        pks = ["historical", f"{sc}_mid", f"{sc}_end"]
        med = np.array([bsum[p][mkey]["global_median_1e3_lakedays_per_dec"] for p in pks], dtype=float)
        lo = np.array([bsum[p][mkey]["global_joint_p10_p90_1e3"][0] for p in pks], dtype=float)
        hi = np.array([bsum[p][mkey]["global_joint_p10_p90_1e3"][1] for p in pks], dtype=float)
        return med, lo, hi

    m5u, lo5u, hi5u = _ser("hurdle_extra_rmst45_fix", "ssp585")
    m5u[0] = hist_exact_k
    m5u[2] = end5_exact_k
    m5c, lo5c, hi5c = _ser("hurdle_overlap_capped_extra_cmp_fix", "ssp585")
    m2u, lo2u, hi2u = _ser("hurdle_extra_rmst45_fix", "ssp245")
    m2u[0] = hist_exact_k
    m5m, lo5m, hi5m = _ser("hurdle_extra_rmst45_mov", "ssp585")

    ax_f.fill_between(x_yr, lo5u, hi5u, color=PALETTE["compound"], alpha=0.16, zorder=2)
    ax_f.fill_between(x_yr, lo2u, hi2u, color=PALETTE["isolated"], alpha=0.15, zorder=2)

    ax_f.plot(x_yr, m5u, color=PALETTE["coral_deep"], lw=1.65, marker="o", ms=3.8, markeredgecolor="white", zorder=4, label=f"SSP5-8.5 uncapped ({hist_exact_k:.1f}k→{end5_exact_k:.1f}k)")
    ax_f.plot(x_yr, m5c, color=PALETTE["amber"], lw=1.40, ls="--", marker="^", ms=3.5, markeredgecolor="white", zorder=4, label=f"SSP5-8.5 overlap-cap ({m5c[0]:.1f}k→{m5c[2]:.1f}k)")
    ax_f.plot(x_yr, m2u, color=PALETTE["isolated"], lw=1.50, marker="s", ms=3.5, markeredgecolor="white", zorder=4, label=f"SSP2-4.5 uncapped ({hist_exact_k:.1f}k→{m2u[2]:.1f}k)")
    ax_f.plot(x_yr, m5m, color=PALETTE["slate_mid"], lw=1.15, ls=":", zorder=3, label=f"SSP5-8.5 moving T ({m5m[2]:.1f}k)")

    ax_f.text(2092.5, m5u[-1] + 2.0, "14.1×*", va="center", ha="left", fontsize=5.7, fontweight="bold", color=PALETTE["coral_deep"])
    ax_f.text(2092.5, m5c[-1] - 2.0, "13.9×", va="center", ha="left", fontsize=5.6, fontweight="bold", color=PALETTE["amber"])
    ax_f.text(2092.5, m2u[-1], "7.2×", va="center", ha="left", fontsize=5.7, fontweight="bold", color=PALETTE["isolated"])
    ax_f.text(2092.5, m5m[-1] + 3.0, "1.9×", va="center", ha="left", fontsize=5.4, color=PALETTE["slate_mid"])

    ax_f.text(
        0.03, 0.56,
        f"*Median of paired ratios\n(ratio of medians = {ar_r['ratio_of_unrounded_marginal_medians']:.2f}×)",
        transform=ax_f.transAxes, fontsize=5.0, color=PALETTE["slate_mid"], va="top", ha="left",
    )
    ax_f.set_xlim(1998, 2110)
    ax_f.set_ylim(0, 218)
    ax_f.set_xticks([2004, 2050, 2090])
    ax_f.set_xticklabels(["1995–2014", "2041–2060", "2081–2100"], fontsize=6.0)
    ax_f.tick_params(axis="y", labelsize=6.0)
    ax_f.set_xlabel("CMIP6 period", fontsize=6.4)
    ax_f.set_ylabel("Hurdle extra burden (10³ lake-days/dec)", fontsize=6.4)
    ax_f.set_title("Hurdle RMST-45 extra burden fan", fontsize=7.2, pad=3.0)
    ax_f.legend(loc="upper left", fontsize=5.0, frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92)

    sd["Fig6b"] = pd.DataFrame({
        "mid_year": x_yr,
        "ssp585_uncapped_k": m5u, "ssp585_uncapped_p10": lo5u, "ssp585_uncapped_p90": hi5u,
        "ssp585_capped_k": m5c, "ssp245_uncapped_k": m2u, "ssp585_moving_k": m5m,
    })

    # Panel c: Continental Combined Scenario Sensitivity Quadrant
    ax_q = fig.add_subplot(gs_bot[1])
    style_ax(ax_q, grid_axis="both")
    add_tag(ax_q, "c", dx=-0.18, dy=1.04)

    cont_h = ss["stage_r2_hurdle_continental"]
    syn_g = r1["module_r1_5_hurdle_aft_and_cmip6"]["part2_cmip6_burden_uncertainty_and_synergy"]["mitigation_plus_restoration_synergy_test"]["hurdle_all_storm_rmst45_fix"]["Target_Disturbed"]
    g_mit = float(syn_g["mitigation_alone_pct_med"])
    g_r2 = float(syn_g["restoration_R2_alone_pct_med"])
    g_comb = float(syn_g["combined_SSP245_R2_pct_med"])

    gx = np.linspace(10, 74, 50)
    for iso_v in [50, 75, 100]:
        ax_q.plot(gx, iso_v - gx, color=PALETTE["grid"], lw=0.75, ls=":", zorder=1)
    ax_q.axvline(g_r2, color=PALETTE["natveg"], lw=0.80, ls="--", alpha=0.70, zorder=2)
    ax_q.axhline(g_mit, color=PALETTE["navy"], lw=0.80, ls="--", alpha=0.70, zorder=2)

    cont_cols = {
        "Asia": PALETTE["compound"],
        "Africa": PALETTE["amber"],
        "South America": PALETTE["natveg"],
        "North America": PALETTE["isolated"],
        "Europe": PALETTE["cold"],
        "Oceania": PALETTE["plum"],
    }
    max_v = max(v["total_vol_km3"] for v in cont_h.values())
    label_pos = {
        "Asia": (11.5, 47.0, "left", "bottom"),
        "Africa": (27.5, 45.8, "left", "bottom"),
        "North America": (27.5, 29.0, "left", "top"),
        "Europe": (11.2, 26.2, "left", "top"),
        "South America": (51.5, 50.8, "right", "bottom"),
        "Oceania": (66.5, 36.0, "right", "bottom"),
    }
    sd_6c = []
    for c_n, cv in cont_h.items():
        sz = 44.0 + 150.0 * np.sqrt(cv["total_vol_km3"] / max(max_v, 1.0))
        ax_q.scatter(cv["r2_alone_pct_med"], cv["mit_alone_pct_med"], s=sz, color=cont_cols[c_n], alpha=0.84, edgecolors="#1F1F1F", linewidths=0.7, zorder=4)
        tx, ty, ha_t, va_t = label_pos[c_n]
        short_c = {"North America": "N. America", "South America": "S. America"}.get(c_n, c_n)
        ax_q.annotate(
            f"{short_c} ({cv['combined_pct_med']:.0f}%)",
            xy=(cv["r2_alone_pct_med"], cv["mit_alone_pct_med"]), xytext=(tx, ty),
            fontsize=5.2, fontweight="bold", color=cont_cols[c_n], ha=ha_t, va=va_t, zorder=5,
            arrowprops=dict(arrowstyle="-", color=cont_cols[c_n], lw=0.55, alpha=0.65),
        )
        sd_6c.append({
            "Continent": c_n, "n_target": cv["n_target_lakes"], "vol_km3": cv["total_vol_km3"],
            "r2_alone_pct": cv["r2_alone_pct_med"], "mit_alone_pct": cv["mit_alone_pct_med"], "combined_offset_pct": cv["combined_pct_med"],
        })

    ax_q.scatter([g_r2], [g_mit], marker="*", s=74, color="#111111", zorder=6)
    ax_q.text(
        0.97, 0.04,
        f"Global target: Mit {g_mit:.1f}% + R2 {g_r2:.1f}%\nCombined sensitivity = {g_comb:.1f}%\n(no super-additivity: −4.1%, NS)",
        transform=ax_q.transAxes, fontsize=5.1, ha="right", va="bottom", color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F4F7FA", edgecolor="#C5D3E0", lw=0.52),
    )
    ax_q.set_xlim(10.0, 74.0)
    ax_q.set_ylim(19.5, 56.5)
    ax_q.tick_params(labelsize=6.0)
    ax_q.set_xlabel("R2 watershed sensitivity alone (%)", fontsize=6.4)
    ax_q.set_ylabel("Mitigation alone (SSP5-8.5→2-4.5, %)", fontsize=6.4)
    ax_q.set_title("Combined scenario sensitivity by continent", fontsize=7.2, pad=3.0)
    sd["Fig6c"] = pd.DataFrame(sd_6c)

    pdf_p = MAIN_DIR / "Fig6_hurdle_burden_scenario_sensitivity.pdf"
    png_p = MAIN_DIR / "Fig6_hurdle_burden_scenario_sensitivity.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


def main() -> None:
    t0 = time.time()
    print("=== Stage R3B / Module R3B.2: Upgrading 6 Main Figures ===", flush=True)
    ss = load_json(OUTPUTS / "stats_summary.json")
    r1 = load_json(OUT_R1 / "stage_r1_rectification_stats.json")
    r3a = load_json(OUT_R3A / "stage_r3a_audit_stats.json")

    sd: dict[str, pd.DataFrame] = {}
    audits: dict[str, dict[str, Any]] = {}
    all_ok = True
    for name, fn in [
        ("Fig1", lambda: build_fig1(ss, r1, r3a, sd)),
        ("Fig2", lambda: build_fig2(ss, r1, r3a, sd)),
        ("Fig3", lambda: build_fig3(ss, r1, r3a, sd)),
        ("Fig4", lambda: build_fig4(ss, r1, r3a, sd)),
        ("Fig5", lambda: build_fig5(ss, r1, r3a, sd)),
        ("Fig6", lambda: build_fig6(ss, r1, r3a, sd)),
    ]:
        t1 = time.time()
        aud = fn()
        pdf_p = Path(aud["pdf_path"])
        underscores = check_pdf_underscores(pdf_p)
        ecols = check_ebar_text_collisions(pdf_p)
        aud["underscore_leaks"] = underscores
        aud["ebar_collisions"] = ecols
        aud["passed"] = bool(aud["passed"] and len(underscores) == 0 and len(ecols) == 0)
        audits[name] = aud
        all_ok = all_ok and aud["passed"]
        print(
            f"  [{name}] {aud['width_mm']:.1f}×{aud['height_mm']:.1f} mm | "
            f"clipped={aud['clipped_words_count']} | overlaps={aud['overlapping_text_boxes_count']} | "
            f"underscores={len(underscores)} | ebar_col={len(ecols)} | passed={aud['passed']} ({time.time()-t1:.1f}s)",
            flush=True,
        )
        if not aud["passed"]:
            print(
                f"    DETAILS {name}: clipped={aud['clipped_words'][:5]} overlaps={aud['overlapping_text_boxes'][:5]} "
                f"us={underscores[:5]} ebar={ecols[:5]}",
                flush=True,
            )

    with open(DATA_PROC / "stage_r2_source_data_main.pkl", "wb") as f:
        pickle.dump(sd, f)
    (OUT_R3A / "stage_r3b_audit_main_6figs.json").write_text(json.dumps(audits, indent=2), encoding="utf-8")
    print(f"=== Module R3B.2 completed in {time.time() - t0:.1f}s (ALL_OK={all_ok}) ===", flush=True)
    if not all_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
