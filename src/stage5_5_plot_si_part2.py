#!/usr/bin/env python3
"""
Stage 5.5 Supplementary Atlas — Part 2 (Figs. S09–S16).
Generates 8 independent publication-grade Supplementary Figures (183 mm width, PDF + 300 DPI PNG),
including the 10-GCM Small Multiples Crossing Atlas (Fig. S15) and Dual Restoration Maps (Fig. S16),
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
from scipy.stats import norm as sp_norm

ROOT = Path(".")
sys.path.insert(0, str(ROOT))

from src.stage5_5_carto_utils import (
    DOUBLE_COL_IN,
    PALETTE,
    add_tag,
    apply_nature_carto_style,
    audit_pdf_figure,
    fmt_sig,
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
# FIG S09: Warming Year-Gap Distribution, Near-Year Caliper & DID Robustness
# =============================================================================
def build_s09(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.75), dpi=300)
    gs_o = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[0.95, 1.05], hspace=0.42, left=0.095, right=0.965, top=0.945, bottom=0.088)
    gs_t = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_o[0], width_ratios=[1.0, 1.15], wspace=0.52)

    m2 = ss["stage3b_formal_modeling"]["module2_causal_twfe_did"]
    ax_a = fig.add_subplot(gs_t[0])
    style_ax(ax_a, grid_axis="y")
    add_tag(ax_a, "a", dx=-0.18, dy=1.04)

    pb_yr = pl.read_parquet(DATA_PROC / "stage2_matched_pairs.parquet").select(["year_c", "year_i"]).to_pandas()
    yd = (pb_yr["year_c"] - pb_yr["year_i"]).to_numpy()
    cnts, edges = np.histogram(yd, bins=np.arange(-20.5, 21.5, 1.0))
    mids = 0.5 * (edges[:-1] + edges[1:])
    in_ny = np.abs(mids) <= 3.0
    ax_a.bar(mids[~in_ny], cnts[~in_ny], width=0.88, color=PALETTE["isolated"], alpha=0.55, label="All pairs (+2.24 yr)")
    ax_a.bar(mids[in_ny], cnts[in_ny], width=0.88, color=PALETTE["compound"], alpha=0.88, label="Near-yr ≤3 (4,419)")
    ax_a.axvline(0, color=PALETTE["slate_dark"], lw=0.75, ls="--")
    ax_a.set_xlim(-19.5, 19.5); ax_a.set_ylim(0, 1080)
    ax_a.set_xlabel("Matched pair year gap (Compound − Isolated, yr)")
    ax_a.set_ylabel("Matched pairs (n)")
    ax_a.set_title("Pair year gap & near-year caliper", fontsize=7.2)
    ax_a.legend(loc="upper right", fontsize=5.5)

    ax_b = fig.add_subplot(gs_t[1])
    style_ax(ax_b, grid_axis="x")
    add_tag(ax_b, "b", dx=-0.34, dy=1.04)
    ci_m = m2["continuous_interactions_twfe"]
    srows = [
        (r"$T_{\mathrm{warm}}$ (Vis, TWFE)", ci_m["primary_twfe"]["t_warmest_mo_c"]["vis"]["lag_slope"], PALETTE["compound"]),
        (r"$T_{\mathrm{warm}}$ (Vis, ≤3 yr)", ci_m["near_yr3_caliper_m2"]["t_warmest_mo_c"]["vis"]["lag_slope"], PALETTE["amber"]),
        (r"$T_{\mathrm{warm}}$ (Sat, ≤3 yr)", ci_m["near_yr3_caliper_m2"]["t_warmest_mo_c"]["sat"]["lag_slope"], PALETTE["plum"]),
        (r"$T_{\mathrm{ann}}$ (Vis, TWFE)", ci_m["primary_twfe"]["t_annual_mean_c"]["vis"]["lag_slope"], PALETTE["compound"]),
        (r"$T_{\mathrm{ann}}$ (Vis, ≤3 yr)", ci_m["near_yr3_caliper_m2"]["t_annual_mean_c"]["vis"]["lag_slope"], PALETTE["amber"]),
        (r"$T_{\mathrm{ann}}$ (Sat, ≤3 yr)", ci_m["near_yr3_caliper_m2"]["t_annual_mean_c"]["sat"]["lag_slope"], PALETTE["plum"]),
    ]
    yb = np.arange(len(srows))[::-1]
    for y_i, (lbl, d, col) in zip(yb, srows):
        c, lo, hi, pv = float(d["coef"]) * 10, float(d["ci95"][0]) * 10, float(d["ci95"][1]) * 10, float(d["p"])
        ax_b.errorbar(c, y_i, xerr=[[c - lo], [hi - c]], fmt="o", color=col, ecolor=col, elinewidth=1.05, capsize=2.1, ms=4.0, markeredgecolor="white", zorder=4)
        ax_b.text(0.004, y_i, f"P={pv:.1e}" if pv < 1e-3 else f"P={pv:.3f}", ha="left", va="center", fontsize=5.5, color=PALETTE["slate_mid"])
    ax_b.axvline(0, color=PALETTE["slate_dark"], lw=0.75, ls="--")
    ax_b.set_yticks(yb); ax_b.set_yticklabels([r[0] for r in srows], fontsize=5.8)
    ax_b.set_xlim(-0.062, 0.028); ax_b.set_xlabel("Thermal interaction slope (per +10 °C)")
    ax_b.set_title("Thermal slope immune to warming trend", fontsize=7.2)

    ax_c = fig.add_subplot(gs_o[1])
    style_ax(ax_c, grid_axis="y")
    add_tag(ax_c, "c", dx=-0.09, dy=1.04)
    rt, rny, rns = m2["regime_primary_twfe"], m2["regime_near_yr3_caliper_m2_no_yrfe"], m2["regime_no_subseq_45d"]
    regs = [("Global_All", "Global All"), ("Warm_Temp_ABC", "Warm (A–C)"), ("Warm_ABC_Disturbed_lt70", "Warm Disturbed"),
            ("Reservoirs_All", "Reservoirs"), ("Koppen_E_Polar_Alpine", "Polar / Alpine (E)")]
    ests = [("Primary TWFE", -0.24, PALETTE["compound"], "o"), ("Near-Year ≤3 yr", -0.08, PALETTE["amber"], "s"),
            ("DID (Lag − Pre)", +0.08, PALETTE["isolated"], "^"), ("No subseq. 45 d storm", +0.24, PALETTE["natveg"], "D")]
    for i, (rk, rlbl) in enumerate(regs):
        eds = [rt[rk]["vis"]["lag_primary_twfe"]["effect"], rny[rk]["vis_lag_m2"]["effect"],
               rt[rk]["vis"]["lag_did_twfe"]["effect"], rns[rk]["vis"]["lag_primary_twfe"]["effect"]]
        for (el, dx_o, col, mk), ed in zip(ests, eds):
            c, lo, hi = float(ed["coef"]), float(ed["ci95"][0]), float(ed["ci95"][1])
            ax_c.errorbar(i + dx_o, c, yerr=[[c - lo], [hi - c]], fmt=mk, color=col, ecolor=col, elinewidth=1.0, capsize=2.0, ms=4.0, markeredgecolor="white", label=el if i == 0 else None, zorder=4)
    ax_c.axhline(0, color=PALETTE["slate_dark"], lw=0.75, ls="--")
    ax_c.set_xticks(np.arange(5)); ax_c.set_xticklabels([r[1] for r in regs], fontsize=6.4)
    ax_c.set_ylim(-0.145, 0.145); ax_c.set_ylabel("Lag visible clarity effect (16–45 d)")
    ax_c.set_title("Multi-estimator endogeneity and storm-interference robustness", fontsize=7.3)
    ax_c.legend(loc="upper left", ncol=4, fontsize=5.7, columnspacing=1.0)

    pdf_p, png_p = SI_DIR / "Fig_S09_warming_yeargap_nearyear_did.pdf", SI_DIR / "Fig_S09_warming_yeargap_nearyear_did.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S10: 12-Specification Event-Definition Hinton Area-Color Significance Matrix
# =============================================================================
def build_s10(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.60), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, wspace=0.22, hspace=0.38, left=0.14, right=0.96, top=0.935, bottom=0.085)

    sm = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_sensitivity_matrix.parquet").to_pandas()
    rspecs = [("P85", "14d", "P85 (14 d)"), ("P90", "14d", "P90 (14 d)"), ("P95", "14d", "P95 (14 d)"), ("P90", "7d", "P90 (7 d)")]
    cspecs = ["HW3d", "HW5d", "HW7d"]; clbls = ["HW ≥ 3 d", "HW ≥ 5 d", "HW ≥ 7 d"]

    panels = [
        ("a", "therm_slope_vis", "therm_slope_vis_p", "Annual-mean T slope (per +10 °C)", 10.0, 0.028, PALETTE["coral_deep"]),
        ("b", "warm_tstar_vis", "warm_tstar_vis_p", "Warm regime clarity loss", 1.0, 0.044, PALETTE["compound"]),
        ("c", "z_R_red_lag", "z_R_red_lag_p", "Lag red turbidity (z-score)", 1.0, 0.090, "#B85545"),
        ("d", "z_green_peak_lag", "z_green_peak_lag_p", "Lag green-peak algae (z-score)", 1.0, 0.046, PALETTE["natveg"]),
    ]
    for ip, (tag, vcol, pcol, title, mult, vmax, base_col) in enumerate(panels):
        ax = fig.add_subplot(gs[ip // 2, ip % 2])
        ax.set_facecolor("#F8F9FA")
        add_tag(ax, tag, dx=-0.22 if ip % 2 == 0 else -0.10, dy=1.04)
        for i, (rt_s, ld_s, _) in enumerate(rspecs):
            for j, hw_s in enumerate(cspecs):
                r = sm[sm["cell_id"] == f"{rt_s}_{hw_s}_{ld_s}"].iloc[0]
                val = float(r[vcol]) * mult; pv = float(r[pcol])
                side = 0.28 + 0.56 * np.sqrt(np.clip(abs(val) / vmax, 0.0, 1.0))
                alpha_c = 0.90 if pv < 0.05 else 0.42
                rect = mpatches.Rectangle((j - side / 2, i - side / 2), side, side, facecolor=base_col, alpha=alpha_c, edgecolor="#1F1F1F" if (i == 1 and j == 1) else "white", lw=1.3 if (i == 1 and j == 1) else 0.6, zorder=3)
                ax.add_patch(rect)
                st = fmt_sig(pv)
                ax.text(j, i, f"{val:+.3f}\n{st}" if st else f"{val:+.3f}", ha="center", va="center", fontsize=5.7, fontweight="bold" if st else "regular", color="white" if (alpha_c > 0.6 and side > 0.50) else PALETTE["slate_dark"], zorder=4)
        ax.set_xlim(-0.55, 2.55); ax.set_ylim(3.55, -0.55)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(clbls, fontsize=6.2)
        ax.set_yticks([0, 1, 2, 3])
        ax.set_yticklabels([x[2] for x in rspecs] if ip % 2 == 0 else [], fontsize=6.1)
        ax.set_title(title, fontsize=7.2, pad=3.5)
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.55); sp.set_edgecolor(PALETTE["slate_mid"])

    pdf_p, png_p = SI_DIR / "Fig_S10_sensitivity_12specs_hinton_matrix.pdf", SI_DIR / "Fig_S10_sensitivity_12specs_hinton_matrix.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S11: Morphometric Bimodal Spatial Map & 3x3 Depth x Residence Time Matrix
# =============================================================================
def build_s11(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.25), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.95, 1.15], hspace=0.30, left=0.095, right=0.955, top=0.955, bottom=0.080)

    hs = pl.read_parquet(DATA_PROC / "stage4_plot_ready_lake_hotspots.parquet").to_pandas()
    warm_m = hs[hs["t_warmest_mo_c"] >= 14.749].copy()
    warm_m["morph_grp"] = np.where(
        (warm_m["Depth_avg"] <= 3.0) & (warm_m["Res_time"] > 30) & (warm_m["Res_time"] <= 365), "Shallow–Interm. peak",
        np.where((warm_m["Depth_avg"] > 10.0) & (warm_m["Res_time"] > 365), "Deep–Long algal lock-in", "Other warm basins")
    )

    ax_m = fig.add_subplot(gs[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.05, dy=1.01)
    for grp, col, sz, zo in [
        ("Other warm basins", "#C8CED4", 4.0, 3.8),
        ("Shallow–Interm. peak", PALETTE["amber"], 11.5, 4.8),
        ("Deep–Long algal lock-in", PALETTE["coral_deep"], 12.0, 5.2),
    ]:
        sub = warm_m[warm_m["morph_grp"] == grp]
        ax_m.scatter(sub["core_lon"], sub["core_lat"], c=col, s=sz, alpha=0.88, edgecolors="white", linewidths=0.28, transform=ccrs.PlateCarree(), zorder=zo, label=f"{grp} (n={len(sub)})")
    ax_m.set_title("Global distribution of warm-regime bimodal morphometric vulnerability peaks", fontsize=7.3, pad=3.5)
    ax_m.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=5.6, frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92)

    gs_b = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], wspace=0.38)
    h2 = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_h2_phasespace.parquet").filter(pl.col("scope") == "Warm_Twarm_ge1475").to_pandas()
    d_ord = ["Shallow (<=3 m)", "Medium (3-10 m)", "Deep (>10 m)"]
    r_ord = ["Short (<=30 d)", "Intermediate (30-365 d)", "Long (>365 d)"]

    for ip, (tag, vcol, pcol, title, cmap, norm) in enumerate([
        ("b", "vis_coef", "vis_p", r"Warm ($T_{\mathrm{warm}}\geq 14.75$ °C) lag clarity", make_div_cmap(), TwoSlopeNorm(vmin=-0.065, vcenter=0.0, vmax=0.035)),
        ("c", "z_green_peak_coef", None, r"Warm ($T_{\mathrm{warm}}\geq 14.75$ °C) green-peak", make_seq_green_cmap(), Normalize(-0.04, 0.12)),
    ]):
        ax = fig.add_subplot(gs_b[ip])
        add_tag(ax, tag, dx=-0.24, dy=1.05)
        mat = np.full((3, 3), np.nan); mat_n = np.zeros((3, 3), dtype=int); mat_p = np.ones((3, 3))
        for _, r in h2.iterrows():
            ii, jj = d_ord.index(r["depth_bin"]), r_ord.index(r["res_time_bin"])
            mat[ii, jj] = float(r[vcol]); mat_n[ii, jj] = int(r["n_lakes"])
            if pcol: mat_p[ii, jj] = float(r[pcol])
        im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
        for ii in range(3):
            for jj in range(3):
                v = mat[ii, jj]; st = fmt_sig(mat_p[ii, jj]) if pcol else ""
                tc = "white" if ((ip == 0 and v <= -0.048) or (ip == 1 and v >= 0.095)) else PALETTE["slate_dark"]
                ax.text(jj, ii, f"{v:+.3f}{st}\n(n={mat_n[ii,jj]})", ha="center", va="center", fontsize=5.8, fontweight="bold" if st else "regular", color=tc)
                if ip == 0 and mat_p[ii, jj] < 0.05:
                    ax.add_patch(mpatches.Rectangle((jj - 0.48, ii - 0.48), 0.96, 0.96, fill=False, edgecolor="#111111", lw=1.3))
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["≤30 d", "30–365 d", ">365 d"], fontsize=6.0)
        ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["Shallow\n(≤3 m)", "Medium\n(3–10 m)", "Deep\n(>10 m)"], fontsize=6.0)
        ax.set_xlabel("Hydraulic residence time"); ax.set_title(title, fontsize=7.0, pad=3.0)
        cb = fig.colorbar(im, ax=ax, fraction=0.052, pad=0.03)
        cb.ax.tick_params(labelsize=5.4, length=1.8)

    pdf_p, png_p = SI_DIR / "Fig_S11_morphometric_bimodal_map_surface.pdf", SI_DIR / "Fig_S11_morphometric_bimodal_map_surface.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S12: Artificial Reservoirs vs Natural Lakes Global Map & Continental Comparison
# =============================================================================
def build_s12(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.10), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[2.05, 1.0], hspace=0.28, left=0.120, right=0.965, top=0.955, bottom=0.080)

    lk_df = pl.read_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet").to_pandas()
    nat = lk_df[lk_df["lake_type_label"] != "Reservoir"].dropna(subset=["mean_d_lag_vis_twfe"])
    res = lk_df[lk_df["lake_type_label"] == "Reservoir"].dropna(subset=["mean_d_lag_vis_twfe"])

    ax_m = fig.add_subplot(gs[0], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_m, rivers=True, graticules=True)
    add_tag(ax_m, "a", dx=-0.05, dy=1.01)
    ax_m.scatter(nat["core_lon"], nat["core_lat"], c=PALETTE["isolated"], s=4.8, alpha=0.58, linewidths=0, transform=ccrs.PlateCarree(), zorder=4.0, label="Natural lakes (n = 2,893)")
    ax_m.scatter(res["core_lon"], res["core_lat"], c=PALETTE["coral_deep"], s=15.0, marker="D", alpha=0.92, edgecolors="white", linewidths=0.30, transform=ccrs.PlateCarree(), zorder=5.2, label="Artificial reservoirs (n = 532)")
    ax_m.set_title("Global distribution of paired artificial reservoirs vs. natural lakes (n = 3,425)", fontsize=7.4, pad=3.5)
    ax_m.legend(loc="lower left", bbox_to_anchor=(0.01, 0.02), fontsize=5.8, frameon=True, facecolor="white", edgecolor=PALETTE["grid"], framealpha=0.92)

    ax_b = fig.add_subplot(gs[1])
    style_ax(ax_b, grid_axis="y")
    add_tag(ax_b, "b", dx=-0.09, dy=1.05)
    conts = ["Asia", "North America", "Europe", "South America", "Africa", "Oceania"]
    short_c = ["Asia", "N. Amer.", "Europe", "S. Amer.", "Africa", "Oceania"]
    ci_lo_all, ci_hi_all = [], []
    for i, c_n in enumerate(conts):
        vn = nat[nat["Continent"] == c_n]["mean_d_lag_vis_twfe"].to_numpy()
        vr = res[res["Continent"] == c_n]["mean_d_lag_vis_twfe"].to_numpy()
        if len(vn) >= 5:
            mn, sn = float(np.mean(vn)), float(np.std(vn) / np.sqrt(len(vn)))
            ci_lo_all.append(mn - 1.96 * sn); ci_hi_all.append(mn + 1.96 * sn)
            ax_b.errorbar(i - 0.14, mn, yerr=1.96 * sn, fmt="o", color=PALETTE["isolated"], ecolor=PALETTE["isolated"], elinewidth=1.1, capsize=2.3, ms=4.5, markeredgecolor="white", label="Natural lakes" if i == 0 else None, zorder=4)
        if len(vr) >= 5:
            mr, sr = float(np.mean(vr)), float(np.std(vr) / np.sqrt(len(vr)))
            ci_lo_all.append(mr - 1.96 * sr); ci_hi_all.append(mr + 1.96 * sr)
            ax_b.errorbar(i + 0.14, mr, yerr=1.96 * sr, fmt="D", color=PALETTE["coral_deep"], ecolor=PALETTE["coral_deep"], elinewidth=1.1, capsize=2.3, ms=4.5, markeredgecolor="white", label="Artificial reservoirs" if i == 0 else None, zorder=4)
    ax_b.axhline(0, color=PALETTE["slate_dark"], lw=0.75, ls="--")
    ax_b.set_xticks(np.arange(6)); ax_b.set_xticklabels(short_c, fontsize=6.4)
    y_min_ci, y_max_ci = min(ci_lo_all), max(ci_hi_all)
    y_span = y_max_ci - y_min_ci
    ax_b.set_ylim(y_min_ci - 0.14 * y_span, y_max_ci + 0.16 * y_span)
    ax_b.set_ylabel("Mean lag clarity response\n(16–45 d, TWFE)")
    ax_b.set_title("Reservoir vs. natural lake compound vulnerability across continents (mean ± 95% CI)", fontsize=7.1, pad=3.0)
    ax_b.legend(loc="lower right", ncol=2, fontsize=5.8)

    pdf_p, png_p = SI_DIR / "Fig_S12_reservoirs_vs_natural_lakes_map.pdf", SI_DIR / "Fig_S12_reservoirs_vs_natural_lakes_map.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S13: Interval-Censored Turnbull Survival Curves & Weibull AFT Cumulative Recovery
# =============================================================================
def build_s13(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 4.35), dpi=300)
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.28, left=0.085, right=0.965, top=0.90, bottom=0.13)

    s0 = load_json(OUTPUTS / "stage0_stats.json")
    scv = s0["specifications"]["q90_hw5"]["calibration_b_survival"]["B1_shocked_events"]["surv_curves"]

    ax_a = fig.add_subplot(gs[0])
    style_ax(ax_a, grid_axis="both")
    add_tag(ax_a, "a", dx=-0.16, dy=1.04)
    ax_a.step(scv["isolated"]["days"], scv["isolated"]["surv_prob"], where="post", color=PALETTE["isolated"], lw=1.55, label="Isolated storms (median 21.0 d)")
    ax_a.step(scv["compound"]["days"], scv["compound"]["surv_prob"], where="post", color=PALETTE["compound"], lw=1.60, label="Compound storms (median 26.0 d)")
    ax_a.axhline(0.5, color=PALETTE["slate_light"], lw=0.75, ls="--")
    ax_a.annotate("Median +5.0 d\n(Turnbull)", xy=(26, 0.5), xytext=(29.5, 0.65), fontsize=5.8, fontweight="bold", color=PALETTE["coral_deep"], arrowprops=dict(arrowstyle="->", color=PALETTE["coral_deep"], lw=0.8))
    ax_a.set_xlim(0, 45); ax_a.set_ylim(0.20, 1.03)
    ax_a.set_xlabel("Days post-storm")
    ax_a.set_ylabel("Unrecovered fraction S(t)")
    ax_a.set_title("Stage 0 in-situ Turnbull survival curves", fontsize=7.3)
    ax_a.legend(loc="lower left", fontsize=5.7)

    # Panel b: Regime-stratified Weibull AFT cumulative recovery probability 1 - S(t)
    ax_b = fig.add_subplot(gs[1])
    style_ax(ax_b, grid_axis="both")
    add_tag(ax_b, "b", dx=-0.16, dy=1.04)
    sft = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_survival_forest.parquet").filter(pl.col("model") == "weibull_aft")
    t_grid = np.linspace(0.5, 45.0, 200)
    rho_w = float(np.exp(ss["stage4_cmip6_projections"]["coupled_stage3b_models"]["weibull_aft_continuous"]["rho_intercept"]))

    def _weib_rec(t: np.ndarray, med: float) -> np.ndarray:
        lam = med / (np.log(2.0) ** (1.0 / rho_w))
        return 1.0 - np.exp(-np.power(t / lam, rho_w))

    for rk, cidx, lbl_base, col, ls in [
        ("Cold_Twarm_lt1475_Intact_ge85", "vis", "Cold intact", PALETTE["cold"], "-"),
        ("Global_All", "vis", "Global all", PALETTE["isolated"], "--"),
        ("Warm_Twarm_ge1475", "vis", r"Warm ($T_{\mathrm{warm}}\geq 14.75$ °C)", PALETTE["compound"], "-"),
        ("Koppen_A_Tropical", "vis", "Tropical A", PALETTE["coral_deep"], ":"),
    ]:
        row = sft.filter((pl.col("regime_key") == rk) & (pl.col("clarity_index") == cidx)).to_dicts()[0]
        dtau = float(row["delta_tau50_days"])
        ax_b.plot(t_grid, _weib_rec(t_grid, float(row["med_cmp_days"])), color=col, lw=1.45, ls=ls, label=f"{lbl_base} (+{dtau:.2f} d)")
    ax_b.axhline(0.5, color=PALETTE["slate_light"], lw=0.75, ls="--")
    ax_b.set_xlim(0, 45); ax_b.set_ylim(0, 1.0)
    ax_b.set_xlabel("Days post-storm")
    ax_b.set_ylabel("Cumulative recovery probability")
    ax_b.set_title("Weibull AFT compound recovery trajectories", fontsize=7.3)
    ax_b.legend(loc="lower right", fontsize=5.6)

    pdf_p, png_p = SI_DIR / "Fig_S13_turnbull_aft_survival_curves.pdf", SI_DIR / "Fig_S13_turnbull_aft_survival_curves.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S14: CMIP6 Historical Spatial Validation Maps & Scatter (vs ERA5-Land)
# =============================================================================
def build_s14(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.00), dpi=300)
    gs = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1.15, 1.0], wspace=0.28, hspace=0.34, left=0.080, right=0.965, top=0.945, bottom=0.085)

    ed6 = pl.read_parquet(DATA_PROC / "stage5_cmip6_tann_and_val.parquet").to_pandas()
    hv = ss["stage4_cmip6_projections"]["historical_validation_vs_era5"]
    cmap_f = make_seq_warm_cmap(); norm_f = Normalize(0.0, 6.0)

    for ip, (tag, col_f, title) in enumerate([
        ("a", "era5_f_cmp_dec", "ERA5-Land observed compound freq. (2002–2024)"),
        ("b", "cmip6_mmm_f_cmp_dec", "CMIP6 10-GCM historical median (1995–2014)"),
    ]):
        ax = fig.add_subplot(gs[0, ip], projection=ccrs.EqualEarth())
        setup_global_map_ax(ax, rivers=False, graticules=True, scale="110m")
        add_tag(ax, tag, dx=-0.04, dy=1.02)
        sc = ax.scatter(ed6["core_lon"], ed6["core_lat"], c=np.clip(ed6[col_f], 0, 6), cmap=cmap_f, norm=norm_f, s=3.5, alpha=0.85, linewidths=0, transform=ccrs.PlateCarree(), zorder=4.5)
        ax.set_title(title, fontsize=6.6, pad=3.0)
        if ip == 1:
            cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.06, pad=0.04, extend="max")
            cb.set_ticks([0, 2, 4, 6]); cb.ax.tick_params(labelsize=5.4)
            cb.set_label("Compound events / decade", fontsize=5.8)

    ax_c = fig.add_subplot(gs[1, 0])
    style_ax(ax_c, grid_axis="both")
    add_tag(ax_c, "c", dx=-0.16, dy=1.04)
    ax_c.hexbin(ed6["era5_f_storm_dec"], ed6["cmip6_mmm_f_storm_dec"], gridsize=30, cmap=make_seq_blue_cmap(), mincnt=1, norm=LogNorm(1, 120), linewidths=0.05)
    ax_c.plot([0, 72], [0, 72], color=PALETTE["compound"], lw=1.0, ls="--")
    ax_c.text(0.04, 0.93, f"r = {hv['f_storm_spatial_pearson_r']:.2f}; ρ = {hv['f_storm_spatial_spearman_rho']:.2f}", transform=ax_c.transAxes, fontsize=5.8, va="top", bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["grid"], lw=0.55))
    ax_c.set_xlim(0, 72); ax_c.set_ylim(0, 72)
    ax_c.set_xlabel("ERA5-Land storm freq. (/dec)"); ax_c.set_ylabel("CMIP6 MMM storm freq. (/dec)")
    ax_c.set_title("Extreme rainstorm spatial skill", fontsize=7.0)

    ax_d = fig.add_subplot(gs[1, 1])
    style_ax(ax_d, grid_axis="both")
    add_tag(ax_d, "d", dx=-0.16, dy=1.04)
    ax_d.hexbin(ed6["era5_f_cmp_dec"], ed6["cmip6_mmm_f_cmp_dec"], gridsize=28, cmap=make_seq_warm_cmap(), mincnt=1, norm=LogNorm(1, 120), linewidths=0.05)
    ax_d.plot([0, 9], [0, 9], color=PALETTE["navy"], lw=1.0, ls="--")
    ax_d.text(0.04, 0.93, f"r = {hv['f_cmp_spatial_pearson_r']:.2f}; ρ = {hv['f_cmp_spatial_spearman_rho']:.2f}", transform=ax_d.transAxes, fontsize=5.8, va="top", bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["grid"], lw=0.55))
    ax_d.set_xlim(0, 9); ax_d.set_ylim(0, 9)
    ax_d.set_xlabel("ERA5-Land compound freq. (/dec)"); ax_d.set_ylabel("CMIP6 MMM compound freq. (/dec)")
    ax_d.set_title("Compound event spatial skill", fontsize=7.0)

    pdf_p, png_p = SI_DIR / "Fig_S14_cmip6_historical_spatial_validation.pdf", SI_DIR / "Fig_S14_cmip6_historical_spatial_validation.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S15: 10-GCM Small Multiples Atlas (2x5 Maps) + Parallel T_ann* Crossing Map
# =============================================================================
def build_s15(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 7.10), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.25, 1.35], hspace=0.18, left=0.025, right=0.975, top=0.955, bottom=0.055)

    # Top: 2x5 Small Multiples of all 10 independent CMIP6 GCMs (SSP5-8.5 end-century)
    gs_10 = gridspec.GridSpecFromSubplotSpec(2, 5, subplot_spec=gs[0], wspace=0.04, hspace=0.16)
    g10 = pl.read_parquet(CACHE_DIR / "figs15_10gcm_flip_atlas.parquet").to_pandas()
    pg = ss["stage4_cmip6_projections"]["per_gcm_summary"]
    gcm_order = sorted(pg.keys(), key=lambda k: -pg[k]["n_flipped_ssp585_end"])

    for idx_g, gname in enumerate(gcm_order):
        ax = fig.add_subplot(gs_10[idx_g // 5, idx_g % 5], projection=ccrs.EqualEarth())
        setup_global_map_ax(ax, rivers=False, graticules=False, scale="110m")
        sub = g10[g10["model"] == gname]
        w_b = sub[sub["is_hist_warm"]]
        c_b = sub[(~sub["is_hist_warm"]) & (~sub["is_flipped_585"])]
        f_b = sub[sub["is_flipped_585"]]
        ax.scatter(w_b["core_lon"], w_b["core_lat"], c="#DFC9C6", s=0.9, alpha=0.5, linewidths=0, transform=ccrs.PlateCarree(), zorder=3.5)
        ax.scatter(c_b["core_lon"], c_b["core_lat"], c=PALETTE["cold"], s=1.3, alpha=0.7, linewidths=0, transform=ccrs.PlateCarree(), zorder=4.0)
        ax.scatter(f_b["core_lon"], f_b["core_lat"], c=PALETTE["coral_deep"], s=2.4, alpha=0.92, linewidths=0, transform=ccrs.PlateCarree(), zorder=5.0)
        n_f = int(pg[gname]["n_flipped_ssp585_end"])
        ax.set_title(f"{gname} (n={n_f:,})", fontsize=5.3, pad=2.0)
        if idx_g == 0:
            add_tag(ax, "a", dx=-0.06, dy=1.08, fontsize=9.0)

    # Bottom: Full-width Parallel Annual-Mean Temperature Threshold Map (T_ann* = 10.82 C, 269 HC flipped)
    ax_b = fig.add_subplot(gs[1], projection=ccrs.EqualEarth())
    setup_global_map_ax(ax_b, rivers=True, graticules=True)
    add_tag(ax_b, "b", dx=-0.01, dy=1.01)

    ed6 = pl.read_parquet(DATA_PROC / "stage5_cmip6_tann_and_val.parquet").to_pandas()
    handles_b = []
    for cls, col, sz, ec, zo, lbl in [
        ("Persistent_Warm", "#DFC5C2", 3.2, "none", 3.8, "Persistent warm (n=1,197)"),
        ("Remaining_Cold", PALETTE["cold"], 4.2, "none", 4.0, "Remaining cold (n=1,944)"),
        ("Moderate_Flip", "#E8C66A", 6.5, "none", 4.6, "Moderate 5–7/10 GCMs (n=149)"),
        ("Newly_Flipped_HC", PALETTE["coral_deep"], 12.0, "white", 5.4, "High-conf. ≥8/10 GCMs (n=269)"),
    ]:
        sub = ed6[ed6["tann_class_ssp585_end"] == cls]
        ax_b.scatter(sub["core_lon"], sub["core_lat"], c=col, s=sz, alpha=0.92, edgecolors=ec, linewidths=0.30 if ec != "none" else 0.0, transform=ccrs.PlateCarree(), zorder=zo)
        handles_b.append(plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=col, ms=4.5, label=lbl))

    ax_b.set_title("Parallel annual-mean temperature empirical boundary crossing (10.82 °C, SSP5-8.5, 2081–2100)", fontsize=7.0, pad=3.5)
    ax_b.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.50, -0.02), ncol=4, fontsize=5.5, columnspacing=0.9)

    pdf_p, png_p = SI_DIR / "Fig_S15_cmip6_10gcm_small_multiples_tann.pdf", SI_DIR / "Fig_S15_cmip6_10gcm_small_multiples_tann.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


# =============================================================================
# FIG S16: Bounded Watershed Restoration R1 vs R2 Spatial Maps & Joint Uncertainty
# =============================================================================
def build_s16(ss: dict[str, Any]) -> dict[str, Any]:
    apply_nature_carto_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.00), dpi=300)
    gs = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.35, 1.0], hspace=0.30, left=0.085, right=0.965, top=0.945, bottom=0.085)

    p6 = pl.read_parquet(CACHE_DIR / "fig6_restoration_priority_lakes.parquet").to_pandas()
    tgt = p6[p6["is_target"]].copy()
    cmap_g = make_seq_green_cmap(); norm_g = Normalize(0, 60)

    gs_t = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0], wspace=0.06)
    for ip, (tag, col_v, title) in enumerate([
        ("a", "avoided_r1_all_585", "R1 moderate restoration (+7.8 pp nat. veg)"),
        ("b", "avoided_r2_all_585", "R2 ecological redline (+14.1 pp nat. veg)"),
    ]):
        ax = fig.add_subplot(gs_t[ip], projection=ccrs.EqualEarth())
        setup_global_map_ax(ax, rivers=False, graticules=True, scale="110m")
        add_tag(ax, tag, dx=-0.03, dy=1.02)
        sc = ax.scatter(tgt["core_lon"], tgt["core_lat"], c=np.clip(tgt[col_v], 0, 60), cmap=cmap_g, norm=norm_g, s=4.8, alpha=0.88, edgecolors="white", linewidths=0.18, transform=ccrs.PlateCarree(), zorder=4.8)
        ax.set_title(title, fontsize=6.6, pad=3.0)
        if ip == 1:
            cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.06, pad=0.04, extend="max")
            cb.set_ticks([0, 20, 40, 60]); cb.ax.tick_params(labelsize=5.4)
            cb.set_label("Avoided all-storm days / lake / dec (SSP5-8.5)", fontsize=5.6)

    # Bottom: Joint 10-GCM × 1,000-Bootstrap uncertainty intervals across Mid & End Century (dot-and-band, zero bar charts)
    gs_u = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[1], width_ratios=[0.24, 1.0], wspace=0.0)
    ax_u = fig.add_subplot(gs_u[1])
    style_ax(ax_u, grid_axis="x")
    add_tag(ax_u, "c", dx=-0.30, dy=1.05)

    wro = ss["stage4_cmip6_projections"]["watershed_restoration_offset"]
    syn = wro["mitigation_vs_restoration_synergy"]["end"]
    scw = wro["scenarios"]
    items = [
        ("R2 All-Storm (2-4.5 Mid)", scw["ssp245_mid"]["R2"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"], PALETTE["natveg"]),
        ("R2 All-Storm (5-8.5 Mid)", scw["ssp585_mid"]["R2"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"], "#6CA864"),
        ("R2 All-Storm (5-8.5 End)", syn["all_storm_lakedays_fix"]["restoration_r2_alone_under_585_pct"], "#4D8E45"),
        ("Mitig. Alone — All (End)", syn["all_storm_lakedays_fix"]["mitigation_585_to_245_alone_pct"], PALETTE["isolated"]),
        ("Synergy — All-Storm (End)", syn["all_storm_lakedays_fix"]["synergy_245_plus_r2_pct"], PALETTE["navy"]),
        ("Mitig. Alone — Cmp (End)", syn["extra_lag_lakedays_fix"]["mitigation_585_to_245_alone_pct"], PALETTE["amber"]),
        ("Synergy — Compound (End)", syn["extra_lag_lakedays_fix"]["synergy_245_plus_r2_pct"], PALETTE["coral_deep"]),
    ]
    yu = np.arange(len(items))[::-1]
    for y_i, (lbl, d, col) in zip(yu, items):
        med = float(d["median"])
        jp10, jp90 = float(d["joint_p10_p90"][0]), float(d["joint_p10_p90"][1])
        gp25, gp75 = float(d["gcm_iqr"][0]), float(d["gcm_iqr"][1])
        ax_u.plot([jp10, jp90], [y_i, y_i], color=col, lw=1.1, alpha=0.55, zorder=2)
        ax_u.plot([gp25, gp75], [y_i, y_i], color=col, lw=3.2, alpha=0.85, zorder=3)
        ax_u.scatter([med], [y_i], s=26, color="white", edgecolors=col, linewidths=1.2, zorder=4)
        ax_u.text(min(jp90, 118) + 2.0, y_i, f"{med:.1f}%", va="center", ha="left", fontsize=5.6, fontweight="bold", color=col)

    ax_u.axvline(0, color=PALETTE["slate_dark"], lw=0.7, ls="--")
    ax_u.set_yticks(yu); ax_u.set_yticklabels([x[0] for x in items], fontsize=5.8)
    ax_u.set_xlim(-8, 134)
    ax_u.set_xlabel("Offset of future climate-induced lag surge (%) — thick: GCM IQR; thin: joint p10–p90")
    ax_u.set_title("Joint 10-GCM × 1,000-bootstrap uncertainty across restoration & mitigation pathways", fontsize=7.0, pad=3.0)

    pdf_p, png_p = SI_DIR / "Fig_S16_restoration_r1_r2_uncertainty_maps.pdf", SI_DIR / "Fig_S16_restoration_r1_r2_uncertainty_maps.png"
    save_pub_figure(fig, pdf_p, png_p)
    return audit_pdf_figure(pdf_p, png_p)


def main() -> None:
    t0 = time.time()
    print("=== Stage 5.5 Supplementary Atlas Part 2 (Figs. S09–S16) ===", flush=True)
    ss = load_json(OUTPUTS / "stats_summary.json")
    audits = {}
    for name, fn in [
        ("Fig_S09", build_s09), ("Fig_S10", build_s10), ("Fig_S11", build_s11), ("Fig_S12", build_s12),
        ("Fig_S13", build_s13), ("Fig_S14", build_s14), ("Fig_S15", build_s15), ("Fig_S16", build_s16),
    ]:
        t1 = time.time()
        aud = fn(ss)
        audits[name] = aud
        print(f"  [{name}] {aud['width_mm']:.1f}×{aud['height_mm']:.1f} mm | clipped={aud['clipped_words_count']} | overlaps={aud['overlapping_text_boxes_count']} | passed={aud['passed']} ({time.time()-t1:.1f}s)", flush=True)
        if not aud["passed"]:
            print(f"    DETAILS {name}: clipped={aud['clipped_words'][:4]} overlaps={aud['overlapping_text_boxes'][:4]}", flush=True)

    with open(CACHE_DIR / "audit_si_part2.json", "w", encoding="utf-8") as f:
        json.dump(audits, f, indent=2)
    print(f"=== SI Part 2 completed in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
