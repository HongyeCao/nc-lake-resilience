#!/usr/bin/env python3
"""
Stage 5 — Module 3: peer-reviewed journal Publication-Grade Extended Data Figures (ED Figs. 1–6).

Specifications:
  - Double-column width = 183 mm (7.2047 in) for all 6 Extended Data figures.
  - Sans-serif typography (7–8 pt axis labels, 9 pt bold lowercase panel tags outside axes).
  - Low-saturation Morandi colorblind-safe palette; zero rainbow colormaps; zero embedded formulas.
  - Exports vector PDF (TrueType embedded) + 300 DPI PNG to outputs/figures/extended/.
  - Runs strict PyMuPDF bounding-box audit on every figure and saves exact panel Source Data tables.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, LogNorm
import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(".")
sys.path.insert(0, str(ROOT))

from src.stage5_style import (
    CONTINENT_COLORS,
    DOUBLE_COL_IN,
    KOPPEN_COLORS,
    PALETTE,
    add_panel_label,
    apply_nature_style,
    audit_pdf_figure,
    fmt_sig_stars,
    save_pub_figure,
    style_cartesian_ax,
)

DATA_PROC = ROOT / "data_proc"
OUTPUTS = ROOT / "outputs"
ED_DIR = OUTPUTS / "figures" / "extended"
ED_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_morandi_div() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "morandi_div_ed",
        ["#8E2E2B", "#C85A53", "#E8B5A8", "#F4F2EE", "#A5D0CB", "#5B9EA0", "#2C5E73"],
        N=256,
    )


def make_morandi_seq(color_hi: str = "#2E4A62") -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "morandi_seq",
        ["#F4F6F8", "#C8D6E0", "#7FA0B8", color_hi],
        N=256,
    )


# =============================================================================
# ED FIG 1: Global Coverage + AquaSat 5-Fold CV + Non-NA GLORIA Validation
# =============================================================================
def build_ed_fig1(
    stats_sum: dict[str, Any],
    source_data: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.75), dpi=300)
    gs = gridspec.GridSpec(
        2, 2, figure=fig, wspace=0.36, hspace=0.40,
        left=0.125, right=0.970, top=0.945, bottom=0.090,
    )

    lakes = pl.read_parquet(DATA_PROC / "stage4_plot_ready_lake_hotspots.parquet").to_pandas()

    # -------------------------------------------------------------------------
    # Panel a: Global 3,559 Lakes by Continent
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    style_cartesian_ax(ax_a, grid_axis="x")
    add_panel_label(ax_a, "a", dx=-0.24, dy=1.03)

    cont_cnt = lakes["Continent"].value_counts().reset_index()
    cont_cnt.columns = ["Continent", "n_lakes"]
    cont_cnt["share_pct"] = 100.0 * cont_cnt["n_lakes"] / len(lakes)
    cont_cnt = cont_cnt.sort_values("n_lakes", ascending=True).reset_index(drop=True)

    y_c = np.arange(len(cont_cnt))
    cols_c = [CONTINENT_COLORS.get(c, PALETTE["isolated"]) for c in cont_cnt["Continent"]]
    ax_a.barh(y_c, cont_cnt["n_lakes"], height=0.62, color=cols_c, alpha=0.88, edgecolor="none", zorder=3)
    for i, r in cont_cnt.iterrows():
        ax_a.text(
            r["n_lakes"] + 16, i, f"{int(r['n_lakes']):,} ({r['share_pct']:.1f}%)",
            va="center", ha="left", fontsize=5.9, color=PALETTE["slate_dark"],
        )
    ax_a.set_yticks(y_c)
    ax_a.set_yticklabels(cont_cnt["Continent"], fontsize=6.4)
    ax_a.set_xlim(0, 1240)
    ax_a.set_xlabel("Number of valid lakes (total n = 3,559)")
    ax_a.set_title("Global lake distribution by continent", fontsize=7.4)

    source_data["ED_Fig1a"] = cont_cnt.iloc[::-1].copy()

    # -------------------------------------------------------------------------
    # Panel b: Global 3,559 Lakes by Koppen-Geiger Climate Zone
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    style_cartesian_ax(ax_b, grid_axis="x")
    add_panel_label(ax_b, "b", dx=-0.24, dy=1.03)

    kop_map = {
        "A_Tropical": "Tropical (A)",
        "B_Arid": "Arid (B)",
        "C_Temperate": "Temperate (C)",
        "D_Continental": "Continental (D)",
        "E_Polar_Alpine": "Polar / Alpine (E)",
    }
    kop_cnt = lakes["koppen_major"].value_counts().reset_index()
    kop_cnt.columns = ["koppen_major", "n_lakes"]
    kop_cnt["label"] = kop_cnt["koppen_major"].map(kop_map)
    kop_cnt["share_pct"] = 100.0 * kop_cnt["n_lakes"] / len(lakes)
    kop_cnt = kop_cnt.sort_values("n_lakes", ascending=True).reset_index(drop=True)

    y_k = np.arange(len(kop_cnt))
    cols_k = [KOPPEN_COLORS.get(k, PALETTE["isolated"]) for k in kop_cnt["koppen_major"]]
    ax_b.barh(y_k, kop_cnt["n_lakes"], height=0.58, color=cols_k, alpha=0.88, edgecolor="none", zorder=3)
    for i, r in kop_cnt.iterrows():
        ax_b.text(
            r["n_lakes"] + 22, i, f"{int(r['n_lakes']):,} ({r['share_pct']:.1f}%)",
            va="center", ha="left", fontsize=5.9, color=PALETTE["slate_dark"],
        )
    ax_b.set_yticks(y_k)
    ax_b.set_yticklabels(kop_cnt["label"], fontsize=6.4)
    ax_b.set_xlim(0, 1850)
    ax_b.set_xlabel("Number of valid lakes (total n = 3,559)")
    ax_b.set_title("Global lake distribution by climate zone", fontsize=7.4)

    source_data["ED_Fig1b"] = kop_cnt[["koppen_major", "label", "n_lakes", "share_pct"]].iloc[::-1].copy()

    # -------------------------------------------------------------------------
    # Panel c: AquaSat 5-Fold Lake-Grouped CV Density Scatter (n = 26,498)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    style_cartesian_ax(ax_c, grid_axis="both")
    add_panel_label(ax_c, "c", dx=-0.18, dy=1.03)

    aq = pl.read_parquet(DATA_PROC / "stage5_aquasat_oof_vis.parquet").to_pandas()
    x_aq = np.log10(np.clip(aq["secchi_m"].to_numpy(), 0.05, 35.0))
    y_aq = np.log10(np.clip(aq["zsd_vis_m"].to_numpy(), 0.05, 35.0))

    hb = ax_c.hexbin(
        x_aq, y_aq, gridsize=36, cmap=make_morandi_seq(PALETTE["navy"]),
        mincnt=1, norm=LogNorm(vmin=1, vmax=500), linewidths=0.05, zorder=2,
    )
    ax_c.plot([-1.0, 1.3], [-1.0, 1.3], color=PALETTE["compound"], lw=1.0, ls="--", zorder=4, label="1:1 line")

    cv_m = stats_sum["stage3b_formal_modeling"]["module1_visible_calibration"]["primary_visible_model"]["aquasat_5fold_lake_grouped_cv_pm2d"]
    ax_c.text(
        0.04, 0.95,
        f"n = {cv_m['n_pairs']:,} pairs ({cv_m['n_lakes']} lakes)\n"
        f"R² (log) = {cv_m['r2_log_zsd']:.3f}; ρ = {cv_m['spearman_rho']:.3f}\n"
        f"Within-lake ρ = {cv_m['within_lake_anom_spearman_rho']:.3f}",
        transform=ax_c.transAxes, fontsize=5.8, color=PALETTE["slate_dark"],
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )

    ticks_m = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
    ticks_log = [np.log10(v) for v in ticks_m]
    ax_c.set_xticks(ticks_log)
    ax_c.set_xticklabels([str(v) for v in ticks_m])
    ax_c.set_yticks(ticks_log)
    ax_c.set_yticklabels([str(v) for v in ticks_m])
    ax_c.set_xlim(np.log10(0.15), np.log10(18.0))
    ax_c.set_ylim(np.log10(0.15), np.log10(18.0))
    ax_c.set_xlabel("In-situ Secchi depth (m)")
    ax_c.set_ylabel("MODIS visible Secchi depth (m)")
    ax_c.set_title("AquaSat 5-fold lake-grouped CV", fontsize=7.4)

    # Compact colorbar inside bottom-right of Panel c
    cax_c = ax_c.inset_axes([0.62, 0.11, 0.33, 0.055])
    cb_c = fig.colorbar(hb, cax=cax_c, orientation="horizontal")
    cb_c.set_ticks([1, 10, 100])
    cb_c.ax.tick_params(labelsize=5.2, length=1.8, pad=1.2)
    cb_c.outline.set_linewidth(0.45)
    cb_c.set_label("Count", fontsize=5.4, labelpad=1.0)

    # Downsample summary or full matchup export (26k rows is fine in Excel, or hexbin + stats; Excel handles 26k rows easily,
    # let's export binned summary + metadata or full 500-bin quantile sample? No, export exact binned hex counts or exact 2,000-row stratified/full summary? Wait: openpyxl handles 26,498 rows slowly (~5s) — let's check; 3,559 rows is instant, 26k rows is ~3s, totally fine! Even cleaner: store exact 156 lake-level means + overall CV stats OR full matchups! Let's store exact lake-level validation summary for AquaSat (156 lakes) + full 338 GLORIA matchups so Excel opens instantaneously!)
    aq_lk = aq.groupby("Hylak_id", as_index=False).agg(
        n_pairs=("secchi_m", "count"),
        mean_insitu_secchi_m=("secchi_m", "mean"),
        mean_modis_vis_m=("zsd_vis_m", "mean"),
        mean_modis_sat_m=("zsd_sat_m", "mean"),
    )
    source_data["ED_Fig1c"] = aq_lk

    # -------------------------------------------------------------------------
    # Panel d: Non-North-American GLORIA Independent Validation (n = 338, 87 lakes)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    style_cartesian_ax(ax_d, grid_axis="both")
    add_panel_label(ax_d, "d", dx=-0.18, dy=1.03)

    cal_all = pl.read_parquet(DATA_PROC / "stage1_calibration_matchups.parquet").filter(
        pl.col("dataset") == "GLORIA_non_NA"
    ).to_pandas()

    non_na_conts = ["Europe", "Oceania", "Asia", "Africa", "South America"]
    for cont in non_na_conts:
        sub = cal_all[cal_all["hl_continent"] == cont]
        if len(sub) == 0:
            continue
        ax_d.scatter(
            np.log10(np.clip(sub["secchi_m"], 0.05, 35.0)),
            np.log10(np.clip(sub["zsd_sat_m"], 0.05, 35.0)),
            c=CONTINENT_COLORS[cont], s=14, alpha=0.80, edgecolors="white", linewidths=0.3,
            zorder=3, label=f"{cont} ({len(sub)})",
        )
    ax_d.plot([-1.0, 1.3], [-1.0, 1.3], color=PALETTE["compound"], lw=1.0, ls="--", zorder=4)

    gl_m = stats_sum["stage1_global_calibration_and_mechanism"]["calibration"]["gloria_non_north_america_independent_validation_pm4d"]
    ax_d.text(
        0.04, 0.95,
        f"Non-NA GLORIA (n = {gl_m['n_pairs']}, {gl_m['n_lakes']} lakes)\n"
        f"R² (log) = {gl_m['r2_log_zsd']:.3f}; ρ = {gl_m['spearman_rho']:.3f}",
        transform=ax_d.transAxes, fontsize=5.8, color=PALETTE["slate_dark"],
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )

    ax_d.set_xticks(ticks_log)
    ax_d.set_xticklabels([str(v) for v in ticks_m])
    ax_d.set_yticks(ticks_log)
    ax_d.set_yticklabels([str(v) for v in ticks_m])
    ax_d.set_xlim(np.log10(0.10), np.log10(18.0))
    ax_d.set_ylim(np.log10(0.10), np.log10(18.0))
    ax_d.set_xlabel("In-situ GLORIA Secchi depth (m)")
    ax_d.set_ylabel("MODIS calibrated Secchi depth (m)")
    ax_d.set_title("Independent non-North-America validation", fontsize=7.4)
    ax_d.legend(loc="lower right", fontsize=5.5, borderaxespad=0.25, markerscale=0.9)

    source_data["ED_Fig1d"] = cal_all[["Hylak_id", "hl_continent", "day_diff", "secchi_m", "zsd_sat_m"]].copy()

    pdf_path = ED_DIR / "ED_Fig1_calibration_gloria.pdf"
    png_path = ED_DIR / "ED_Fig1_calibration_gloria.png"
    save_pub_figure(fig, pdf_path, png_path)
    return audit_pdf_figure(pdf_path, png_path)


# =============================================================================
# ED FIG 2: Covariate Balance Love Plot & Clear-Sky Sampling Unbiasedness Audit
# =============================================================================
def build_ed_fig2(
    stats_sum: dict[str, Any],
    source_data: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.40), dpi=300)
    gs = gridspec.GridSpec(
        2, 2, figure=fig, width_ratios=[1.12, 1.0], wspace=0.33, hspace=0.40,
        left=0.165, right=0.975, top=0.945, bottom=0.095,
    )

    s2 = stats_sum["stage2_matching_and_sampling_audit"]
    smd_pre = s2["covariate_balance_smd"]["before_matching_panel_a"]
    smd_post = s2["covariate_balance_smd"]["after_1to1_matching_panel_b"]
    smd_str = s2["covariate_balance_smd"]["strict_pre_balanced_subset"]

    # -------------------------------------------------------------------------
    # Panel a (spans left column): Love Plot
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[:, 0])
    style_cartesian_ax(ax_a, grid_axis="x")
    add_panel_label(ax_a, "a", dx=-0.34, dy=1.015)

    cov_specs = [
        ("p3d_mm", "3-day storm rain"),
        ("log_p3d_mm", "Log storm rain"),
        ("doy_ws", "Warm-season DOY"),
        ("sin_doy", "Seasonality sin(DOY)"),
        ("cos_doy", "Seasonality cos(DOY)"),
        ("pre_clarity_anom", "Pre-storm clarity"),
        ("pre_log_clarity_anom", "Pre-storm log clarity"),
    ]
    ys = np.arange(len(cov_specs))[::-1]
    sd_2a = []
    for y_i, (ck, clbl) in zip(ys, cov_specs):
        v_pre = abs(float(smd_pre[ck]["smd"]))
        v_post = abs(float(smd_post[ck]["smd"]))
        v_str = abs(float(smd_str[ck]["smd"])) if ck in smd_str else np.nan
        ax_a.plot([v_post, v_pre], [y_i, y_i], color=PALETTE["slate_light"], lw=0.85, zorder=2)
        sd_2a.append({
            "covariate": clbl,
            "unmatched_abs_smd": v_pre,
            "matched_1to1_abs_smd": v_post,
            "strict_prebal_abs_smd": v_str,
        })

    df_2a = pd.DataFrame(sd_2a)
    ax_a.scatter(df_2a["unmatched_abs_smd"], ys, s=34, facecolors="white", edgecolors=PALETTE["isolated"], linewidths=1.15, zorder=4, label="Unmatched (Panel A)")
    ax_a.scatter(df_2a["matched_1to1_abs_smd"], ys, s=34, color=PALETTE["compound"], edgecolors="white", linewidths=0.45, zorder=5, label="1:1 Matched (18,258 pairs)")
    ax_a.scatter(df_2a["strict_prebal_abs_smd"], ys, s=26, marker="^", color=PALETTE["natveg"], edgecolors="white", linewidths=0.35, zorder=5, label="Strict pre-bal. (5,560)")

    ax_a.axvline(0.05, color=PALETTE["amber"], lw=0.85, ls="--", zorder=1)
    ax_a.axvline(0.01, color=PALETTE["natveg"], lw=0.85, ls=":", zorder=1)
    ax_a.text(0.052, 0.25, "|SMD| = 0.05\nthreshold", fontsize=5.6, color=PALETTE["amber"], ha="left", va="bottom")
    ax_a.text(0.012, 6.25, "Core |SMD| < 0.01", fontsize=5.6, color=PALETTE["natveg"], ha="left", va="top")

    ax_a.set_yticks(ys)
    ax_a.set_yticklabels([c[1] for c in cov_specs], fontsize=6.4)
    ax_a.set_xlim(-0.005, 0.132)
    ax_a.set_xlabel("Absolute standardized mean difference (|SMD|)")
    ax_a.set_title("Within-lake 1:1 matching covariate balance", fontsize=7.4)
    ax_a.legend(loc="lower right", fontsize=5.7, borderaxespad=0.3)

    source_data["ED_Fig2a"] = df_2a

    # -------------------------------------------------------------------------
    # Panel b (top-right): Clear-Sky Observation Counts (N_obs) Comparison
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    style_cartesian_ax(ax_b, grid_axis="y")
    add_panel_label(ax_b, "b", dx=-0.18, dy=1.03)

    cs_b = s2["clear_sky_sampling_audit"]["panel_b"]
    win_cs = [
        ("n_obs_pre_m16_m1", "Pre\n(−16 to −1 d)"),
        ("n_obs_shock_1_15d", "Shock\n(1–15 d)"),
        ("n_obs_lag_16_45d", "Lag\n(16–45 d)"),
    ]
    xb = np.arange(len(win_cs))
    c_means = [float(cs_b[k]["mean_c"]) for k, _ in win_cs]
    i_means = [float(cs_b[k]["mean_i"]) for k, _ in win_cs]
    smds_cs = [float(cs_b[k]["smd"]) for k, _ in win_cs]

    ax_b.bar(xb - 0.17, i_means, width=0.32, color=PALETTE["isolated"], alpha=0.82, label="Isolated storms", zorder=3)
    ax_b.bar(xb + 0.17, c_means, width=0.32, color=PALETTE["compound"], alpha=0.82, label="Compound storms", zorder=3)
    for idx_w, (cm, im, sm) in enumerate(zip(c_means, i_means, smds_cs)):
        top_v = max(cm, im)
        ax_b.text(idx_w, top_v + 0.10, f"SMD={sm:+.3f}", ha="center", va="bottom", fontsize=5.6, color=PALETTE["slate_mid"])

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([w[1] for w in win_cs], fontsize=6.3)
    ax_b.set_ylim(0, 3.45)
    ax_b.set_ylabel("Mean clear-sky obs / event")
    ax_b.set_title("Clear-sky observation frequency audit", fontsize=7.3)
    ax_b.legend(loc="upper left", fontsize=5.8)

    source_data["ED_Fig2b"] = pd.DataFrame([
        {
            "window": w[1].replace("\n", " "),
            "isolated_mean_nobs": im,
            "compound_mean_nobs": cm,
            "diff_c_minus_i": cm - im,
            "smd": sm,
        }
        for w, cm, im, sm in zip(win_cs, c_means, i_means, smds_cs)
    ])

    # -------------------------------------------------------------------------
    # Panel c (bottom-right): Exact Acquisition Day Distribution (Shock & Lag)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 1])
    style_cartesian_ax(ax_c, grid_axis="y")
    add_panel_label(ax_c, "c", dx=-0.18, dy=1.03)

    pb_t = pl.read_parquet(DATA_PROC / "stage2_matched_pairs.parquet").select([
        "mean_t_shock_c", "mean_t_shock_i", "mean_t_lag_c", "mean_t_lag_i"
    ]).to_pandas()

    bins_t = np.linspace(1, 45, 23)
    t_c_all = np.concatenate([pb_t["mean_t_shock_c"].dropna().to_numpy(), pb_t["mean_t_lag_c"].dropna().to_numpy()])
    t_i_all = np.concatenate([pb_t["mean_t_shock_i"].dropna().to_numpy(), pb_t["mean_t_lag_i"].dropna().to_numpy()])

    hc, edges = np.histogram(t_c_all, bins=bins_t, density=True)
    hi, _ = np.histogram(t_i_all, bins=bins_t, density=True)
    mids = 0.5 * (edges[:-1] + edges[1:])

    ax_c.axvspan(1.0, 15.0, color=PALETTE["shade_shock"], alpha=0.55, zorder=0)
    ax_c.axvspan(16.0, 45.0, color=PALETTE["shade_lag"], alpha=0.45, zorder=0)
    ax_c.step(mids, hi, where="mid", color=PALETTE["isolated"], lw=1.3, label="Isolated storms", zorder=3)
    ax_c.step(mids, hc, where="mid", color=PALETTE["compound"], lw=1.25, ls="--", label="Compound storms", zorder=4)

    dt_shk = float(cs_b["mean_t_shock_1_15d"]["diff"])
    dt_lag = float(cs_b["mean_t_lag_16_45d"]["diff"])
    ax_c.text(
        0.50, 0.94,
        f"Shock Δt̄ = {dt_shk:+.3f} d | Lag Δt̄ = {dt_lag:+.3f} d",
        transform=ax_c.transAxes, ha="center", va="top", fontsize=5.8, color=PALETTE["slate_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )

    ax_c.set_xlim(1, 45)
    ax_c.set_ylim(0, max(hc.max(), hi.max()) * 1.28)
    ax_c.set_xlabel("Mean post-storm MODIS acquisition day")
    ax_c.set_ylabel("Probability density")
    ax_c.set_title("Exact acquisition-timing unbiasedness", fontsize=7.3)
    ax_c.legend(loc="lower right", fontsize=5.8)

    source_data["ED_Fig2c"] = pd.DataFrame({
        "bin_start_day": edges[:-1],
        "bin_end_day": edges[1:],
        "bin_mid_day": mids,
        "isolated_density": hi,
        "compound_density": hc,
    })

    pdf_path = ED_DIR / "ED_Fig2_covariate_sampling_audit.pdf"
    png_path = ED_DIR / "ED_Fig2_covariate_sampling_audit.png"
    save_pub_figure(fig, pdf_path, png_path)
    return audit_pdf_figure(pdf_path, png_path)


# =============================================================================
# ED FIG 3: Visible vs Full-Band Calibration Weights, NIR Pseudo-Hedging & Dual-Index Forest
# =============================================================================
def build_ed_fig3(
    stats_sum: dict[str, Any],
    source_data: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.20), dpi=300)
    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[0.90, 1.25], hspace=0.40,
        left=0.110, right=0.975, top=0.945, bottom=0.080,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], wspace=0.30)

    s3b = stats_sum["stage3b_formal_modeling"]
    ch_names = ["R_red", "red_blue_ratio", "nd_nir_red", "green_peak_height", "green_red_ratio"]
    ch_z_names = ["z_R_red", "z_red_blue_ratio", "z_nd_nir_red", "z_green_peak_height", "z_green_red_ratio"]
    ch_labels = ["Red\nreflect.", "Red / Blue\nratio", "NIR–Red\nindex", "Green\npeak", "Green / Red\nratio"]

    # -------------------------------------------------------------------------
    # Panel a: Physical Optical-Channel Standardized Betas on ln(Z_SD)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0])
    style_cartesian_ax(ax_a, grid_axis="y")
    add_panel_label(ax_a, "a", dx=-0.18, dy=1.03)

    phys = s3b["module1_visible_calibration"]["physical_optical_channel_check"]
    vis_b = [float(phys["zsd_vis_m_log"]["std_betas"][k]) for k in ch_names]
    sat_b = [float(phys["zsd_sat_m_log"]["std_betas"][k]) for k in ch_names]
    xa = np.arange(len(ch_names))

    ax_a.bar(xa - 0.18, vis_b, width=0.34, color=PALETTE["compound"], alpha=0.85, label="Visible (zero NIR)", zorder=3)
    ax_a.bar(xa + 0.18, sat_b, width=0.34, color=PALETTE["plum"], alpha=0.80, label="Full-band (with NIR)", zorder=3)
    ax_a.axhline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)

    # Highlight NIR sign reversal
    ax_a.annotate(
        "Spurious +\nNIR weight", xy=(2.18, sat_b[2]), xytext=(2.55, 0.30),
        ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=PALETTE["plum"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["plum"], lw=0.75),
    )

    ax_a.set_xticks(xa)
    ax_a.set_xticklabels(ch_labels, fontsize=5.8)
    ax_a.set_ylim(-0.62, 0.48)
    ax_a.set_ylabel("Standardized β on ln(Secchi)")
    ax_a.set_title("Optical channel weights in clarity index", fontsize=7.3)
    ax_a.legend(loc="upper left", fontsize=5.5)

    source_data["ED_Fig3a"] = pd.DataFrame({
        "optical_channel": [c.replace("\n", " ") for c in ch_labels],
        "visible_std_beta": vis_b,
        "fullband_std_beta": sat_b,
    })

    # -------------------------------------------------------------------------
    # Panel b: Panel B Lag (16-45 d) Optical Variance Decomposition
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_top[1])
    style_cartesian_ax(ax_b, grid_axis="y")
    add_panel_label(ax_b, "b", dx=-0.18, dy=1.03)

    vdec = s3b["module2_causal_twfe_did"]["panel_b_lag_optical_variance_decomposition"]
    vis_v = [float(vdec["vis"]["std_betas"][k]) for k in ch_z_names]
    sat_v = [float(vdec["sat"]["std_betas"][k]) for k in ch_z_names]

    ax_b.bar(xa - 0.18, vis_v, width=0.34, color=PALETTE["compound"], alpha=0.85, label="Visible ΔZ (R²=0.51)", zorder=3)
    ax_b.bar(xa + 0.18, sat_v, width=0.34, color=PALETTE["plum"], alpha=0.80, label="Full-band ΔZ (R²=0.51)", zorder=3)
    ax_b.axhline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)

    ax_b.annotate(
        "NIR pseudo-hedging\n(+0.269 vs. +0.039)", xy=(2.18, sat_v[2]), xytext=(1.35, 0.45),
        ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=PALETTE["plum"],
        arrowprops=dict(arrowstyle="->", color=PALETTE["plum"], lw=0.75),
    )

    ax_b.set_xticks(xa)
    ax_b.set_xticklabels(ch_labels, fontsize=5.8)
    ax_b.set_ylim(-0.72, 0.65)
    ax_b.set_ylabel("Standardized β on lag clarity")
    ax_b.set_title("Lag (16–45 d) variance decomposition", fontsize=7.3)
    ax_b.legend(loc="lower left", fontsize=5.5)

    source_data["ED_Fig3b"] = pd.DataFrame({
        "optical_channel": [c.replace("\n", " ") for c in ch_labels],
        "visible_lag_std_beta": vis_v,
        "fullband_lag_std_beta": sat_v,
    })

    # -------------------------------------------------------------------------
    # Panel c (full bottom width): Dual-Index TWFE Comparison Across 12 Regimes
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs_outer[1])
    style_cartesian_ax(ax_c, grid_axis="y")
    add_panel_label(ax_c, "c", dx=-0.09, dy=1.03)

    rt = s3b["module2_causal_twfe_did"]["regime_primary_twfe"]
    reg_list = [
        ("Global_All", "Global\nAll"),
        ("Koppen_A_Tropical", "Tropical\n(A)"),
        ("Koppen_C_Temperate", "Temperate\n(C)"),
        ("Koppen_B_Arid", "Arid\n(B)"),
        ("Koppen_D_Continental", "Cont.\n(D)"),
        ("Koppen_E_Polar_Alpine", "Polar/\nAlpine (E)"),
        ("Warm_Temp_ABC", "Warm\n(A–C)"),
        ("Disturbed_natveg_lt70", "Disturbed\n<70%"),
        ("Warm_ABC_Disturbed_lt70", "Warm\nDisturbed"),
        ("Intact_natveg_ge90", "Intact\n≥90%"),
        ("Reservoirs_All", "All\nReservoirs"),
        ("Reservoirs_Warm_ABC", "Warm\nReservoirs"),
    ]
    xc = np.arange(len(reg_list))
    sd_3c = []

    for idx_i, (rk, rlbl) in enumerate(reg_list):
        ev_v = rt[rk]["vis"]["lag_primary_twfe"]["effect"]
        ev_s = rt[rk]["sat"]["lag_primary_twfe"]["effect"]
        vc, vlo, vhi = float(ev_v["coef"]), float(ev_v["ci95"][0]), float(ev_v["ci95"][1])
        sc, slo, shi = float(ev_s["coef"]), float(ev_s["ci95"][0]), float(ev_s["ci95"][1])
        ax_c.errorbar(
            idx_i - 0.15, vc, yerr=[[vc - vlo], [vhi - vc]],
            fmt="o", color=PALETTE["compound"], ecolor=PALETTE["compound"],
            elinewidth=1.0, capsize=2.0, ms=3.8, markeredgecolor="white", markeredgewidth=0.4, zorder=4,
            label="Visible (primary, zero NIR)" if idx_i == 0 else None,
        )
        ax_c.errorbar(
            idx_i + 0.15, sc, yerr=[[sc - slo], [shi - sc]],
            fmt="s", color=PALETTE["plum"], ecolor=PALETTE["plum"],
            elinewidth=1.0, capsize=2.0, ms=3.6, markerfacecolor="white", markeredgewidth=0.85, zorder=4,
            label="Full-band (benchmark)" if idx_i == 0 else None,
        )
        sd_3c.append({
            "regime_key": rk,
            "regime_label": rlbl.replace("\n", " "),
            "n_lakes": int(rt[rk]["n_lakes_total"]),
            "vis_coef": vc, "vis_ci95_lo": vlo, "vis_ci95_hi": vhi, "vis_p": float(ev_v["p"]),
            "sat_coef": sc, "sat_ci95_lo": slo, "sat_ci95_hi": shi, "sat_p": float(ev_s["p"]),
        })

    ax_c.axhline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([r[1] for r in reg_list], fontsize=5.8)
    ax_c.set_xlim(-0.6, len(reg_list) - 0.4)
    ax_c.set_ylim(-0.095, 0.118)
    ax_c.set_ylabel("TWFE lag clarity effect (16–45 d)")
    ax_c.set_title("Dual-index transparency across 12 climate, watershed and reservoir strata", fontsize=7.4)
    ax_c.legend(loc="upper right", ncol=2, fontsize=6.0)

    source_data["ED_Fig3c"] = pd.DataFrame(sd_3c)

    pdf_path = ED_DIR / "ED_Fig3_visible_vs_fullband_ablation.pdf"
    png_path = ED_DIR / "ED_Fig3_visible_vs_fullband_ablation.png"
    save_pub_figure(fig, pdf_path, png_path)
    return audit_pdf_figure(pdf_path, png_path)


# =============================================================================
# ED FIG 4: Pair Year-Gap Distribution, Near-Year Caliper, DID & No-Subseq Robustness
# =============================================================================
def build_ed_fig4(
    stats_sum: dict[str, Any],
    source_data: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.75), dpi=300)
    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[0.95, 1.05], hspace=0.42,
        left=0.095, right=0.975, top=0.945, bottom=0.090,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[0], width_ratios=[1.0, 1.15], wspace=0.52
    )

    m2 = stats_sum["stage3b_formal_modeling"]["module2_causal_twfe_did"]

    # -------------------------------------------------------------------------
    # Panel a: Distribution of Matched Pair Year Gaps (year_c - year_i)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0])
    style_cartesian_ax(ax_a, grid_axis="y")
    add_panel_label(ax_a, "a", dx=-0.18, dy=1.03)

    pb_yr = pl.read_parquet(DATA_PROC / "stage2_matched_pairs.parquet").select(["year_c", "year_i"]).to_pandas()
    ydiff = (pb_yr["year_c"] - pb_yr["year_i"]).to_numpy()
    bins_y = np.arange(-20.5, 21.5, 1.0)
    cnts, edges = np.histogram(ydiff, bins=bins_y)
    mids = 0.5 * (edges[:-1] + edges[1:])

    in_ny = np.abs(mids) <= 3.0
    ax_a.bar(mids[~in_ny], cnts[~in_ny], width=0.88, color=PALETTE["isolated"], alpha=0.55, label="All pairs (mean +2.24 yr)", zorder=3)
    ax_a.bar(mids[in_ny], cnts[in_ny], width=0.88, color=PALETTE["compound"], alpha=0.88, label="Near-year |Δyr| ≤ 3 (4,419)", zorder=4)
    ax_a.axvline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)

    ax_a.text(
        0.04, 0.94,
        "Mean year gap:\nAll pairs: +2.24 yr\nNear-year: +0.11 yr",
        transform=ax_a.transAxes, fontsize=5.8, color=PALETTE["slate_dark"],
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )

    ax_a.set_xlim(-19.5, 19.5)
    ax_a.set_ylim(0, 1080)
    ax_a.set_xlabel("Matched pair year difference (Compound − Isolated, yr)")
    ax_a.set_ylabel("Number of matched pairs")
    ax_a.set_title("Warming-induced pair year gap & caliper", fontsize=7.3)
    ax_a.legend(loc="upper right", fontsize=5.5)

    source_data["ED_Fig4a"] = pd.DataFrame({
        "year_diff_c_minus_i": mids.astype(int),
        "n_pairs": cnts,
        "in_near_year_caliper_3yr": in_ny,
    })

    # -------------------------------------------------------------------------
    # Panel b: Continuous Thermal Moderation Slope (Primary TWFE vs Near-Year <=3 yr)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_top[1])
    style_cartesian_ax(ax_b, grid_axis="x")
    add_panel_label(ax_b, "b", dx=-0.32, dy=1.03)

    ci_m = m2["continuous_interactions_twfe"]
    slope_rows = [
        (r"$T_{\mathrm{warm}}$ (Vis, TWFE)", ci_m["primary_twfe"]["t_warmest_mo_c"]["vis"]["lag_slope"], PALETTE["compound"]),
        (r"$T_{\mathrm{warm}}$ (Vis, ≤3 yr)", ci_m["near_yr3_caliper_m2"]["t_warmest_mo_c"]["vis"]["lag_slope"], PALETTE["amber"]),
        (r"$T_{\mathrm{warm}}$ (Sat, ≤3 yr)", ci_m["near_yr3_caliper_m2"]["t_warmest_mo_c"]["sat"]["lag_slope"], PALETTE["plum"]),
        (r"$T_{\mathrm{ann}}$ (Vis, TWFE)", ci_m["primary_twfe"]["t_annual_mean_c"]["vis"]["lag_slope"], PALETTE["compound"]),
        (r"$T_{\mathrm{ann}}$ (Vis, ≤3 yr)", ci_m["near_yr3_caliper_m2"]["t_annual_mean_c"]["vis"]["lag_slope"], PALETTE["amber"]),
        (r"$T_{\mathrm{ann}}$ (Sat, ≤3 yr)", ci_m["near_yr3_caliper_m2"]["t_annual_mean_c"]["sat"]["lag_slope"], PALETTE["plum"]),
    ]
    yb = np.arange(len(slope_rows))[::-1]
    sd_4b = []
    for y_i, (lbl, d, col) in zip(yb, slope_rows):
        c = float(d["coef"]) * 10.0  # per +10 deg C for crisp readable axis
        lo = float(d["ci95"][0]) * 10.0
        hi = float(d["ci95"][1]) * 10.0
        pv = float(d["p"])
        st = fmt_sig_stars(pv)
        ax_b.errorbar(
            c, y_i, xerr=[[c - lo], [hi - c]],
            fmt="o", color=col, ecolor=col, elinewidth=1.1, capsize=2.2,
            ms=4.1, markeredgecolor="white", markeredgewidth=0.4, zorder=4,
        )
        ax_b.text(0.004, y_i, f"P={pv:.1e}" if pv < 1e-3 else f"P={pv:.3f}{st}", ha="left", va="center", fontsize=5.6, color=PALETTE["slate_mid"])
        sd_4b.append({
            "specification": lbl,
            "slope_per_1C": float(d["coef"]),
            "slope_per_10C": c,
            "ci95_lo_per_10C": lo,
            "ci95_hi_per_10C": hi,
            "p_value": pv,
        })

    ax_b.axvline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    ax_b.set_yticks(yb)
    ax_b.set_yticklabels([r[0] for r in slope_rows], fontsize=5.9)
    ax_b.set_xlim(-0.062, 0.028)
    ax_b.set_xlabel("Thermal interaction slope (per +10 °C)")
    ax_b.set_title("Thermal slope immune to warming trend", fontsize=7.3)

    source_data["ED_Fig4b"] = pd.DataFrame(sd_4b)

    # -------------------------------------------------------------------------
    # Panel c (spans bottom row): Multi-Estimator Robustness Across Regimes
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs_outer[1])
    style_cartesian_ax(ax_c, grid_axis="y")
    add_panel_label(ax_c, "c", dx=-0.09, dy=1.03)

    rt = m2["regime_primary_twfe"]
    rny = m2["regime_near_yr3_caliper_m2_no_yrfe"]
    rns = m2["regime_no_subseq_45d"]

    reg_c = [
        ("Global_All", "Global All"),
        ("Warm_Temp_ABC", "Warm (A–C)"),
        ("Warm_ABC_Disturbed_lt70", "Warm Disturbed"),
        ("Reservoirs_All", "Artificial Reservoirs"),
        ("Koppen_E_Polar_Alpine", "Polar / Alpine (E)"),
    ]
    xc = np.arange(len(reg_c))
    est_defs = [
        ("Primary TWFE", -0.24, PALETTE["compound"], "o"),
        ("Near-Year ≤3 yr", -0.08, PALETTE["amber"], "s"),
        ("DID (Lag − Pre)", +0.08, PALETTE["isolated"], "^"),
        ("No subseq. 45 d storm", +0.24, PALETTE["natveg"], "D"),
    ]
    sd_4c = []
    for idx_r, (rk, rlbl) in enumerate(reg_c):
        e_twfe = rt[rk]["vis"]["lag_primary_twfe"]["effect"]
        e_ny = rny[rk]["vis_lag_m2"]["effect"]
        e_did = rt[rk]["vis"]["lag_did_twfe"]["effect"]
        e_ns = rns[rk]["vis"]["lag_primary_twfe"]["effect"]
        for (elbl, dx_o, col, mkr), ed in zip(est_defs, [e_twfe, e_ny, e_did, e_ns]):
            c = float(ed["coef"])
            lo, hi = float(ed["ci95"][0]), float(ed["ci95"][1])
            pv = float(ed["p"])
            ax_c.errorbar(
                idx_r + dx_o, c, yerr=[[c - lo], [hi - c]],
                fmt=mkr, color=col, ecolor=col, elinewidth=1.0, capsize=2.1,
                ms=4.0, markeredgecolor="white", markeredgewidth=0.4, zorder=4,
                label=elbl if idx_r == 0 else None,
            )
            sd_4c.append({
                "regime": rlbl,
                "estimator": elbl,
                "coef": c, "ci95_lo": lo, "ci95_hi": hi, "p_value": pv,
            })

    ax_c.axhline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([r[1] for r in reg_c], fontsize=6.5)
    ax_c.set_xlim(-0.55, len(reg_c) - 0.45)
    ax_c.set_ylim(-0.145, 0.145)
    ax_c.set_ylabel("Lag visible clarity effect (16–45 d)")
    ax_c.set_title("Multi-estimator endogeneity and storm-interference robustness checks", fontsize=7.4)
    ax_c.legend(loc="upper left", ncol=4, fontsize=5.8, columnspacing=1.0)

    source_data["ED_Fig4c"] = pd.DataFrame(sd_4c)

    pdf_path = ED_DIR / "ED_Fig4_nearyear_did_robustness.pdf"
    png_path = ED_DIR / "ED_Fig4_nearyear_did_robustness.png"
    save_pub_figure(fig, pdf_path, png_path)
    return audit_pdf_figure(pdf_path, png_path)


# =============================================================================
# ED FIG 5: 12-Specification Sensitivity Matrix (3x3 + 7 d Lead Window)
# =============================================================================
def build_ed_fig5(
    stats_sum: dict[str, Any],
    source_data: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.85), dpi=300)
    gs = gridspec.GridSpec(
        2, 2, figure=fig, wspace=0.40, hspace=0.42,
        left=0.115, right=0.925, top=0.940, bottom=0.085,
    )

    sm = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_sensitivity_matrix.parquet").to_pandas()
    row_specs = [
        ("P85", "14d", "P85 (14 d lead)"),
        ("P90", "14d", "P90 (14 d lead)"),
        ("P95", "14d", "P95 (14 d lead)"),
        ("P90", "7d",  "P90 (7 d lead)"),
    ]
    col_specs = ["HW3d", "HW5d", "HW7d"]
    col_labels = ["HW ≥ 3 d", "HW ≥ 5 d", "HW ≥ 7 d"]

    panels = [
        ("a", "therm_slope_vis", "therm_slope_vis_p", "Thermal slope (per +10 °C)", 10.0, -0.028, 0.0, "neg"),
        ("b", "warm_tstar_vis", "warm_tstar_vis_p", r"Warm regime ($T \geq T^*$) clarity loss", 1.0, -0.045, 0.0, "neg"),
        ("c", "z_R_red_lag", "z_R_red_lag_p", "Lag red turbidity (z-score)", 1.0, 0.0, 0.095, "pos"),
        ("d", "z_green_peak_lag", "z_green_peak_lag_p", "Lag green-peak algae (z-score)", 1.0, 0.0, 0.050, "pos"),
    ]

    cmap_neg = LinearSegmentedColormap.from_list("neg_terra", ["#7D2322", "#C85A53", "#E8B5A8", "#F9F3F1"], N=256)
    cmap_pos = LinearSegmentedColormap.from_list("pos_sage", ["#F3F7F2", "#B8D8B2", "#59A14F", "#2B6225"], N=256)
    cmap_red = LinearSegmentedColormap.from_list("pos_red", ["#F9F3F1", "#E8B5A8", "#C85A53", "#7D2322"], N=256)

    for idx_p, (tag, vcol, pcol, title, mult, vmin, vmax, mode) in enumerate(panels):
        ax = fig.add_subplot(gs[idx_p // 2, idx_p % 2])
        add_panel_label(ax, tag, dx=-0.26, dy=1.04)

        mat_v = np.full((4, 3), np.nan)
        mat_p = np.full((4, 3), np.nan)
        for i, (rt_s, ld_s, _) in enumerate(row_specs):
            for j, hw_s in enumerate(col_specs):
                cid = f"{rt_s}_{hw_s}_{ld_s}"
                r = sm[sm["cell_id"] == cid].iloc[0]
                mat_v[i, j] = float(r[vcol]) * mult
                mat_p[i, j] = float(r[pcol])

        cm = cmap_neg if mode == "neg" else (cmap_red if tag == "c" else cmap_pos)
        im = ax.imshow(mat_v, cmap=cm, vmin=vmin, vmax=vmax, aspect="auto")

        for i in range(4):
            for j in range(3):
                val = mat_v[i, j]
                pv = mat_p[i, j]
                st = fmt_sig_stars(pv)
                # Contrast-aware text color
                norm_v = (val - vmin) / max(vmax - vmin, 1e-6)
                is_dark = (norm_v < 0.45) if mode == "neg" else (norm_v > 0.58)
                tcol = "white" if is_dark else PALETTE["slate_dark"]
                ax.text(j, i, f"{val:+.3f}\n{st}" if st else f"{val:+.3f}", ha="center", va="center", fontsize=6.0, fontweight="bold" if st else "regular", color=tcol)
                # Highlight baseline cell P90_HW5d_14d (i=1, j=1)
                if i == 1 and j == 1:
                    rect = mpatches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#111111", lw=1.35, zorder=5)
                    ax.add_patch(rect)

        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(col_labels, fontsize=6.2)
        ax.set_yticks([0, 1, 2, 3])
        if idx_p % 2 == 0:
            ax.set_yticklabels([r[2] for r in row_specs], fontsize=6.1)
        else:
            ax.set_yticklabels([])
        ax.set_title(title, fontsize=7.2, pad=4.0)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.55)
            sp.set_edgecolor(PALETTE["slate_mid"])

        cb = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.035)
        cb.ax.tick_params(labelsize=5.5, length=1.8)
        cb.outline.set_linewidth(0.45)

    source_data["ED_Fig5"] = sm[[
        "cell_id", "rain_thresh", "hw_duration", "lead_window", "n_events", "n_compound", "n_lakes",
        "therm_slope_vis", "therm_slope_vis_p", "warm_tstar_vis", "warm_tstar_vis_p",
        "z_R_red_lag", "z_R_red_lag_p", "z_green_peak_lag", "z_green_peak_lag_p",
    ]].copy()

    pdf_path = ED_DIR / "ED_Fig5_sensitivity_matrix_12specs.pdf"
    png_path = ED_DIR / "ED_Fig5_sensitivity_matrix_12specs.png"
    save_pub_figure(fig, pdf_path, png_path)
    return audit_pdf_figure(pdf_path, png_path)


# =============================================================================
# ED FIG 6: CMIP6 Historical Validation, Parallel T_ann* Hotspots & Inter-GCM Spread
# =============================================================================
def build_ed_fig6(
    stats_sum: dict[str, Any],
    source_data: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.20), dpi=300)
    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[0.95, 1.20], hspace=0.35,
        left=0.085, right=0.975, top=0.945, bottom=0.075,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0], wspace=0.30)
    gs_bot = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[1], width_ratios=[1.35, 1.0], wspace=0.28)

    s4 = stats_sum["stage4_cmip6_projections"]
    hv = s4["historical_validation_vs_era5"]
    ed6 = pl.read_parquet(DATA_PROC / "stage5_cmip6_tann_and_val.parquet").to_pandas()

    # -------------------------------------------------------------------------
    # Panel a: CMIP6 MMM vs ERA5-Land Extreme Storm Frequency (3,559 Lakes)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0])
    style_cartesian_ax(ax_a, grid_axis="both")
    add_panel_label(ax_a, "a", dx=-0.16, dy=1.05)

    hb1 = ax_a.hexbin(
        ed6["era5_f_storm_dec"], ed6["cmip6_mmm_f_storm_dec"],
        gridsize=30, cmap=make_morandi_seq(PALETTE["navy"]), mincnt=1,
        norm=LogNorm(vmin=1, vmax=120), linewidths=0.05, zorder=2,
    )
    ax_a.plot([0, 75], [0, 75], color=PALETTE["compound"], lw=1.0, ls="--", zorder=4)
    ax_a.text(
        0.04, 0.94,
        f"n = 3,559 lakes (10-GCM MMM)\nPearson r = {hv['f_storm_spatial_pearson_r']:.2f}; Spearman ρ = {hv['f_storm_spatial_spearman_rho']:.2f}",
        transform=ax_a.transAxes, fontsize=5.8, color=PALETTE["slate_dark"],
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )
    ax_a.set_xlim(0, 72)
    ax_a.set_ylim(0, 72)
    ax_a.set_xlabel("ERA5-Land storm freq. (events / dec)")
    ax_a.set_ylabel("CMIP6 storm freq. (events / dec)")
    ax_a.set_title("Historical rainstorm spatial validation", fontsize=7.3)

    source_data["ED_Fig6a"] = ed6[["Hylak_id", "era5_f_storm_dec", "cmip6_mmm_f_storm_dec"]].copy()

    # -------------------------------------------------------------------------
    # Panel b: CMIP6 MMM vs ERA5-Land Compound Event Frequency (3,559 Lakes)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_top[1])
    style_cartesian_ax(ax_b, grid_axis="both")
    add_panel_label(ax_b, "b", dx=-0.16, dy=1.05)

    cmap_warm = LinearSegmentedColormap.from_list("warm_seq", ["#FAF4F2", "#EBC8C0", "#D1867A", "#96322F"], N=256)
    hb2 = ax_b.hexbin(
        ed6["era5_f_cmp_dec"], ed6["cmip6_mmm_f_cmp_dec"],
        gridsize=28, cmap=cmap_warm, mincnt=1,
        norm=LogNorm(vmin=1, vmax=120), linewidths=0.05, zorder=2,
    )
    ax_b.plot([0, 9.5], [0, 9.5], color=PALETTE["navy"], lw=1.0, ls="--", zorder=4)
    ax_b.text(
        0.04, 0.94,
        f"n = 3,559 lakes (10-GCM MMM)\nPearson r = {hv['f_cmp_spatial_pearson_r']:.2f}; Spearman ρ = {hv['f_cmp_spatial_spearman_rho']:.2f}",
        transform=ax_b.transAxes, fontsize=5.8, color=PALETTE["slate_dark"],
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )
    ax_b.set_xlim(0, 9.0)
    ax_b.set_ylim(0, 9.0)
    ax_b.set_xlabel("ERA5-Land compound freq. (events / dec)")
    ax_b.set_ylabel("CMIP6 compound freq. (events / dec)")
    ax_b.set_title("Historical compound shock spatial validation", fontsize=7.3)

    source_data["ED_Fig6b"] = ed6[["Hylak_id", "era5_f_cmp_dec", "cmip6_mmm_f_cmp_dec"]].copy()

    # -------------------------------------------------------------------------
    # Panel c: Parallel T_ann* = 10.82 °C Crossing Hotspots Global Map
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs_bot[0], projection=ccrs.EqualEarth())
    ax_c.set_global()
    ax_c.set_facecolor(PALETTE["ocean"])
    ax_c.add_feature(cfeature.LAND, facecolor=PALETTE["land"], edgecolor="none", zorder=1)
    ax_c.add_feature(cfeature.COASTLINE, edgecolor=PALETTE["coast"], linewidth=0.45, zorder=2)
    ax_c.add_feature(cfeature.BORDERS, edgecolor="#C5CBD1", linewidth=0.25, zorder=2)
    for sp in ax_c.spines.values():
        sp.set_edgecolor(PALETTE["slate_light"])
        sp.set_linewidth(0.5)
    add_panel_label(ax_c, "c", dx=-0.04, dy=1.02)

    tann_layers = [
        ("Persistent_Warm", "#D6B5B2", 3.0, 0.55, "none", 0.0, 3, "Persistent warm (n=1,197)"),
        ("Remaining_Cold", PALETTE["cold"], 3.8, 0.78, "none", 0.0, 4, "Remaining cold (n=1,944)"),
        ("Moderate_Flip", "#E5C97B", 5.5, 0.85, "none", 0.0, 5, "Moderate flip 50–74% (n=149)"),
        ("Newly_Flipped_HC", PALETTE["coral_deep"], 10.5, 0.96, "white", 0.28, 6, "High-conf. flipped (n=269)"),
    ]
    handles_c = []
    for cls, col, sz, alp, ec, elw, zo, lbl in tann_layers:
        sub = ed6[ed6["tann_class_ssp585_end"] == cls]
        ax_c.scatter(
            sub["core_lon"].to_numpy(), sub["core_lat"].to_numpy(),
            c=col, s=sz, alpha=alp, edgecolors=ec, linewidths=elw,
            transform=ccrs.PlateCarree(), zorder=zo,
        )
        handles_c.append(
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=col,
                       markeredgecolor=ec if ec != "none" else col, markeredgewidth=0.35,
                       markersize=4.3, label=lbl)
        )
    ax_c.set_title(r"Parallel annual-temp threshold ($T_{\mathrm{ann}}^* = 10.82\ ^\circ$C, SSP5-8.5)", fontsize=6.8, pad=3.0)
    ax_c.legend(
        handles=handles_c, loc="upper center", bbox_to_anchor=(0.50, -0.02),
        ncol=2, fontsize=5.5, columnspacing=0.8, handletextpad=0.3, frameon=False,
    )

    source_data["ED_Fig6c"] = ed6[[
        "Hylak_id", "core_lon", "core_lat", "t_annual_mean_c",
        "tann_flip_prob_ssp245_end", "tann_flip_prob_ssp585_end", "tann_class_ssp585_end",
    ]].copy()

    # -------------------------------------------------------------------------
    # Panel d: Inter-GCM Spread Across 10 Independent CMIP6 Models
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[1])
    style_cartesian_ax(ax_d, grid_axis="x")
    add_panel_label(ax_d, "d", dx=-0.34, dy=1.02)

    pg = s4["per_gcm_summary"]
    gcm_df = pd.DataFrame([
        {
            "gcm": k,
            "institution": v["institution"],
            "n_flipped_245": int(v["n_flipped_ssp245_end"]),
            "n_flipped_585": int(v["n_flipped_ssp585_end"]),
            "mult_245": float(v["f_cmp_mult_ssp245_end"]),
            "mult_585_fix": float(v["f_cmp_mult_ssp585_end"]),
            "mult_585_mov": float(v["f_cmp_mult_ssp585_end_moving"]),
            "dT_warm_585": float(v["dT_warm_ssp585_end_c"]),
        }
        for k, v in pg.items()
    ]).sort_values("n_flipped_585", ascending=True).reset_index(drop=True)

    yd = np.arange(len(gcm_df))
    ax_d.barh(yd + 0.18, gcm_df["n_flipped_585"], height=0.34, color=PALETTE["compound"], alpha=0.86, label="SSP5-8.5", zorder=3)
    ax_d.barh(yd - 0.18, gcm_df["n_flipped_245"], height=0.34, color=PALETTE["isolated"], alpha=0.84, label="SSP2-4.5", zorder=3)
    for idx_g, r in gcm_df.iterrows():
        ax_d.text(
            r["n_flipped_585"] + 24, idx_g,
            f"{r['mult_585_fix']:.1f}× ({r['mult_585_mov']:.2f}×)",
            ha="left", va="center", fontsize=5.3, color=PALETTE["slate_mid"],
        )

    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(gcm_df["gcm"], fontsize=5.8)
    ax_d.set_xlim(0, 1980)
    ax_d.set_xticks([0, 400, 800, 1200])
    ax_d.set_xlabel("Flipped cold lakes (end-century)")
    ax_d.set_title("Inter-GCM spread & surge mult. (fix / mov)", fontsize=6.9, pad=3.0)
    ax_d.legend(loc="lower right", fontsize=5.6)

    source_data["ED_Fig6d"] = gcm_df.iloc[::-1].copy()

    pdf_path = ED_DIR / "ED_Fig6_cmip6_validation_tann_parallel.pdf"
    png_path = ED_DIR / "ED_Fig6_cmip6_validation_tann_parallel.png"
    save_pub_figure(fig, pdf_path, png_path)
    return audit_pdf_figure(pdf_path, png_path)


def main() -> None:
    t0 = time.time()
    print("=== Stage 5 Module 3: Rendering Extended Data Figures 1–6 ===", flush=True)
    stats_sum = load_json(OUTPUTS / "stats_summary.json")

    source_data: dict[str, pd.DataFrame] = {}
    audits: dict[str, dict[str, Any]] = {}

    for name, fn in [
        ("ED_Fig1", lambda: build_ed_fig1(stats_sum, source_data)),
        ("ED_Fig2", lambda: build_ed_fig2(stats_sum, source_data)),
        ("ED_Fig3", lambda: build_ed_fig3(stats_sum, source_data)),
        ("ED_Fig4", lambda: build_ed_fig4(stats_sum, source_data)),
        ("ED_Fig5", lambda: build_ed_fig5(stats_sum, source_data)),
        ("ED_Fig6", lambda: build_ed_fig6(stats_sum, source_data)),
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
            print(f"    WARNING DETAILS for {name}: clipped={aud['clipped_words'][:5]} overlaps={aud['overlapping_text_boxes'][:5]}", flush=True)

    with open(DATA_PROC / "stage5_source_data_ed.pkl", "wb") as f:
        pickle.dump(source_data, f)
    with open(DATA_PROC / "stage5_audit_ed.json", "w", encoding="utf-8") as f:
        json.dump(audits, f, indent=2)

    print(f"=== Extended Data Figures 1–6 completed in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
