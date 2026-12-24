#!/usr/bin/env python3
"""
Stage 5 — Module 2: peer-reviewed journal Publication-Grade Main Figures (Figs. 1–4).

Specifications:
  - Double-column width = 183 mm (7.2047 in) for all 4 main figures.
  - Sans-serif typography (7–8 pt axis labels, 9 pt bold lowercase panel tags outside axes).
  - Low-saturation Morandi colorblind-safe palette; zero rainbow colormaps; zero embedded formulas.
  - Exports vector PDF (TrueType embedded) + 300 DPI PNG to outputs/figures/main/.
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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(".")
sys.path.insert(0, str(ROOT))

from src.stage5_style import (
    DOUBLE_COL_IN,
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
FIG_DIR = OUTPUTS / "figures" / "main"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def make_morandi_diverging_cmap() -> LinearSegmentedColormap:
    """Low-saturation terracotta-to-cream-to-teal diverging colormap (colorblind-safe)."""
    return LinearSegmentedColormap.from_list(
        "morandi_div",
        ["#8E2E2B", "#C85A53", "#E8B5A8", "#F4F2EE", "#A5D0CB", "#5B9EA0", "#2C5E73"],
        N=256,
    )


# =============================================================================
# FIGURE 1: Global Compound Shock Surge, Mechanism & Thermal Regime Shift
# =============================================================================
def build_fig1(
    stats_sum: dict[str, Any],
    source_data: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.25), dpi=300)

    # Top row: a (schematic) & b (2002-2024 time series)
    # Bottom row: c (global Equal-Earth map + colorbar) & d (Koppen & lake type forest)
    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[0.95, 1.28], hspace=0.28,
        left=0.065, right=0.975, top=0.955, bottom=0.075,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[0], width_ratios=[1.25, 1.0], wspace=0.22
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[1], width_ratios=[1.48, 0.92], wspace=0.26
    )

    # -------------------------------------------------------------------------
    # Panel a: Clean flat vector physical mechanism schematic
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0])
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.axis("off")
    add_panel_label(ax_a, "a", dx=-0.04, dy=1.01)

    ax_a.text(
        0.5, 98.5, "Physical mechanisms of post-storm clarity trajectories",
        fontsize=7.6, fontweight="bold", color=PALETTE["slate_dark"], va="top", ha="left",
    )

    pathways = [
        {
            "y": 67.0,
            "color": PALETTE["isolated"],
            "fill": "#EDF2F7",
            "tag": "Isolated\nrainstorm",
            "nodes": [
                "Brief runoff &\nsediment pulse\n(days 1–15)",
                "Rapid particle\nsettling\n(days 16–45)",
                "Baseline clarity\nrestored",
            ],
        },
        {
            "y": 35.0,
            "color": PALETTE["compound"],
            "fill": "#FBF0EE",
            "tag": "Warm &\ndisturbed\ncompound",
            "nodes": [
                "Antecedent heat\n+ stratification\n(−14 to −1 d)",
                "Storm nutrient &\nsediment pulse\n(days 1–15)",
                "Secondary algal\nbloom relay\n(days 16–45 lag)",
            ],
        },
        {
            "y": 3.0,
            "color": PALETTE["cold"],
            "fill": "#ECF5F4",
            "tag": "Cold / alpine\nnatural lake",
            "nodes": [
                "Oligotrophic &\nenergy-limited\nbasin",
                "Warm runoff &\nmeltwater\ndilution",
                "Buffered or\nclearer state",
            ],
        },
    ]

    row_h = 26.5
    box_xs = [25.5, 51.0, 76.5]
    box_w = 22.0

    for pw in pathways:
        y0 = pw["y"]
        yc = y0 + row_h / 2.0
        # Left regime pill
        pill = mpatches.FancyBboxPatch(
            (0.5, y0 + 2.0), 21.5, row_h - 4.0,
            boxstyle="round,pad=0.6,rounding_size=2.2",
            facecolor=pw["color"], edgecolor="none", zorder=2,
        )
        ax_a.add_patch(pill)
        ax_a.text(
            11.25, yc, pw["tag"],
            ha="center", va="center", fontsize=5.2, fontweight="bold",
            color="white", linespacing=1.18, zorder=3,
        )

        # Arrow from pill to first box
        ax_a.annotate(
            "", xy=(box_xs[0] - 0.5, yc), xytext=(22.4, yc),
            arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=pw["color"], lw=0.9),
            zorder=3,
        )

        # Three process boxes
        for idx, (bx, txt) in enumerate(zip(box_xs, pw["nodes"])):
            rect = mpatches.FancyBboxPatch(
                (bx, y0 + 1.5), box_w, row_h - 3.0,
                boxstyle="round,pad=0.4,rounding_size=1.8",
                facecolor=pw["fill"], edgecolor=pw["color"], linewidth=0.75, zorder=2,
            )
            ax_a.add_patch(rect)
            ax_a.text(
                bx + box_w / 2.0, yc, txt,
                ha="center", va="center", fontsize=5.6,
                color=PALETTE["slate_dark"], linespacing=1.15, zorder=3,
            )
            if idx < 2:
                ax_a.annotate(
                    "", xy=(box_xs[idx + 1] - 0.5, yc), xytext=(bx + box_w + 0.5, yc),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.32", color=pw["color"], lw=0.9),
                    zorder=3,
                )

    source_data["Fig1a"] = pd.DataFrame([
        {"pathway": "Isolated rainstorm", "step_1": "Runoff & sediment pulse (1-15 d)", "step_2": "Gravitational settling (16-45 d)", "outcome": "Baseline clarity restored"},
        {"pathway": "Warm/disturbed compound shock", "step_1": "Antecedent heatwave stratification (-14 to -1 d)", "step_2": "Storm nutrient & sediment loading (1-15 d)", "outcome": "Secondary algal bloom relay (16-45 d lag)"},
        {"pathway": "Cold/alpine natural lake", "step_1": "Oligotrophic energy-limited state", "step_2": "Warm runoff dilution", "outcome": "Buffered or clearer post-storm state"},
    ])

    # -------------------------------------------------------------------------
    # Panel b: 2002-2024 Global Compound Rainstorm Share Time Series
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs_top[1])
    style_cartesian_ax(ax_b, grid_axis="y")
    add_panel_label(ax_b, "b", dx=-0.16, dy=1.01)

    ann_df = pl.read_parquet(DATA_PROC / "stage5_annual_compound_share.parquet").to_pandas()
    yrs = ann_df["year"].to_numpy()
    sh = ann_df["compound_share_pct"].to_numpy()

    ax_b.fill_between(
        yrs, ann_df["ols_ci_lo_pct"], ann_df["ols_ci_hi_pct"],
        color=PALETTE["compound"], alpha=0.16, edgecolor="none", zorder=2, label="Linear trend (95% CI)",
    )
    ax_b.plot(yrs, ann_df["ols_fit_pct"], color=PALETTE["compound"], lw=1.15, ls="--", zorder=3)
    ax_b.plot(
        yrs, sh, color=PALETTE["compound"], lw=1.35, marker="o", ms=3.2,
        markerfacecolor="white", markeredgewidth=0.95, zorder=4, label="Global lakes (n = 3,551)",
    )
    ax_b.plot(
        yrs, ann_df["warm_share_pct"], color=PALETTE["amber"], lw=0.9, ls=":", alpha=0.9,
        zorder=3, label="Warm regime (≥14.75 °C)",
    )
    ax_b.plot(
        yrs, ann_df["cold_share_pct"], color=PALETTE["cold"], lw=0.9, ls=":", alpha=0.9,
        zorder=3, label="Cold regime (<14.75 °C)",
    )

    tr_s = stats_sum["annual_compound_share_2002_2024"]
    ax_b.text(
        0.04, 0.94,
        f"Slope: +{tr_s['ols_slope_pct_per_decade']:.2f} pp / decade\n(P = 2.2 × 10⁻⁶; {tr_s['share_2002_pct']:.1f}% → {tr_s['share_2024_pct']:.1f}%)",
        transform=ax_b.transAxes, fontsize=6.1, color=PALETTE["slate_dark"],
        va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )

    ax_b.set_xlim(2001.4, 2024.6)
    ax_b.set_ylim(2.0, 17.5)
    ax_b.set_xticks([2002, 2006, 2010, 2014, 2018, 2022])
    ax_b.set_xlabel("Year")
    ax_b.set_ylabel("Compound rainstorm share (%)")
    ax_b.legend(loc="lower right", ncol=1, fontsize=5.8, handlelength=1.4, borderaxespad=0.25)

    source_data["Fig1b"] = ann_df[[
        "year", "n_storms", "n_compound", "compound_share_pct",
        "warm_share_pct", "cold_share_pct", "ols_fit_pct", "ols_ci_lo_pct", "ols_ci_hi_pct",
    ]].copy()

    # -------------------------------------------------------------------------
    # Panel c: Global Equal-Earth Map of 3,444 Paired Lakes Lag Clarity Response
    # -------------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_bot[0], height_ratios=[1.0, 0.07], hspace=0.06
    )
    ax_c = fig.add_subplot(gs_c[0], projection=ccrs.EqualEarth())
    ax_c.set_global()
    ax_c.set_facecolor(PALETTE["ocean"])
    ax_c.add_feature(cfeature.LAND, facecolor=PALETTE["land"], edgecolor="none", zorder=1)
    ax_c.add_feature(cfeature.COASTLINE, edgecolor=PALETTE["coast"], linewidth=0.45, zorder=2)
    ax_c.add_feature(cfeature.BORDERS, edgecolor="#C5CBD1", linewidth=0.25, zorder=2)
    for sp in ax_c.spines.values():
        sp.set_edgecolor(PALETTE["slate_light"])
        sp.set_linewidth(0.5)

    add_panel_label(ax_c, "c", dx=-0.03, dy=1.01)

    lk_df = pl.read_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet").to_pandas()
    lk_plot = lk_df.dropna(subset=["mean_d_lag_vis_twfe"]).copy()
    lk_plot["abs_val"] = lk_plot["mean_d_lag_vis_twfe"].abs()
    lk_plot = lk_plot.sort_values("abs_val", ascending=True)

    cmap_div = make_morandi_diverging_cmap()
    norm_div = TwoSlopeNorm(vmin=-0.18, vcenter=0.0, vmax=0.18)

    sc = ax_c.scatter(
        lk_plot["core_lon"].to_numpy(),
        lk_plot["core_lat"].to_numpy(),
        c=np.clip(lk_plot["mean_d_lag_vis_twfe"].to_numpy(), -0.18, 0.18),
        cmap=cmap_div,
        norm=norm_div,
        s=5.2,
        alpha=0.86,
        linewidths=0.0,
        transform=ccrs.PlateCarree(),
        zorder=4,
    )
    ax_c.set_title("Global paired lakes (n = 3,444): 16–45 d clarity response", fontsize=7.2, pad=3.5)

    cax = fig.add_subplot(gs_c[1])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-0.18, -0.09, 0.0, 0.09, 0.18])
    cb.set_ticklabels(["−0.18\n(More turbid)", "−0.09", "0", "+0.09", "+0.18\n(Clearer)"])
    cb.ax.tick_params(labelsize=6.0, length=2.2, pad=1.5)
    cb.outline.set_linewidth(0.5)
    cb.set_label("Lag clarity response, 16–45 d (relative anomaly)", fontsize=6.5, labelpad=2.0)

    source_data["Fig1c"] = lk_df[[
        "Hylak_id", "core_lon", "core_lat", "Continent", "koppen_major",
        "lake_type_label", "t_warmest_mo_c", "n_pairs", "mean_d_lag_vis_twfe",
    ]].copy()

    # -------------------------------------------------------------------------
    # Panel d: Koppen Climate Zones & Lake Type TWFE Lag Effect
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[1])
    style_cartesian_ax(ax_d, grid_axis="x")
    add_panel_label(ax_d, "d", dx=-0.34, dy=1.01)

    reg_twfe = stats_sum["stage3b_formal_modeling"]["module2_causal_twfe_did"]["regime_primary_twfe"]
    rows_d = [
        ("Koppen_A_Tropical", "Tropical (A)"),
        ("Koppen_C_Temperate", "Temperate (C)"),
        ("Koppen_B_Arid", "Arid (B)"),
        ("Koppen_D_Continental", "Continental (D)"),
        ("Koppen_E_Polar_Alpine", "Polar / Alpine (E)"),
        (None, None),  # divider
        ("Reservoirs_Warm_ABC", "Warm reservoirs"),
        ("Natural_Lakes_Warm_ABC", "Warm natural lakes"),
        ("Reservoirs_All", "All reservoirs"),
        ("Natural_Lakes_All", "All natural lakes"),
    ]

    y_pos = []
    y_labels = []
    sd_rows_d = []
    curr_y = 0
    divider_y = None

    for key, lbl in reversed(rows_d):
        if key is None:
            divider_y = curr_y - 0.15
            curr_y += 0.7
            continue
        item = reg_twfe[key]
        eff = item["vis"]["lag_primary_twfe"]["effect"]
        coef = float(eff["coef"])
        lo, hi = float(eff["ci95"][0]), float(eff["ci95"][1])
        pval = float(eff["p"])
        nlk = int(item["n_lakes_total"])
        npairs = int(item["n_pairs_total"])

        if coef < 0 and pval < 0.05:
            col = PALETTE["compound"]
        elif coef > 0 and pval < 0.10:
            col = PALETTE["cold"]
        else:
            col = PALETTE["isolated"]

        ax_d.errorbar(
            coef, curr_y, xerr=[[coef - lo], [hi - coef]],
            fmt="o", color=col, ecolor=col, elinewidth=1.05, capsize=2.0,
            markersize=4.0, markeredgecolor="white", markeredgewidth=0.45, zorder=4,
        )
        # Right-side n label neatly outside data area
        stars = fmt_sig_stars(pval)
        ax_d.text(
            0.095, curr_y, f"n={nlk:,}{stars}",
            ha="left", va="center", fontsize=5.8, color=PALETTE["slate_mid"],
        )
        y_pos.append(curr_y)
        y_labels.append(lbl)
        sd_rows_d.append({
            "regime_key": key,
            "regime_label": lbl,
            "n_lakes": nlk,
            "n_pairs": npairs,
            "lag_vis_twfe_coef": coef,
            "ci95_lo": lo,
            "ci95_hi": hi,
            "p_value": pval,
        })
        curr_y += 1.0

    ax_d.axvline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    if divider_y is not None:
        ax_d.axhline(divider_y, color=PALETTE["slate_light"], lw=0.55, ls=":", zorder=2)

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(y_labels, fontsize=6.4)
    ax_d.set_xlim(-0.095, 0.165)
    ax_d.set_xticks([-0.08, -0.04, 0.0, 0.04, 0.08])
    ax_d.set_ylim(-0.65, curr_y - 0.35)
    ax_d.set_xlabel("Lag clarity effect (16–45 d, TWFE)")
    ax_d.set_title("Sub-regime TWFE lag responses", fontsize=7.2, pad=3.5)

    source_data["Fig1d"] = pd.DataFrame(sd_rows_d[::-1])

    pdf_path = FIG_DIR / "Fig1_global_regime_shift.pdf"
    png_path = FIG_DIR / "Fig1_global_regime_shift.png"
    save_pub_figure(fig, pdf_path, png_path)
    return audit_pdf_figure(pdf_path, png_path)


# =============================================================================
# FIGURE 2: In-Situ Secchi Relay, Chl-a vs TSS, Same-Storm Reconciliation & MODIS Dual-Channel
# =============================================================================
def build_fig2(
    s0: dict[str, Any],
    stats_sum: dict[str, Any],
    source_data: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 5.75), dpi=300)
    gs = gridspec.GridSpec(
        2, 2, figure=fig, wspace=0.30, hspace=0.38,
        left=0.095, right=0.975, top=0.945, bottom=0.090,
    )

    # -------------------------------------------------------------------------
    # Panel a: Stage 0 In-Situ Secchi Trajectory (791 Paired Lakes)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    style_cartesian_ax(ax_a, grid_axis="y")
    add_panel_label(ax_a, "a", dx=-0.16, dy=1.03)

    curve = s0["specifications"]["q90_hw5"]["binned_recovery_curve"]
    cdf = pd.DataFrame([
        {
            "bin": r["bin"],
            "mid_day": float(r["mid_day"]),
            "iso_mean": float(r["isolated"]["mean"]),
            "iso_lo": float(r["isolated"]["ci95"][0]),
            "iso_hi": float(r["isolated"]["ci95"][1]),
            "cmp_mean": float(r["compound"]["mean"]),
            "cmp_lo": float(r["compound"]["ci95"][0]),
            "cmp_hi": float(r["compound"]["ci95"][1]),
            "fe_diff": float(r["fe_diff"]["coef"]),
            "fe_p": float(r["fe_diff"]["p"]),
            "n_obs_cmp": int(r["compound"]["n_obs"]),
            "n_obs_iso": int(r["isolated"]["n_obs"]),
        }
        for r in curve
    ])

    ax_a.axvspan(1.0, 15.0, color=PALETTE["shade_shock"], alpha=0.70, zorder=0)
    ax_a.axvspan(16.0, 45.0, color=PALETTE["shade_lag"], alpha=0.65, zorder=0)
    ax_a.axvline(0.0, color=PALETTE["slate_mid"], lw=0.7, ls="--", zorder=1)
    ax_a.axhline(0.0, color=PALETTE["slate_light"], lw=0.65, ls=":", zorder=1)

    ax_a.fill_between(cdf["mid_day"], cdf["iso_lo"], cdf["iso_hi"], color=PALETTE["isolated"], alpha=0.18, zorder=2)
    ax_a.plot(
        cdf["mid_day"], cdf["iso_mean"], color=PALETTE["isolated"], lw=1.3,
        marker="o", ms=3.5, markerfacecolor="white", markeredgewidth=0.95, zorder=3,
        label="Isolated rainstorms",
    )
    ax_a.fill_between(cdf["mid_day"], cdf["cmp_lo"], cdf["cmp_hi"], color=PALETTE["compound"], alpha=0.18, zorder=2)
    ax_a.plot(
        cdf["mid_day"], cdf["cmp_mean"], color=PALETTE["compound"], lw=1.35,
        marker="s", ms=3.5, markerfacecolor=PALETTE["compound"], markeredgecolor="white",
        markeredgewidth=0.45, zorder=4, label="Compound HW–rainstorms",
    )

    ax_a.text(8.0, 0.023, "Shock\n(1–15 d)", ha="center", va="top", fontsize=5.9, color=PALETTE["slate_mid"])
    ax_a.text(30.5, 0.023, "Recovery lag\n(16–45 d)", ha="center", va="top", fontsize=5.9, color=PALETTE["coral_deep"])
    ax_a.text(
        0.04, 0.05,
        "Lag diff = −0.0294 (P = 1.5 × 10⁻⁹)\n791 paired lakes (281,584 obs)",
        transform=ax_a.transAxes, fontsize=5.7, color=PALETTE["slate_dark"],
        va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )

    ax_a.set_xlim(-11.5, 45.5)
    ax_a.set_ylim(-0.072, 0.036)
    ax_a.set_xticks([-7.5, 0, 10, 20, 30, 40])
    ax_a.set_xticklabels(["Pre", "0", "10", "20", "30", "40"])
    ax_a.set_xlabel("Days relative to storm end")
    ax_a.set_ylabel("In-situ Secchi depth anomaly (relative)")
    ax_a.legend(loc="upper center", ncol=2, fontsize=5.7, columnspacing=0.9, borderaxespad=0.22)
    ax_a.set_title("In-situ clarity recovery trajectories", fontsize=7.5)

    source_data["Fig2a"] = cdf.copy()

    # -------------------------------------------------------------------------
    # Panel b: AquaSat In-Situ Mechanistic Relay (TSS vs Chl-a)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    style_cartesian_ax(ax_b, grid_axis="y")
    add_panel_label(ax_b, "b", dx=-0.16, dy=1.03)

    mech_win = stats_sum["stage1_global_calibration_and_mechanism"]["insitu_chl_tss_mechanism"]["windows"]
    win_specs = [
        ("pre_m14_m1", "Pre-storm\n(−14 to −1 d)"),
        ("shock_1_15d", "Shock\n(1–15 d)"),
        ("lag_16_45d", "Recovery lag\n(16–45 d)"),
    ]
    x_idx = np.arange(len(win_specs))
    offset = 0.16

    sd_b = []
    for var_key, var_lbl, col, dx_off, mkr in [
        ("log_tss_anom", "Suspended solids (ln TSS)", PALETTE["ochre"], -offset, "D"),
        ("log_chla_anom", "Chlorophyll-a (ln Chl-a)", PALETTE["natveg"], +offset, "o"),
    ]:
        ys, los, his, ps = [], [], [], []
        for wk, wlbl in win_specs:
            d = mech_win[wk][var_key]
            c = float(d["fe_coef"])
            lo, hi = float(d["ci95"][0]), float(d["ci95"][1])
            p = float(d["p"])
            ys.append(c)
            los.append(c - lo)
            his.append(hi - c)
            ps.append(p)
            sd_b.append({
                "window": wlbl.replace("\n", " "),
                "variable": var_lbl,
                "fe_coef": c,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "p_value": p,
                "n_obs": int(d["n_obs"]),
                "n_paired_lakes": int(d["n_paired_lakes"]),
            })
        ax_b.bar(
            x_idx + dx_off, ys, width=0.28, color=col, alpha=0.28,
            edgecolor=col, linewidth=0.85, zorder=2,
        )
        ax_b.errorbar(
            x_idx + dx_off, ys, yerr=[los, his],
            fmt=mkr, color=col, ecolor=col, elinewidth=1.05, capsize=2.5,
            markersize=4.2, markeredgecolor="white", markeredgewidth=0.45, zorder=4,
            label=var_lbl,
        )
        for xi, yi, hi_e, pv in zip(x_idx + dx_off, ys, his, ps):
            st = fmt_sig_stars(pv)
            if st:
                ax_b.text(xi, yi + hi_e + 0.008, st, ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    ax_b.axhline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    ax_b.text(
        0.04, 0.95,
        "Lag (16–45 d): Chl-a +8.9% (P = 2.3 × 10⁻⁹)\nTSS unchanged (P = 0.24; n = 616 / 152 lakes)",
        transform=ax_b.transAxes, ha="left", va="top", fontsize=5.8, color=PALETTE["slate_dark"],
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels([w[1] for w in win_specs], fontsize=6.5)
    ax_b.set_ylim(-0.115, 0.245)
    ax_b.set_xlabel("Post-storm time window")
    ax_b.set_ylabel("Compound − Isolated log anomaly")
    ax_b.legend(loc="lower left", fontsize=6.0, borderaxespad=0.3)
    ax_b.set_title("In-situ algal bloom relay vs. sediment", fontsize=7.5)

    source_data["Fig2b"] = pd.DataFrame(sd_b)

    # -------------------------------------------------------------------------
    # Panel c: Same-Storm Overlap Reconciliation (147 Lakes, 7,402 Events)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    style_cartesian_ax(ax_c, grid_axis="y")
    add_panel_label(ax_c, "c", dx=-0.16, dy=1.03)

    ov = stats_sum["stage3b_formal_modeling"]["module1_overlap_reconciliation"]["lag_16_45d"]
    mod_specs = [
        ("M0", "Lake FE"),
        ("M2_p14", "+ Antecedent\nrainfall"),
        ("TWFE", "Full TWFE\n(+ Year FE)"),
    ]
    sensors = [
        ("insitu", "In-situ Secchi", PALETTE["slate_dark"], -0.20, "o"),
        ("vis", "MODIS visible", PALETTE["compound"], 0.0, "s"),
        ("sat", "MODIS full-band", PALETTE["plum"], +0.20, "^"),
    ]
    xc = np.arange(len(mod_specs))
    sd_c = []
    for skey, slbl, col, dx_off, mkr in sensors:
        ys, los, his = [], [], []
        for mkey, mlbl in mod_specs:
            p_d = ov[f"{skey}_{mkey}"]["params"]["is_compound_baseline"]
            c = float(p_d["coef"])
            lo, hi = float(p_d["ci95"][0]), float(p_d["ci95"][1])
            pv = float(p_d["p"])
            ys.append(c)
            los.append(c - lo)
            his.append(hi - c)
            sd_c.append({
                "specification": mlbl.replace("\n", " "),
                "sensor": slbl,
                "coef": c,
                "ci95_lo": lo,
                "ci95_hi": hi,
                "p_value": pv,
                "n_events": 7402,
                "n_lakes": 147,
            })
        ax_c.errorbar(
            xc + dx_off, ys, yerr=[los, his],
            fmt=mkr, color=col, ecolor=col, elinewidth=1.1, capsize=2.3,
            markersize=4.5, markeredgecolor="white", markeredgewidth=0.45, zorder=4,
            label=slbl,
        )

    ax_c.axhline(0.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    ax_c.text(
        0.04, 0.06,
        "147 overlap lakes, 7,402 same storms\nAll TWFE P < 0.02 (consistent sign)",
        transform=ax_c.transAxes, fontsize=5.9, color=PALETTE["slate_dark"],
        va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([m[1] for m in mod_specs], fontsize=6.5)
    ax_c.set_xlim(-0.52, 2.52)
    ax_c.set_ylim(-0.086, 0.018)
    ax_c.set_xlabel("Econometric model specification")
    ax_c.set_ylabel("Lag clarity effect (16–45 d)")
    ax_c.legend(loc="upper right", fontsize=5.9, borderaxespad=0.25)
    ax_c.set_title("Cross-sensor same-storm reconciliation", fontsize=7.5)

    source_data["Fig2c"] = pd.DataFrame(sd_c)

    # -------------------------------------------------------------------------
    # Panel d: Global 3,444-Lake MODIS Dual-Channel Optical Trajectories
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    style_cartesian_ax(ax_d, grid_axis="y")
    add_panel_label(ax_d, "d", dx=-0.16, dy=1.03)

    tr_df = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_trajectories.parquet")
    tr_red = tr_df.filter(
        (pl.col("source") == "Satellite_MODIS_PanelB_TWFE")
        & (pl.col("regime") == "Global_All")
        & (pl.col("channel") == "z_R_red")
    ).sort("day_mid").to_pandas()
    tr_grn = tr_df.filter(
        (pl.col("source") == "Satellite_MODIS_PanelB_TWFE")
        & (pl.col("regime") == "Global_All")
        & (pl.col("channel") == "z_green_peak_height")
    ).sort("day_mid").to_pandas()

    ax_d.axvspan(1.0, 15.0, color=PALETTE["shade_shock"], alpha=0.70, zorder=0)
    ax_d.axvspan(16.0, 45.0, color=PALETTE["shade_lag"], alpha=0.65, zorder=0)
    ax_d.axvline(0.0, color=PALETTE["slate_mid"], lw=0.7, ls="--", zorder=1)
    ax_d.axhline(0.0, color=PALETTE["slate_dark"], lw=0.7, ls=":", zorder=1)

    ax_d.fill_between(tr_red["day_mid"], tr_red["ci_lo"], tr_red["ci_hi"], color=PALETTE["compound"], alpha=0.16, zorder=2)
    ax_d.plot(
        tr_red["day_mid"], tr_red["coef"], color=PALETTE["compound"], lw=1.35,
        marker="o", ms=3.5, markerfacecolor=PALETTE["compound"], markeredgecolor="white",
        markeredgewidth=0.4, zorder=4, label="Red turbidity (z-score)",
    )
    ax_d.fill_between(tr_grn["day_mid"], tr_grn["ci_lo"], tr_grn["ci_hi"], color=PALETTE["natveg"], alpha=0.16, zorder=2)
    ax_d.plot(
        tr_grn["day_mid"], tr_grn["coef"], color=PALETTE["natveg"], lw=1.35,
        marker="s", ms=3.5, markerfacecolor="white", markeredgewidth=0.95, zorder=4,
        label="Green-peak algal index (z-score)",
    )

    ax_d.text(8.0, 0.168, "Shock\n(1–15 d)", ha="center", va="top", fontsize=5.8, color=PALETTE["slate_mid"])
    ax_d.text(30.5, 0.168, "Lag relay\n(16–45 d)", ha="center", va="top", fontsize=5.8, color=PALETTE["coral_deep"])
    ax_d.text(
        0.96, 0.05,
        "Lag Red: +0.057 (P = 3.8 × 10⁻⁸)\nLag Green: +0.040 (P = 2.0 × 10⁻⁴)",
        transform=ax_d.transAxes, fontsize=5.7, color=PALETTE["slate_dark"],
        va="bottom", ha="right",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["grid"], lw=0.6),
    )

    ax_d.set_xlim(-11.5, 45.5)
    ax_d.set_ylim(-0.088, 0.210)
    ax_d.set_xticks([-8.5, 0, 10, 20, 30, 40])
    ax_d.set_xticklabels(["Pre", "0", "10", "20", "30", "40"])
    ax_d.set_xlabel("Days relative to storm end")
    ax_d.set_ylabel("Compound optical response (z-score)")
    ax_d.legend(loc="upper center", ncol=2, fontsize=5.6, columnspacing=0.8, borderaxespad=0.22)
    ax_d.set_title("Global satellite dual-channel optical relay", fontsize=7.5)

    source_data["Fig2d"] = pd.concat([
        tr_red[["channel", "bin_label", "day_mid", "coef", "ci_lo", "ci_hi", "p", "n_obs", "n_lakes"]],
        tr_grn[["channel", "bin_label", "day_mid", "coef", "ci_lo", "ci_hi", "p", "n_obs", "n_lakes"]],
    ], ignore_index=True)

    pdf_path = FIG_DIR / "Fig2_insitu_optical_relay.pdf"
    png_path = FIG_DIR / "Fig2_insitu_optical_relay.png"
    save_pub_figure(fig, pdf_path, png_path)
    return audit_pdf_figure(pdf_path, png_path)


# =============================================================================
# FIGURE 3: Thermal Thresholds, Watershed Disturbance, 2D Morphometry & Survival AFT
# =============================================================================
def build_fig3(
    stats_sum: dict[str, Any],
    source_data: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.20), dpi=300)
    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.0, 1.05], hspace=0.38,
        left=0.095, right=0.975, top=0.945, bottom=0.085,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[0], width_ratios=[1.0, 1.08], wspace=0.30
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[1], width_ratios=[0.95, 1.12], wspace=0.46
    )

    m3 = stats_sum["stage3b_formal_modeling"]["module3_thresholds_h2_reservoir"]

    # -------------------------------------------------------------------------
    # Panel a: Warmest-Month Temperature GAM Nonlinear Curve + 1,000-Boot CI
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0])
    style_cartesian_ax(ax_a, grid_axis="y")
    add_panel_label(ax_a, "a", dx=-0.16, dy=1.03)

    tc = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_thermal_curve.parquet").filter(
        (pl.col("moderator") == "t_warmest_mo_c") & (pl.col("clarity_index") == "vis")
    ).sort("x_val").to_pandas()

    tw_info = m3["thermal_regime_thresholds"]["t_warmest_mo_c"]["vis"]
    tw_star = float(tw_info["gam_zero_crossing"])
    tw_lo, tw_hi = float(tw_info["gam_zero_crossing_boot_ci95"][0]), float(tw_info["gam_zero_crossing_boot_ci95"][1])

    xmin_a, xmax_a = float(tc["x_val"].min()), float(tc["x_val"].max())
    ax_a.axvspan(xmin_a, tw_star, color=PALETTE["shade_cold"], alpha=0.65, zorder=0)
    ax_a.axvspan(tw_star, xmax_a, color=PALETTE["shade_warm"], alpha=0.65, zorder=0)
    ax_a.axvspan(tw_lo, tw_hi, color=PALETTE["amber"], alpha=0.16, zorder=1)
    ax_a.axvline(tw_star, color=PALETTE["coral_deep"], lw=1.05, ls="--", zorder=2)
    ax_a.axhline(0.0, color=PALETTE["slate_dark"], lw=0.7, ls=":", zorder=2)

    ax_a.fill_between(tc["x_val"], tc["ci_lo"], tc["ci_hi"], color=PALETTE["compound"], alpha=0.22, zorder=3, label="95% bootstrap CI")
    ax_a.plot(tc["x_val"], tc["effect"], color=PALETTE["coral_deep"], lw=1.6, zorder=4, label="GAM spline (visible)")

    # Lake density rug strip along bottom
    lk_t = pl.read_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet")["t_warmest_mo_c"].drop_nulls().to_numpy()
    bins_t = np.linspace(xmin_a, xmax_a, 28)
    hist_t, edges_t = np.histogram(lk_t, bins=bins_t)
    hist_norm = (hist_t / max(hist_t.max(), 1)) * 0.015
    ax_a.bar(
        edges_t[:-1], hist_norm, width=np.diff(edges_t) * 0.85, bottom=-0.105,
        align="edge", color=PALETTE["slate_light"], alpha=0.55, edgecolor="none", zorder=2,
    )

    ax_a.text(8.3, 0.056, "Cold buffered\nregime", ha="left", va="top", fontsize=6.1, fontweight="bold", color="#3A7773")
    ax_a.text(31.2, 0.056, "Warm turbid\nlag regime", ha="right", va="top", fontsize=6.1, fontweight="bold", color=PALETTE["coral_deep"])
    ax_a.text(
        tw_star + 0.6, -0.078,
        f"Threshold = {tw_star:.2f} °C\n(95% CI: {tw_lo:.2f}–{tw_hi:.2f} °C)",
        ha="left", va="bottom", fontsize=5.9, color=PALETTE["slate_dark"],
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["amber"], lw=0.65),
    )

    ax_a.set_xlim(xmin_a, xmax_a)
    ax_a.set_ylim(-0.105, 0.064)
    ax_a.set_xlabel("Warmest-month mean temperature (°C)")
    ax_a.set_ylabel("Lag clarity response (16–45 d)")
    ax_a.set_title("Thermal regime-reversal threshold", fontsize=7.5)

    source_data["Fig3a"] = tc[["x_val", "effect", "ci_lo", "ci_hi", "se"]].rename(
        columns={"x_val": "t_warmest_mo_c"}
    ).copy()

    # -------------------------------------------------------------------------
    # Panel b: Watershed Human Disturbance Gradient + Warm Reservoir Amplification
    # -------------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_top[1], width_ratios=[1.48, 0.72], wspace=0.14
    )
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharey=ax_b1)
    style_cartesian_ax(ax_b1, grid_axis="y")
    style_cartesian_ax(ax_b2, grid_axis="y")
    add_panel_label(ax_b1, "b", dx=-0.24, dy=1.03)

    bc_nv = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_buffer_curve.parquet").filter(
        (pl.col("spec") == "warm_abc_natveg") & (pl.col("clarity_index") == "vis")
    ).sort("x_val").to_pandas()

    ax_b1.axhline(0.0, color=PALETTE["slate_dark"], lw=0.7, ls=":", zorder=1)
    ax_b1.fill_between(bc_nv["x_val"] * 100.0, bc_nv["ci_lo"], bc_nv["ci_hi"], color=PALETTE["natveg"], alpha=0.18, zorder=2)
    ax_b1.plot(bc_nv["x_val"] * 100.0, bc_nv["effect"], color=PALETTE["natveg"], lw=1.55, zorder=4)
    ax_b1.text(
        4.0, -0.079, "Disturbed\nwatershed",
        ha="left", va="bottom", fontsize=5.7, color=PALETTE["coral_deep"], fontweight="bold",
    )
    ax_b1.text(
        96.0, 0.008, "Intact natural\nbuffer",
        ha="right", va="top", fontsize=5.7, color=PALETTE["natveg"], fontweight="bold",
    )
    ax_b1.set_xlim(0.0, 100.0)
    ax_b1.set_ylim(-0.088, 0.015)
    ax_b1.set_xticks([0, 25, 50, 75, 100])
    ax_b1.set_xlabel("Upstream natural vegetation (%)")
    ax_b1.set_ylabel("Warm-regime lag response")
    ax_b1.set_title("Watershed natural buffer", fontsize=7.2)

    # Right mini-panel: Warm Natural Lakes vs Warm Reservoirs
    ra = m3["reservoir_amplification"]["vis"]
    nat_eff = ra["warm_tstar_natural_lag"]["effect"]
    res_eff = ra["warm_tstar_reservoir_lag"]["effect"]
    ratio_rn = float(ra["warm_tstar_amplification_ratio_res_over_nat"])

    vals_b2 = [float(nat_eff["coef"]), float(res_eff["coef"])]
    err_lo_b2 = [vals_b2[0] - float(nat_eff["ci95"][0]), vals_b2[1] - float(res_eff["ci95"][0])]
    err_hi_b2 = [float(nat_eff["ci95"][1]) - vals_b2[0], float(res_eff["ci95"][1]) - vals_b2[1]]
    cols_b2 = [PALETTE["isolated"], PALETTE["coral_deep"]]

    ax_b2.axhline(0.0, color=PALETTE["slate_dark"], lw=0.7, ls=":", zorder=1)
    ax_b2.bar([0, 1], vals_b2, width=0.56, color=cols_b2, alpha=0.30, edgecolor=cols_b2, lw=0.9, zorder=2)
    for idx_r in range(2):
        ax_b2.errorbar(
            idx_r, vals_b2[idx_r], yerr=[[err_lo_b2[idx_r]], [err_hi_b2[idx_r]]],
            fmt="o", color=cols_b2[idx_r], ecolor=cols_b2[idx_r], elinewidth=1.1, capsize=2.5,
            ms=4.2, markeredgecolor="white", markeredgewidth=0.45, zorder=4,
        )
    ax_b2.text(
        0.5, -0.084, f"{ratio_rn:.2f}× amplified",
        ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=PALETTE["coral_deep"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor=PALETTE["coral_deep"], lw=0.6),
    )
    ax_b2.set_xticks([0, 1])
    ax_b2.set_xticklabels(["Natural\nlakes", "Artificial\nreservoirs"], fontsize=6.1)
    ax_b2.set_xlim(-0.55, 1.55)
    plt.setp(ax_b2.get_yticklabels(), visible=False)
    ax_b2.set_title("Warm basin type", fontsize=7.2)

    sd_b1 = bc_nv[["x_val", "effect", "ci_lo", "ci_hi", "se"]].rename(columns={"x_val": "ws_nat_veg_frac"}).copy()
    sd_b1["panel_part"] = "natural_veg_buffer_curve"
    sd_b2 = pd.DataFrame([
        {"panel_part": "warm_natural_lakes", "ws_nat_veg_frac": np.nan, "effect": vals_b2[0], "ci_lo": float(nat_eff["ci95"][0]), "ci_hi": float(nat_eff["ci95"][1]), "se": float(nat_eff["se"])},
        {"panel_part": "warm_reservoirs", "ws_nat_veg_frac": np.nan, "effect": vals_b2[1], "ci_lo": float(res_eff["ci95"][0]), "ci_hi": float(res_eff["ci95"][1]), "se": float(res_eff["se"])},
    ])
    source_data["Fig3b"] = pd.concat([sd_b1, sd_b2], ignore_index=True)

    # -------------------------------------------------------------------------
    # Panel c: Warm-Regime 2D Phase Space (Mean Depth x Residence Time)
    # -------------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_bot[0], height_ratios=[1.0, 0.085], hspace=0.66
    )
    ax_c = fig.add_subplot(gs_c[0])
    cax_c = fig.add_subplot(gs_c[1])
    add_panel_label(ax_c, "c", dx=-0.22, dy=1.05)

    h2 = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_h2_phasespace.parquet").filter(
        pl.col("scope") == "Warm_TgeTstar"
    ).to_pandas()

    depth_order = ["Shallow (<=3 m)", "Medium (3-10 m)", "Deep (>10 m)"]
    res_order = ["Short (<=30 d)", "Intermediate (30-365 d)", "Long (>365 d)"]

    mat_val = np.full((3, 3), np.nan)
    mat_p = np.full((3, 3), np.nan)
    mat_n = np.zeros((3, 3), dtype=int)
    mat_g = np.full((3, 3), np.nan)

    for _, r in h2.iterrows():
        i = depth_order.index(r["depth_bin"])
        j = res_order.index(r["res_time_bin"])
        mat_val[i, j] = float(r["vis_coef"])
        mat_p[i, j] = float(r["vis_p"])
        mat_n[i, j] = int(r["n_lakes"])
        mat_g[i, j] = float(r["z_green_peak_coef"])

    cmap_h2 = make_morandi_diverging_cmap()
    norm_h2 = TwoSlopeNorm(vmin=-0.075, vcenter=0.0, vmax=0.045)
    im = ax_c.imshow(mat_val, cmap=cmap_h2, norm=norm_h2, aspect="auto", origin="upper")

    for i in range(3):
        for j in range(3):
            v = mat_val[i, j]
            pv = mat_p[i, j]
            nl = mat_n[i, j]
            st = fmt_sig_stars(pv)
            txt_col = "white" if v <= -0.048 else PALETTE["slate_dark"]
            label_str = f"{v:+.3f}{st}\n(n={nl})"
            ax_c.text(j, i, label_str, ha="center", va="center", fontsize=6.1, fontweight="bold" if st else "regular", color=txt_col)
            # Highlight the two bimodal statistically significant vulnerability peaks
            if pv < 0.05:
                rect = mpatches.Rectangle(
                    (j - 0.48, i - 0.48), 0.96, 0.96,
                    fill=False, edgecolor="#1F1F1F", linewidth=1.35, zorder=5,
                )
                ax_c.add_patch(rect)

    ax_c.set_xticks([0, 1, 2])
    ax_c.set_xticklabels(["Short\n(≤30 d)", "Intermediate\n(30–365 d)", "Long\n(>365 d)"], fontsize=6.3)
    ax_c.set_yticks([0, 1, 2])
    ax_c.set_yticklabels(["Shallow\n(≤3 m)", "Medium\n(3–10 m)", "Deep\n(>10 m)"], fontsize=6.3)
    ax_c.set_xlabel("Hydraulic residence time")
    ax_c.set_ylabel("Mean lake depth")
    ax_c.set_title("Warm-regime 2D phase space (bimodal peaks)", fontsize=7.2)
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
        sp.set_edgecolor(PALETTE["slate_mid"])

    cb_c = fig.colorbar(im, cax=cax_c, orientation="horizontal")
    cb_c.set_ticks([-0.06, -0.03, 0.0, 0.03])
    cb_c.ax.tick_params(labelsize=5.8, length=2.0, pad=1.5)
    cb_c.outline.set_linewidth(0.5)
    cb_c.set_label("Lag clarity effect (16–45 d)", fontsize=6.2, labelpad=1.8)

    source_data["Fig3c"] = h2[[
        "depth_bin", "res_time_bin", "n_lakes", "n_pairs",
        "vis_coef", "vis_se", "vis_p", "z_R_red_coef", "z_green_peak_coef",
    ]].copy()

    # -------------------------------------------------------------------------
    # Panel d: Regime-Stratified Interval-Censored Weibull AFT Forest Plot
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[1])
    style_cartesian_ax(ax_d, grid_axis="x")
    add_panel_label(ax_d, "d", dx=-0.38, dy=1.03)

    sf = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_survival_forest.parquet").filter(
        pl.col("model") == "weibull_aft"
    )
    forest_spec = [
        ("InSitu_AquaSat_Stage0", "insitu", "In-situ benchmark", PALETTE["slate_dark"]),
        ("Koppen_A_Tropical", "vis", "Tropical (A)", PALETTE["coral_deep"]),
        ("Warm_TgeTstar", "vis", "Warm (≥14.75 °C)", PALETTE["compound"]),
        ("Disturbed_cropurb_ge10", "vis", "Crop/urban ≥10%", PALETTE["amber"]),
        ("Reservoirs_All", "vis", "Artificial reservoirs", PALETTE["compound"]),
        ("Disturbed_natveg_lt70", "vis", "Disturbed (<70% nat.)", PALETTE["ochre"]),
        ("Global_All", "vis", "Global all lakes", PALETTE["isolated"]),
        ("Cold_TltTstar_Intact_ge85", "vis", "Cold intact (control)", PALETTE["cold"]),
    ]

    ys_d = np.arange(len(forest_spec))[::-1]
    sd_d = []
    for y_i, (rk, cidx, lbl, col) in zip(ys_d, forest_spec):
        row = sf.filter((pl.col("regime_key") == rk) & (pl.col("clarity_index") == cidx)).to_dicts()[0]
        tr = float(row["tr"])
        lo, hi = float(row["tr_lo"]), float(row["tr_hi"])
        dtau = float(row["delta_tau50_days"])
        pv = float(row["p"])
        st = fmt_sig_stars(pv)

        ax_d.errorbar(
            tr, y_i, xerr=[[tr - lo], [hi - tr]],
            fmt="o", color=col, ecolor=col, elinewidth=1.15, capsize=2.2,
            ms=4.3, markeredgecolor="white", markeredgewidth=0.45, zorder=4,
        )
        ax_d.text(
            1.225, y_i, f"+{dtau:.2f} d{st}",
            ha="left", va="center", fontsize=5.9, fontweight="bold" if dtau >= 2.0 else "regular",
            color=col if dtau >= 2.0 else PALETTE["slate_mid"],
        )
        sd_d.append({
            "regime_key": rk,
            "regime_label": lbl,
            "clarity_index": cidx,
            "n_events": int(row["n_events"]),
            "n_lakes": int(row["n_lakes"]),
            "weibull_time_ratio": tr,
            "tr_ci95_lo": lo,
            "tr_ci95_hi": hi,
            "delta_tau50_days": dtau,
            "p_value": pv,
        })

    ax_d.axvline(1.0, color=PALETTE["slate_dark"], lw=0.75, ls="--", zorder=2)
    ax_d.text(1.225, len(forest_spec) - 0.30, "Median delay", ha="left", va="bottom", fontsize=5.8, fontweight="bold", color=PALETTE["slate_dark"])
    ax_d.set_yticks(ys_d)
    ax_d.set_yticklabels([x[2] for x in forest_spec], fontsize=6.3)
    ax_d.set_xlim(0.97, 1.335)
    ax_d.set_xticks([1.00, 1.05, 1.10, 1.15, 1.20])
    ax_d.set_ylim(-0.65, len(forest_spec) + 0.15)
    ax_d.set_xlabel("Weibull AFT recovery time ratio")
    ax_d.set_title("Recovery-time prolongation (AFT)", fontsize=7.5)

    source_data["Fig3d"] = pd.DataFrame(sd_d)

    pdf_path = FIG_DIR / "Fig3_thresholds_morphometry_survival.pdf"
    png_path = FIG_DIR / "Fig3_thresholds_morphometry_survival.png"
    save_pub_figure(fig, pdf_path, png_path)
    return audit_pdf_figure(pdf_path, png_path)


# =============================================================================
# FIGURE 4: CMIP6 Thermal Regime-Crossing Hotspots, Lag Burden & Restoration Synergy
# =============================================================================
def build_fig4(
    stats_sum: dict[str, Any],
    source_data: dict[str, pd.DataFrame],
) -> dict[str, Any]:
    apply_nature_style()
    fig = plt.figure(figsize=(DOUBLE_COL_IN, 6.35), dpi=300)

    gs_outer = gridspec.GridSpec(
        2, 1, figure=fig, height_ratios=[1.18, 1.0], hspace=0.33,
        left=0.075, right=0.975, top=0.955, bottom=0.080,
    )
    gs_top = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[0], width_ratios=[1.52, 0.90], wspace=0.22
    )
    gs_bot = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=gs_outer[1], width_ratios=[1.0, 1.12], wspace=0.28
    )

    # -------------------------------------------------------------------------
    # Panel a: Global Map of SSP5-8.5 & SSP2-4.5 High-Confidence Flipped Hotspots
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs_top[0], projection=ccrs.EqualEarth())
    ax_a.set_global()
    ax_a.set_facecolor(PALETTE["ocean"])
    ax_a.add_feature(cfeature.LAND, facecolor=PALETTE["land"], edgecolor="none", zorder=1)
    ax_a.add_feature(cfeature.COASTLINE, edgecolor=PALETTE["coast"], linewidth=0.45, zorder=2)
    ax_a.add_feature(cfeature.BORDERS, edgecolor="#C5CBD1", linewidth=0.25, zorder=2)
    for sp in ax_a.spines.values():
        sp.set_edgecolor(PALETTE["slate_light"])
        sp.set_linewidth(0.5)
    add_panel_label(ax_a, "a", dx=-0.06, dy=1.01)

    hs = pl.read_parquet(DATA_PROC / "stage4_plot_ready_lake_hotspots.parquet").to_pandas()

    layer_specs = [
        ("Persistent Vulnerable", "#D6B5B2", 3.2, 0.55, "none", 0.0, 3, "Persistent warm (n=2,084)"),
        ("Remaining Cold-Buffered", PALETTE["cold"], 4.8, 0.85, "none", 0.0, 4, "Remaining cold (n=551)"),
        ("Emerging / Moderate-Conf Flip", "#E5C97B", 4.8, 0.75, "none", 0.0, 4, "Moderate flip 50–74% (n=293)"),
        ("Newly Flipped (SSP5-8.5 Only)", PALETTE["amber"], 9.5, 0.95, "#3A2C10", 0.25, 5, "Flipped SSP5-8.5 only (n=325)"),
        ("Newly Flipped (SSP2-4.5 & SSP5-8.5)", PALETTE["coral_deep"], 11.5, 0.98, "white", 0.30, 6, "Flipped both SSPs (n=306)"),
    ]
    handles_a = []
    for cls, col, sz, alp, ec, elw, zo, lbl in layer_specs:
        sub = hs[hs["trajectory_class"] == cls]
        ax_a.scatter(
            sub["core_lon"].to_numpy(), sub["core_lat"].to_numpy(),
            c=col, s=sz, alpha=alp, edgecolors=ec, linewidths=elw,
            transform=ccrs.PlateCarree(), zorder=zo,
        )
        handles_a.append(
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=col,
                       markeredgecolor=ec if ec != "none" else col, markeredgewidth=0.4,
                       markersize=4.5, label=lbl)
        )

    ax_a.set_title("End-century (2081–2100) thermal regime-crossing hotspots (631 high-conf.)", fontsize=6.9, pad=3.5)
    ax_a.legend(
        handles=handles_a, loc="upper center", bbox_to_anchor=(0.50, -0.02),
        ncol=2, fontsize=5.6, columnspacing=0.9, handletextpad=0.35, frameon=False,
    )

    source_data["Fig4a"] = hs[[
        "Hylak_id", "core_lon", "core_lat", "Continent", "Elevation",
        "t_warmest_mo_c", "trajectory_class", "flip_prob_ssp245_end", "flip_prob_ssp585_end",
        "dtwarm_med_ssp245_end", "dtwarm_med_ssp585_end",
    ]].copy()

    # -------------------------------------------------------------------------
    # Panel b: Latitude & Elevation Profiles of Flipped Cold Lakes
    # -------------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(
        2, 1, subplot_spec=gs_top[1], height_ratios=[1.15, 0.95], hspace=0.44
    )
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])
    style_cartesian_ax(ax_b1, grid_axis="y")
    style_cartesian_ax(ax_b2, grid_axis="x")
    add_panel_label(ax_b1, "b", dx=-0.22, dy=1.05)

    le = pl.read_parquet(DATA_PROC / "stage4_plot_ready_lat_elev_migration.parquet").to_pandas()
    lat_df = le[le["axis"] == "latitude_deg"].copy()
    lat_df["n_hist_cold"] = lat_df["n_total"] - lat_df["n_persistent_warm"]
    lat_cold = lat_df[lat_df["n_hist_cold"] >= 5].copy()
    lat_cold["pct_245"] = 100.0 * lat_cold["n_flipped_ssp245_end_hc"] / lat_cold["n_hist_cold"]
    lat_cold["pct_585"] = 100.0 * lat_cold["n_flipped_ssp585_end_hc"] / lat_cold["n_hist_cold"]

    ax_b1.bar(
        lat_cold["bin_mid"] - 1.1, lat_cold["pct_585"], width=2.2,
        color=PALETTE["compound"], alpha=0.85, label="SSP5-8.5", zorder=3,
    )
    ax_b1.bar(
        lat_cold["bin_mid"] + 1.1, lat_cold["pct_245"], width=2.2,
        color=PALETTE["isolated"], alpha=0.85, label="SSP2-4.5", zorder=3,
    )
    ax_b1.set_xlim(-58, 74)
    ax_b1.set_ylim(0, 125)
    ax_b1.set_xticks([-40, -20, 0, 20, 40, 60])
    ax_b1.set_yticks([0, 25, 50, 75, 100])
    ax_b1.set_xlabel("Latitude (°)", labelpad=1.5)
    ax_b1.set_ylabel("Cold lakes flipped (%)", fontsize=6.4)
    ax_b1.set_title("Latitudinal & elevation migration", fontsize=7.0, pad=2.5)
    ax_b1.legend(loc="upper left", fontsize=5.6, ncol=2, columnspacing=0.6)

    # Bottom subpanel: Official 4 elevation bands from Stage 4 stats
    elev_245 = stats_sum["stage4_cmip6_projections"]["regime_crossing"]["by_period"]["ssp245_end"]["by_elevation_hc_flipped"]
    elev_585 = stats_sum["stage4_cmip6_projections"]["regime_crossing"]["by_period"]["ssp585_end"]["by_elevation_hc_flipped"]
    eb_order = ["<500 m", "500-1500 m", "1500-3000 m", ">=3000 m (High-Mountain)"]
    eb_labels = ["<500 m", "0.5–1.5 km", "1.5–3.0 km", "≥3.0 km"]
    p245_e = [float(elev_245[k]["pct_of_cold_flipped"]) for k in eb_order]
    p585_e = [float(elev_585[k]["pct_of_cold_flipped"]) for k in eb_order]
    ye = np.arange(len(eb_order))

    ax_b2.barh(ye + 0.17, p585_e, height=0.32, color=PALETTE["compound"], alpha=0.88, zorder=3)
    ax_b2.barh(ye - 0.17, p245_e, height=0.32, color=PALETTE["isolated"], alpha=0.88, zorder=3)
    for i_e, (v5, v2) in enumerate(zip(p585_e, p245_e)):
        ax_b2.text(v5 + 2.0, i_e + 0.17, f"{v5:.0f}%", va="center", ha="left", fontsize=5.6, fontweight="bold", color=PALETTE["coral_deep"])
    ax_b2.set_yticks(ye)
    ax_b2.set_yticklabels(eb_labels, fontsize=6.0)
    ax_b2.set_xlim(0, 118)
    ax_b2.set_xticks([0, 25, 50, 75, 100])
    ax_b2.set_xlabel("Cold lakes flipped by elevation (%)", labelpad=1.5)

    sd_b_lat = lat_cold[["bin_lo", "bin_hi", "bin_mid", "n_hist_cold", "n_flipped_ssp245_end_hc", "n_flipped_ssp585_end_hc", "pct_245", "pct_585"]].copy()
    sd_b_lat["profile"] = "latitude"
    sd_b_elev = pd.DataFrame([
        {
            "profile": "elevation",
            "bin_lo": eb,
            "bin_hi": eb,
            "bin_mid": np.nan,
            "n_hist_cold": int(elev_585[eb]["n_hist_cold"]),
            "n_flipped_ssp245_end_hc": int(elev_245[eb]["n_hc_flipped"]),
            "n_flipped_ssp585_end_hc": int(elev_585[eb]["n_hc_flipped"]),
            "pct_245": float(elev_245[eb]["pct_of_cold_flipped"]),
            "pct_585": float(elev_585[eb]["pct_of_cold_flipped"]),
        }
        for eb in eb_order
    ])
    source_data["Fig4b"] = pd.concat([sd_b_lat.astype({"bin_lo": str, "bin_hi": str}), sd_b_elev], ignore_index=True)

    # -------------------------------------------------------------------------
    # Panel c: 1995-2100 10-GCM Global Extra Compound Turbidity Lag Fan Chart
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs_bot[0])
    style_cartesian_ax(ax_c, grid_axis="y")
    add_panel_label(ax_c, "c", dx=-0.16, dy=1.03)

    bt = pl.read_parquet(DATA_PROC / "stage4_plot_ready_burden_timeseries.parquet").filter(
        pl.col("group") == "Global_All"
    ).to_pandas()

    def _series(scen: str, met: str) -> pd.DataFrame:
        sub = bt[(bt["metric"] == met) & (bt["scenario"].isin(["historical", scen]))].sort_values("mid_year").copy()
        for col in ["median", "joint_p10", "joint_p90", "gcm_p10", "gcm_p90"]:
            sub[col] = sub[col] / 1000.0  # convert to 10^3 lake-days/decade
        return sub

    s585_fix = _series("ssp585", "extra_lag_lakedays_fix")
    s245_fix = _series("ssp245", "extra_lag_lakedays_fix")
    s585_mov = _series("ssp585", "extra_lag_lakedays_mov")
    s245_mov = _series("ssp245", "extra_lag_lakedays_mov")

    ax_c.fill_between(s585_fix["mid_year"], s585_fix["joint_p10"], s585_fix["joint_p90"], color=PALETTE["compound"], alpha=0.17, zorder=2)
    ax_c.fill_between(s245_fix["mid_year"], s245_fix["joint_p10"], s245_fix["joint_p90"], color=PALETTE["isolated"], alpha=0.17, zorder=2)

    ax_c.plot(
        s585_fix["mid_year"], s585_fix["median"], color=PALETTE["compound"], lw=1.65,
        marker="o", ms=4.0, markeredgecolor="white", markeredgewidth=0.45, zorder=4,
        label="SSP5-8.5 (fixed threshold)",
    )
    ax_c.plot(
        s245_fix["mid_year"], s245_fix["median"], color=PALETTE["isolated"], lw=1.55,
        marker="s", ms=3.8, markeredgecolor="white", markeredgewidth=0.45, zorder=4,
        label="SSP2-4.5 (fixed threshold)",
    )
    ax_c.plot(
        s585_mov["mid_year"], s585_mov["median"], color=PALETTE["compound"], lw=1.05, ls="--",
        zorder=3, label="SSP5-8.5 (moving threshold)",
    )
    ax_c.plot(
        s245_mov["mid_year"], s245_mov["median"], color=PALETTE["isolated"], lw=1.05, ls=":",
        zorder=3, label="SSP2-4.5 (moving threshold)",
    )

    ax_c.text(2092.5, s585_fix["median"].iloc[-1], "13.6×", va="center", ha="left", fontsize=6.2, fontweight="bold", color=PALETTE["coral_deep"])
    ax_c.text(2092.5, s245_fix["median"].iloc[-1], "7.0×", va="center", ha="left", fontsize=6.2, fontweight="bold", color=PALETTE["isolated"])
    ax_c.text(2092.5, s585_mov["median"].iloc[-1] + 5.0, "1.8×\n(mov.)", va="center", ha="left", fontsize=5.6, color=PALETTE["slate_mid"])

    ax_c.set_xlim(1998, 2106)
    ax_c.set_ylim(0, 335)
    ax_c.set_xticks([2004, 2050, 2090])
    ax_c.set_xticklabels(["1995–2014\n(Hist.)", "2041–2060\n(Mid)", "2081–2100\n(End)"], fontsize=6.2)
    ax_c.set_xlabel("CMIP6 ensemble period")
    ax_c.set_ylabel("Extra compound lag (10³ lake-days / dec)")
    ax_c.set_title("Global turbidity lag burden (10 GCMs)", fontsize=7.3)
    ax_c.legend(loc="upper left", fontsize=5.55, borderaxespad=0.25)

    source_data["Fig4c"] = pd.concat([
        s585_fix.assign(curve="SSP5-8.5_fixed"),
        s245_fix.assign(curve="SSP2-4.5_fixed"),
        s585_mov.assign(curve="SSP5-8.5_moving"),
        s245_mov.assign(curve="SSP2-4.5_moving"),
    ], ignore_index=True)[[
        "curve", "period_key", "mid_year", "median", "joint_p10", "joint_p90", "ratio_median",
    ]]

    # -------------------------------------------------------------------------
    # Panel d: Watershed Restoration (R1/R2) vs. Emissions Mitigation Synergy
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(gs_bot[1])
    style_cartesian_ax(ax_d, grid_axis="y")
    add_panel_label(ax_d, "d", dx=-0.15, dy=1.03)

    wro = stats_sum["stage4_cmip6_projections"]["watershed_restoration_offset"]
    sc_w = wro["scenarios"]
    syn = wro["mitigation_vs_restoration_synergy"]

    # Compare 5 action bars side-by-side for All-Storm Budget vs Compound-Only Extra Lag
    # Mid-century (R1, R2 under SSP5-8.5) and End-century (R2, Mitigation, Combined Synergy)
    cat_labels = [
        "R1\n(Mid)",
        "R2\n(Mid)",
        "R2\n(End)",
        "Mitig.\n(End)",
        "Mitig.+R2\n(End)",
    ]
    all_vals, all_lo, all_hi = [], [], []
    cmp_vals, cmp_lo, cmp_hi = [], [], []

    def _extract_gcm_iqr(d: dict[str, Any]) -> tuple[float, float, float]:
        med = float(d["median"])
        p25, p75 = float(d["gcm_iqr"][0]), float(d["gcm_iqr"][1])
        return med, max(0.0, med - p25), max(0.0, p75 - med)

    items_all = [
        sc_w["ssp585_mid"]["R1"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"],
        sc_w["ssp585_mid"]["R2"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"],
        syn["end"]["all_storm_lakedays_fix"]["restoration_r2_alone_under_585_pct"],
        syn["end"]["all_storm_lakedays_fix"]["mitigation_585_to_245_alone_pct"],
        syn["end"]["all_storm_lakedays_fix"]["synergy_245_plus_r2_pct"],
    ]
    items_cmp = [
        sc_w["ssp585_mid"]["R1"]["extra_lag_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"],
        sc_w["ssp585_mid"]["R2"]["extra_lag_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"],
        syn["end"]["extra_lag_lakedays_fix"]["restoration_r2_alone_under_585_pct"],
        syn["end"]["extra_lag_lakedays_fix"]["mitigation_585_to_245_alone_pct"],
        syn["end"]["extra_lag_lakedays_fix"]["synergy_245_plus_r2_pct"],
    ]

    sd_d4 = []
    for cl, ia, ic in zip(cat_labels, items_all, items_cmp):
        ma, la, ha = _extract_gcm_iqr(ia)
        mc, lc, hc = _extract_gcm_iqr(ic)
        all_vals.append(ma); all_lo.append(la); all_hi.append(ha)
        cmp_vals.append(mc); cmp_lo.append(lc); cmp_hi.append(hc)
        sd_d4.append({
            "intervention": cl.replace("\n", " "),
            "all_storm_offset_median_pct": ma,
            "all_storm_gcm_p25_pct": float(ia["gcm_iqr"][0]),
            "all_storm_gcm_p75_pct": float(ia["gcm_iqr"][1]),
            "compound_only_offset_median_pct": mc,
            "compound_only_gcm_p25_pct": float(ic["gcm_iqr"][0]),
            "compound_only_gcm_p75_pct": float(ic["gcm_iqr"][1]),
        })

    xd = np.arange(len(cat_labels))
    w_bar = 0.34
    ax_d.bar(
        xd - w_bar / 2.0, all_vals, width=w_bar, color=PALETTE["natveg"], alpha=0.82,
        edgecolor="#3B6E34", lw=0.6, zorder=3, label="All-storm turbid budget",
    )
    ax_d.errorbar(
        xd - w_bar / 2.0, all_vals, yerr=[all_lo, all_hi],
        fmt="none", ecolor=PALETTE["slate_dark"], elinewidth=0.85, capsize=2.0, zorder=4,
    )
    ax_d.bar(
        xd + w_bar / 2.0, cmp_vals, width=w_bar, color=PALETTE["navy"], alpha=0.85,
        edgecolor="#1C2E3E", lw=0.6, zorder=3, label="Compound-only extra lag",
    )
    ax_d.errorbar(
        xd + w_bar / 2.0, cmp_vals, yerr=[cmp_lo, cmp_hi],
        fmt="none", ecolor=PALETTE["slate_dark"], elinewidth=0.85, capsize=2.0, zorder=4,
    )

    for i_x in range(len(cat_labels)):
        ax_d.text(xd[i_x] - w_bar / 2.0, all_vals[i_x] + all_hi[i_x] + 2.2, f"{all_vals[i_x]:.0f}%", ha="center", va="bottom", fontsize=5.6, color="#3B6E34", fontweight="bold")
        ax_d.text(xd[i_x] + w_bar / 2.0, cmp_vals[i_x] + cmp_hi[i_x] + 2.2, f"{cmp_vals[i_x]:.0f}%", ha="center", va="bottom", fontsize=5.6, color=PALETTE["navy"], fontweight="bold")

    ax_d.axvline(1.5, color=PALETTE["slate_light"], lw=0.65, ls=":", zorder=2)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(cat_labels, fontsize=6.0)
    ax_d.set_ylim(0, 92)
    ax_d.set_xlabel("Target disturbed basins (n = 1,698 lakes)")
    ax_d.set_ylabel("Future lag surge offset (%)")
    ax_d.set_title("Watershed restoration vs. climate mitigation", fontsize=7.3)
    ax_d.legend(loc="upper left", fontsize=5.7, borderaxespad=0.25)

    source_data["Fig4d"] = pd.DataFrame(sd_d4)

    pdf_path = FIG_DIR / "Fig4_cmip6_crossing_mitigation.pdf"
    png_path = FIG_DIR / "Fig4_cmip6_crossing_mitigation.png"
    save_pub_figure(fig, pdf_path, png_path)
    return audit_pdf_figure(pdf_path, png_path)


def main() -> None:
    t0 = time.time()
    print("=== Stage 5 Module 2: Rendering Main Figures 1–4 ===", flush=True)
    stats_sum = load_json(OUTPUTS / "stats_summary.json")
    s0 = load_json(OUTPUTS / "stage0_stats.json")

    source_data: dict[str, pd.DataFrame] = {}
    audits: dict[str, dict[str, Any]] = {}

    for name, fn in [
        ("Fig1", lambda: build_fig1(stats_sum, source_data)),
        ("Fig2", lambda: build_fig2(s0, stats_sum, source_data)),
        ("Fig3", lambda: build_fig3(stats_sum, source_data)),
        ("Fig4", lambda: build_fig4(stats_sum, source_data)),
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

    with open(DATA_PROC / "stage5_source_data_main.pkl", "wb") as f:
        pickle.dump(source_data, f)
    with open(DATA_PROC / "stage5_audit_main.json", "w", encoding="utf-8") as f:
        json.dump(audits, f, indent=2)

    print(f"=== Main Figures 1–4 completed in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
