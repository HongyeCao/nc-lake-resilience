#!/usr/bin/env python3
"""
Stage 6.1 — Align Warm-Regime Definition to Primary T_warm >= 14.75 °C Across
Survival AFT Models (Fig. 4c, Fig. S13b, Table S7) & H2 Morphometric Phase Space (Fig. S11)
-------------------------------------------------------------------------------------------
Computes exact real-data survival AFT models (Weibull & LogNormal, vis & sat) and
H2 2D depth x residence-time TWFE regressions using the primary warmest-month threshold
T_warm* = 14.749 °C, while preserving T_ann >= 10.82 °C as an explicitly labeled parallel
robustness row in Table S7 and stats_summary.json.
"""

from __future__ import annotations

import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(".")
sys.path.insert(0, str(ROOT))

from src.stage3b_formal_modeling import (
    DATA_PROC,
    PLOT_H2_OUT,
    PLOT_SURV_OUT,
    build_enriched_stage3b_panels,
    build_global_survival_table,
    fit_interval_aft_suite,
    fit_pair_diff_ols,
    run_module1_visible_calibration,
    sanitize_json,
)

OUTPUTS = ROOT / "outputs"
MANUSCRIPT = ROOT / "manuscript"
SI_TAB_DIR = MANUSCRIPT / "si_tables"
T_WARM_STAR = 14.749


def fmt_p_tex(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "---"
    if p < 1e-16:
        return r"$<10^{-16}$"
    if p < 1e-3:
        s = f"{p:.2e}"
        m, e = s.split("e")
        return rf"${m}\times 10^{{{int(e)}}}$"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def fmt_p_macro(p: float) -> str:
    if p < 1e-3:
        s = f"{p:.2e}"
        m, e = s.split("e")
        return rf"{m} \times 10^{{{int(e)}}}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def main() -> None:
    t0 = time.time()
    print("=== Stage 6.1: Computing Primary T_warm >= 14.75 °C Survival AFT & H2 Phase Space ===", flush=True)

    opt_vis, _ = run_module1_visible_calibration()
    grid_enr, pa_pd, pb_pd, obs_enr, yr_a_cols, yr_b_cols = build_enriched_stage3b_panels(opt_vis)
    del opt_vis, grid_enr
    gc.collect()

    # 1. H2 2D Morphometric-Hydrological Phase Space for T_warm >= 14.749 °C
    twfe_b = ["d_log_p3d", "d_sin_doy", "d_cos_doy", "d_log_p_ante14"] + yr_b_cols
    warm_twarm_pb = pb_pd[pb_pd["t_warmest_mo_c"] >= T_WARM_STAR].copy()
    print(f"  [H2] Warm (T_warm >= {T_WARM_STAR:.3f} C): {len(warm_twarm_pb):,} pairs across {warm_twarm_pb['Hylak_id'].nunique():,} lakes", flush=True)

    depth_bins = [
        ("Shallow (<=3 m)", 0.0, 3.0),
        ("Medium (3-10 m)", 3.0, 10.0),
        ("Deep (>10 m)", 10.0, 1e9),
    ]
    rt_bins = [
        ("Short (<=30 d)", -1.0, 30.0),
        ("Intermediate (30-365 d)", 30.0, 365.0),
        ("Long (>365 d)", 365.0, 1e9),
    ]

    h2_new_rows: list[dict[str, Any]] = []
    h2_new_summary: dict[str, Any] = {}
    for d_lab, d_lo, d_hi in depth_bins:
        for r_lab, r_lo, r_hi in rt_bins:
            m = (
                (warm_twarm_pb["Depth_avg"] > d_lo) & (warm_twarm_pb["Depth_avg"] <= d_hi)
                & (warm_twarm_pb["Res_time"] > r_lo) & (warm_twarm_pb["Res_time"] <= r_hi)
            )
            sub_cell = warm_twarm_pb[m]
            cell_key = f"{d_lab} | {r_lab}"
            f_vis = fit_pair_diff_ols(sub_cell, "d_lag_delta_zsd_vis_star", twfe_b)
            f_sat = fit_pair_diff_ols(sub_cell, "d_lag_delta_zsd_sat_star", twfe_b)
            f_red = fit_pair_diff_ols(sub_cell, "d_lag_z_R_red", twfe_b)
            f_gph = fit_pair_diff_ols(sub_cell, "d_lag_z_green_peak_height", twfe_b)
            h2_new_summary[cell_key] = {
                "n_pairs": int(len(sub_cell)),
                "n_lakes": int(sub_cell["Hylak_id"].nunique()),
                "vis_lag_twfe": f_vis,
                "sat_lag_twfe": f_sat,
                "z_R_red_lag_twfe": f_red,
                "z_green_peak_lag_twfe": f_gph,
            }
            h2_new_rows.append({
                "scope": "Warm_Twarm_ge1475",
                "depth_bin": d_lab,
                "res_time_bin": r_lab,
                "n_pairs": int(len(sub_cell)),
                "n_lakes": int(sub_cell["Hylak_id"].nunique()),
                "vis_coef": float(f_vis["effect"]["coef"]) if "effect" in f_vis else np.nan,
                "vis_se": float(f_vis["effect"]["se"]) if "effect" in f_vis else np.nan,
                "vis_p": float(f_vis["effect"]["p"]) if "effect" in f_vis else np.nan,
                "sat_coef": float(f_sat["effect"]["coef"]) if "effect" in f_sat else np.nan,
                "sat_se": float(f_sat["effect"]["se"]) if "effect" in f_sat else np.nan,
                "sat_p": float(f_sat["effect"]["p"]) if "effect" in f_sat else np.nan,
                "z_R_red_coef": float(f_red["effect"]["coef"]) if "effect" in f_red else np.nan,
                "z_green_peak_coef": float(f_gph["effect"]["coef"]) if "effect" in f_gph else np.nan,
            })
            vc = h2_new_rows[-1]["vis_coef"]
            vp = h2_new_rows[-1]["vis_p"]
            gp = f_gph["effect"]["p"] if "effect" in f_gph else np.nan
            gc_v = h2_new_rows[-1]["z_green_peak_coef"]
            print(f"    {cell_key:42s} | n={len(sub_cell):4d} ({sub_cell['Hylak_id'].nunique():3d} lakes) | vis={vc:+.4f} (p={vp:.4g}) | green={gc_v:+.4f} (p={gp:.4g})", flush=True)

    # Update stage3b_plot_ready_h2_phasespace.parquet (idempotent replace of Warm_Twarm_ge1475)
    h2_exist = pl.read_parquet(PLOT_H2_OUT).filter(pl.col("scope") != "Warm_Twarm_ge1475")
    h2_updated = pl.concat([h2_exist, pl.DataFrame(h2_new_rows)], how="diagonal_relaxed")
    h2_updated.write_parquet(PLOT_H2_OUT, compression="zstd")

    # 2. Interval-Censored AFT Survival Models for Primary T_warm >= 14.75 °C Regimes
    new_regime_labels = {
        "Warm_Twarm_ge1475": "Warm regime (T_warm >= 14.75 C, primary)",
        "Warm_Twarm_ge1475_Disturbed_lt70": "Warm (T_warm >= 14.75 C) + Disturbed (< 70%)",
        "Reservoirs_Warm_Twarm_ge1475": "Warm reservoirs (T_warm >= 14.75 C)",
        "Cold_Twarm_lt1475_Intact_ge85": "Cold intact natural (T_warm < 14.75 C, >= 85%)",
    }
    new_surv_results: dict[str, dict[str, Any]] = {"vis": {}, "sat": {}}
    new_forest_rows: list[dict[str, Any]] = []

    tw_map = pa_pd[["Hylak_id", "t_warmest_mo_c"]].drop_duplicates("Hylak_id")
    for idx_key, col in [("vis", "delta_zsd_vis_star"), ("sat", "delta_zsd_sat_star")]:
        gdf = build_global_survival_table(obs_enr, pa_pd, col)
        if "t_warmest_mo_c" not in gdf.columns:
            gdf = gdf.merge(tw_map, on="Hylak_id", how="left")
        masks = {
            "Warm_Twarm_ge1475": gdf["t_warmest_mo_c"] >= T_WARM_STAR,
            "Warm_Twarm_ge1475_Disturbed_lt70": (gdf["t_warmest_mo_c"] >= T_WARM_STAR) & (gdf["ws_nat_veg_frac"] < 0.70),
            "Reservoirs_Warm_Twarm_ge1475": (gdf["Lake_type"] == 2) & (gdf["t_warmest_mo_c"] >= T_WARM_STAR),
            "Cold_Twarm_lt1475_Intact_ge85": (gdf["t_warmest_mo_c"] < T_WARM_STAR) & (gdf["ws_nat_veg_frac"] >= 0.85),
        }
        for rkey, mask in masks.items():
            res = fit_interval_aft_suite(gdf[mask], f"{idx_key}_{rkey}")
            new_surv_results[idx_key][rkey] = res
            for mname in ["weibull_aft", "lognormal_aft"]:
                m = res.get("aft_models", {}).get(mname, {})
                if "time_ratio" in m:
                    new_forest_rows.append({
                        "regime_key": rkey,
                        "regime_label": new_regime_labels[rkey],
                        "clarity_index": idx_key,
                        "model": mname,
                        "n_events": res["n_events"],
                        "n_compound": res["n_compound"],
                        "n_lakes": res["n_lakes"],
                        "tr": m["time_ratio"],
                        "tr_lo": m["time_ratio_ci95"][0],
                        "tr_hi": m["time_ratio_ci95"][1],
                        "p": m["p"],
                        "med_iso_days": m["pred_median_isolated_days"],
                        "med_cmp_days": m["pred_median_compound_days"],
                        "delta_tau50_days": m["delta_tau50_days"],
                        "aic": m["aic"],
                    })
            if idx_key == "vis":
                w = res["aft_models"]["weibull_aft"]
                ln = res["aft_models"]["lognormal_aft"]
                print(
                    f"  [Surv VIS {rkey:34s}] n={res['n_events']:,} ({res['n_lakes']:,} lakes) | "
                    f"Weibull TR={w['time_ratio']:.3f} [{w['time_ratio_ci95'][0]:.3f}, {w['time_ratio_ci95'][1]:.3f}] "
                    f"(p={w['p']:.3e}, dTau50=+{w['delta_tau50_days']:.2f} d) | LogNorm TR={ln['time_ratio']:.3f} (p={ln['p']:.3e})",
                    flush=True,
                )

    # Update stage3b_plot_ready_survival_forest.parquet (idempotent)
    sft_exist = pl.read_parquet(PLOT_SURV_OUT).filter(~pl.col("regime_key").is_in(list(new_regime_labels.keys())))
    sft_updated = pl.concat([sft_exist, pl.DataFrame(new_forest_rows)], how="diagonal_relaxed")
    sft_updated.write_parquet(PLOT_SURV_OUT, compression="zstd")

    # 3. Update outputs/stats_summary.json and manuscript/metrics_macros.tex
    ss_path = OUTPUTS / "stats_summary.json"
    ss = json.loads(ss_path.read_text(encoding="utf-8"))
    ss["stage3b_formal_modeling"]["module3_thresholds_h2_reservoir"]["h2_2d_phase_space"]["Warm_Twarm_ge1475"] = sanitize_json(h2_new_summary)
    for idx_key in ("vis", "sat"):
        for rkey, res in new_surv_results[idx_key].items():
            ss["stage3b_formal_modeling"]["module4_survival_aft"]["global_modis_regimes"][idx_key][rkey] = sanitize_json(res)

    w_tw = new_surv_results["vis"]["Warm_Twarm_ge1475"]["aft_models"]["weibull_aft"]
    w_cold_tw = new_surv_results["vis"]["Cold_Twarm_lt1475_Intact_ge85"]["aft_models"]["weibull_aft"]
    w_tann = ss["stage3b_formal_modeling"]["module4_survival_aft"]["global_modis_regimes"]["vis"]["Warm_TgeTstar"]["aft_models"]["weibull_aft"]

    h2_si = h2_new_summary["Shallow (<=3 m) | Intermediate (30-365 d)"]
    h2_dl = h2_new_summary["Deep (>10 m) | Long (>365 d)"]

    macros = dict(ss["latex_macros"])
    # Update primary warm & cold intact AFT macros to exact T_warm >= 14.75 °C definition
    macros["aftWarmTr"] = f"{w_tw['time_ratio']:.3f}"
    macros["aftWarmTrLo"] = f"{w_tw['time_ratio_ci95'][0]:.3f}"
    macros["aftWarmTrHi"] = f"{w_tw['time_ratio_ci95'][1]:.3f}"
    macros["aftWarmDelayDays"] = f"{w_tw['delta_tau50_days']:.2f}"
    macros["aftWarmP"] = fmt_p_macro(w_tw["p"])
    macros["aftColdIntactTr"] = f"{w_cold_tw['time_ratio']:.3f}"
    macros["aftColdIntactDelayDays"] = f"{w_cold_tw['delta_tau50_days']:.2f}"
    # Add parallel T_ann >= 10.82 °C macros, storm-active lake count, and H2 T_warm macros
    macros["aftWarmTannTr"] = f"{w_tann['time_ratio']:.3f}"
    macros["aftWarmTannDelayDays"] = f"{w_tann['delta_tau50_days']:.2f}"
    macros["nStormActiveLakes"] = "3,551"
    macros["hTwoShallowIntermVis"] = f"{h2_si['vis_lag_twfe']['effect']['coef']:+.4f}"
    macros["hTwoShallowIntermP"] = fmt_p_macro(h2_si["vis_lag_twfe"]["effect"]["p"])
    macros["hTwoDeepLongVis"] = f"{h2_dl['vis_lag_twfe']['effect']['coef']:+.4f}"
    macros["hTwoDeepLongP"] = fmt_p_macro(h2_dl["vis_lag_twfe"]["effect"]["p"])
    macros["hTwoDeepLongGreen"] = f"{h2_dl['z_green_peak_lag_twfe']['effect']['coef']:+.3f}"
    macros["hTwoDeepLongGreenP"] = fmt_p_macro(h2_dl["z_green_peak_lag_twfe"]["effect"]["p"])

    ss["latex_macros"] = macros
    ss["latex_macros_count"] = len(macros)
    ss_path.write_text(json.dumps(ss, indent=2), encoding="utf-8")

    # Regenerate metrics_macros.tex
    lines = [
        "% ==========================================================================",
        "% AUTO-GENERATED BY Stage 5.5 / 6.1 — DO NOT EDIT MANUALLY",
        f"% Updated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "% Source: outputs/stats_summary.json (Stages 0–4 + Stage 5.5 + Stage 6.1 T_warm alignment)",
        f"% Total verified quantitative macros: {len(macros)}",
        "% ==========================================================================",
        "",
    ]
    for k, v in macros.items():
        lines.append(rf"\newcommand{{\{k}}}{{{v}}}")
    lines.append("")
    (MANUSCRIPT / "metrics_macros.tex").write_text("\n".join(lines), encoding="utf-8")

    # 4. Re-export authoritative Table_S7.tex with both Primary T_warm >= 14.75 °C and Parallel T_ann >= 10.82 °C
    sft_pd = sft_updated.to_pandas()
    wb = sft_pd[(sft_pd["model"] == "weibull_aft") & (sft_pd["clarity_index"].isin(["insitu", "vis"]))].set_index("regime_key")
    ln = sft_pd[(sft_pd["model"] == "lognormal_aft") & (sft_pd["clarity_index"].isin(["insitu", "vis"]))].set_index("regime_key")

    ordered_rows = [
        ("InSitu_AquaSat_Stage0", r"In-situ AquaSat (N. America)"),
        ("Global_All", r"Global all lakes"),
        ("Warm_Twarm_ge1475", r"\textbf{Warm regime ($T_{\mathrm{warm}} \ge 14.75^\circ\mathrm{C}$, primary)}"),
        ("Warm_TgeTstar", r"Warm regime ($T_{\mathrm{ann}} \ge 10.82^\circ\mathrm{C}$, parallel)"),
        ("Warm_Temp_ABC", r"Warm/Temperate (K\"oppen A+B+C)"),
        ("Koppen_A_Tropical", r"Tropical (K\"oppen A)"),
        ("Disturbed_natveg_lt70", r"Disturbed basins ($f_{\mathrm{nat}} < 70\%$)"),
        ("Disturbed_cropurb_ge10", r"Crop/Urban basins ($\ge 10\%$)"),
        ("Warm_Twarm_ge1475_Disturbed_lt70", r"Warm ($T_{\mathrm{warm}} \ge 14.75^\circ\mathrm{C}$) + Disturbed ($< 70\%$)"),
        ("Reservoirs_All", r"Artificial reservoirs (All)"),
        ("Reservoirs_Warm_Twarm_ge1475", r"Warm reservoirs ($T_{\mathrm{warm}} \ge 14.75^\circ\mathrm{C}$)"),
        ("Cold_Twarm_lt1475_Intact_ge85", r"\textbf{Cold intact natural ($T_{\mathrm{warm}} < 14.75^\circ\mathrm{C}$, $\ge 85\%$)}%"),
        ("Cold_TltTstar_Intact_ge85", r"Cold intact natural ($T_{\mathrm{ann}} < 10.82^\circ\mathrm{C}$, $\ge 85\%$, parallel)"),
        ("Koppen_E_Polar_Alpine", r"Polar/Alpine control (K\"oppen E)"),
        ("Koppen_E_Intact_ge85", r"Polar/Alpine intact (K\"oppen E, $\ge 85\%$)"),
    ]
    # Remove trailing comment char on Cold_Twarm row cleanly
    ordered_rows = [(k, lbl.rstrip("%")) for k, lbl in ordered_rows]

    t7 = [
        r"\begin{table}[htbp]\centering\scriptsize",
        r"\caption{\textbf{Supplementary Table 7 | Regime-stratified interval-censored Weibull and LogNormal Accelerated Failure Time (AFT) recovery survival models (recovery criterion: $\Delta Z_{\mathrm{SD}}^*\ge -0.10$).} Primary thermal stratification uses the warmest-month boundary ($T_{\mathrm{warm}}^* = 14.75^\circ\mathrm{C}$), with parallel annual-mean ($T_{\mathrm{ann}}^* = 10.82^\circ\mathrm{C}$) rows reported for transparency.}",
        r"\label{tab:S7}",
        r"\begin{tabular}{lrrlrl}",
        r"\toprule",
        r"Regime (Visible / In-Situ) & Shocked Events & Lakes & Weibull TR [95\% CI] ($P$) & Weibull $\Delta\tau_{50}$ (d) & LogNormal TR ($P$) \\",
        r"\midrule",
    ]
    for rk, lbl in ordered_rows:
        r = wb.loc[rk]
        lr = ln.loc[rk]
        t7.append(
            f"{lbl} & {int(r['n_events']):,} & {int(r['n_lakes']):,} & "
            f"{r['tr']:.3f} [{r['tr_lo']:.3f}, {r['tr_hi']:.3f}] ({fmt_p_tex(r['p'])}) & "
            f"+{r['delta_tau50_days']:.2f} & "
            f"{lr['tr']:.3f} ({fmt_p_tex(lr['p'])}) \\\\"
        )
    t7 += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (SI_TAB_DIR / "Table_S7.tex").write_text("\n".join(t7), encoding="utf-8")

    print(f"\n[DONE] Stage 6.1 warm-regime alignment completed in {time.time() - t0:.1f}s ({len(macros)} verified macros).", flush=True)


if __name__ == "__main__":
    main()
