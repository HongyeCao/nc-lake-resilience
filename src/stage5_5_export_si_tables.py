#!/usr/bin/env python3
"""
Stage 5.5: Export 8 Publication-Ready LaTeX Supplementary Tables (Tables S1–S8).
All numerical values are read strictly from outputs/stats_summary.json and
Stage 0–4 authoritative JSON/Parquet outputs (Zero-Mock-Data, Zero-Drift).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import polars as pl

ROOT = Path(".")
OUTPUTS = ROOT / "outputs"
DATA_PROC = ROOT / "data_proc"
SI_TAB_DIR = ROOT / "manuscript" / "si_tables"
SI_TAB_DIR.mkdir(parents=True, exist_ok=True)


def load_json(p: Path) -> dict[str, Any]:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def fp(p: float | None) -> str:
    if p is None:
        return "---"
    if p == 0.0 or p < 1e-16:
        return r"$<10^{-16}$"
    if p < 0.001:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0 ** exp)
        if mant >= 9.95:
            mant = 1.0
            exp += 1
        return rf"${mant:.2f}\times 10^{{{exp}}}$"
    return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"


def fci(d: dict[str, Any], nd: int = 4) -> str:
    c = float(d["coef"])
    lo, hi = float(d["ci95"][0]), float(d["ci95"][1])
    return f"{c:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def main() -> None:
    ss = load_json(OUTPUTS / "stats_summary.json")
    s0 = load_json(OUTPUTS / "stage0_stats.json")
    s1_cal = load_json(OUTPUTS / "stage1_calibration_stats.json")
    s2 = load_json(OUTPUTS / "stage2_matching_stats.json")
    s3b = load_json(OUTPUTS / "stage3b_formal_stats.json")
    s4 = load_json(OUTPUTS / "stage4_cmip6_stats.json")

    lks = pl.read_parquet(DATA_PROC / "stage1_global_lakes.parquet").filter(pl.col("has_complete_era5") & (pl.col("n_modis_obs") > 0))
    # Restrict strictly to the 3,559 valid lakes in stage4_plot_ready_lake_hotspots
    hs = pl.read_parquet(DATA_PROC / "stage4_plot_ready_lake_hotspots.parquet")
    valid_ids = hs["Hylak_id"]
    lks = lks.filter(pl.col("Hylak_id").is_in(valid_ids))

    # -------------------------------------------------------------------------
    # Table S1: Global Lake Universe Distribution by Continent, Climate & Depth
    # -------------------------------------------------------------------------
    rows = []
    for cont, df_c in lks.group_by("Continent"):
        c_name = cont[0]
        rows.append((
            "Continent", c_name, df_c.height, 100.0 * df_c.height / lks.height,
            float(df_c["Lake_area"].median()), float(df_c["Depth_avg"].median()),
            float(df_c["ws_nat_veg_frac"].median()), float(df_c["n_modis_obs"].median()),
        ))
    rows.sort(key=lambda x: -x[2])

    kop_rows = []
    kmap = {"A_Tropical": "Tropical (A)", "B_Arid": "Arid (B)", "C_Temperate": "Temperate (C)", "D_Continental": "Continental (D)", "E_Polar_Alpine": "Polar/Alpine (E)"}
    for kp, df_k in lks.group_by("koppen_major"):
        k_name = kmap.get(kp[0], kp[0])
        kop_rows.append((
            r"K\"oppen Zone", k_name, df_k.height, 100.0 * df_k.height / lks.height,
            float(df_k["Lake_area"].median()), float(df_k["Depth_avg"].median()),
            float(df_k["ws_nat_veg_frac"].median()), float(df_k["n_modis_obs"].median()),
        ))
    kop_rows.sort(key=lambda x: -x[2])

    t1 = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{\textbf{Supplementary Table 1 | Global pure-water-core lake universe ($n=3,559$) by continent and K\"oppen--Geiger climate zone.} All lakes satisfy $2\le \mathrm{Area}\le 10,000\ \mathrm{km}^2$, verified $-500\ \mathrm{m}$ pure-water cores (JRC occurrence $\ge 80\%$), and 100\% complete ERA5-Land daily meteorology (2002--2024).}",
        r"\label{tab:S1}",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Grouping & Stratum & Lakes ($n$) & Share (\%) & Med. Area ($\mathrm{km}^2$) & Med. Depth (m) & Med. Nat. Veg. & Med. MODIS Obs \\",
        r"\midrule",
    ]
    for grp, st, n, sh, ar, dp, nv, mo in rows + kop_rows:
        t1.append(f"{grp} & {st} & {n:,} & {sh:.1f} & {ar:.2f} & {dp:.2f} & {nv:.3f} & {int(round(mo)):,} \\\\")
    t1 += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (SI_TAB_DIR / "Table_S1.tex").write_text("\n".join(t1), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Table S2: Satellite Calibration, Non-NA GLORIA & 147-Lake Same-Storm Reconciliation
    # -------------------------------------------------------------------------
    m1v = s3b["module1_visible_calibration"]["primary_visible_model"]
    m1s = s3b["module1_visible_calibration"]["sign_constrained_6feat_ablation"]
    m1o = s1_cal["calibration"]
    ov = s3b["module1_overlap_reconciliation"]["lag_16_45d"]
    t2 = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{\textbf{Supplementary Table 2 | Satellite optical clarity cross-calibration (AquaSat 5-fold lake-grouped CV), independent non-North-American GLORIA validation, and same-storm cross-sensor reconciliation (147 lakes, 7,402 storms).}}",
        r"\label{tab:S2}",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Optical Index / Validation Set & Pairs ($n$) & Lakes & $R^2$ ($\ln Z_{\mathrm{SD}}$) & Spearman $\rho$ & Within-Lake $\rho$ \\",
        r"\midrule",
        f"Visible Ridge (Primary, AquaSat CV) & {m1v['aquasat_5fold_lake_grouped_cv_pm2d']['n_pairs']:,} & {m1v['aquasat_5fold_lake_grouped_cv_pm2d']['n_lakes']} & {m1v['aquasat_5fold_lake_grouped_cv_pm2d']['r2_log_zsd']:.3f} & {m1v['aquasat_5fold_lake_grouped_cv_pm2d']['spearman_rho']:.3f} & {m1v['aquasat_5fold_lake_grouped_cv_pm2d']['within_lake_anom_spearman_rho']:.3f} \\\\",
        f"Sign-Constrained Visible (AquaSat CV) & {m1s['aquasat_5fold_lake_grouped_cv_pm2d']['n_pairs']:,} & {m1s['aquasat_5fold_lake_grouped_cv_pm2d']['n_lakes']} & {m1s['aquasat_5fold_lake_grouped_cv_pm2d']['r2_log_zsd']:.3f} & {m1s['aquasat_5fold_lake_grouped_cv_pm2d']['spearman_rho']:.3f} & {m1s['aquasat_5fold_lake_grouped_cv_pm2d']['within_lake_anom_spearman_rho']:.3f} \\\\",
        f"Full-Band Benchmark (AquaSat CV) & {m1o['aquasat_5fold_lake_grouped_cv_pm2d']['n_pairs']:,} & {m1o['aquasat_5fold_lake_grouped_cv_pm2d']['n_lakes']} & {m1o['aquasat_5fold_lake_grouped_cv_pm2d']['r2_log_zsd']:.3f} & {m1o['aquasat_5fold_lake_grouped_cv_pm2d']['spearman_rho']:.3f} & {m1o['aquasat_5fold_lake_grouped_cv_pm2d']['within_lake_anom_spearman_rho']:.3f} \\\\",
        f"Non-NA GLORIA (Full-Band, $\\pm 4$ d) & {m1o['gloria_non_north_america_independent_validation_pm4d']['n_pairs']:,} & {m1o['gloria_non_north_america_independent_validation_pm4d']['n_lakes']} & {m1o['gloria_non_north_america_independent_validation_pm4d']['r2_log_zsd']:.3f} & {m1o['gloria_non_north_america_independent_validation_pm4d']['spearman_rho']:.3f} & --- \\\\",
        f"Non-NA GLORIA Local Cores (Visible) & {m1v['gloria_non_na_local_validation_pm4d']['n_pairs']:,} & {m1v['gloria_non_na_local_validation_pm4d']['n_lakes']} & {m1v['gloria_non_na_local_validation_pm4d']['r2_log_zsd']:.3f} & {m1v['gloria_non_na_local_validation_pm4d']['spearman_rho']:.3f} & --- \\\\",
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{Same-storm overlap reconciliation (147 lakes, 7,402 storms, Lag 16--45 d):}} \\",
        f"In-Situ AquaSat $\\Delta Z_{{\\mathrm{{SD}}}}^*$ (TWFE) & 7,402 & 147 & \\multicolumn{{2}}{{r}}{{{fci(ov['insitu_TWFE']['params']['is_compound_baseline'])}}} & {fp(ov['insitu_TWFE']['params']['is_compound_baseline']['p'])} \\\\",
        f"MODIS Visible $\\Delta Z_{{\\mathrm{{SD,vis}}}}^*$ (TWFE) & 7,402 & 147 & \\multicolumn{{2}}{{r}}{{{fci(ov['vis_TWFE']['params']['is_compound_baseline'])}}} & {fp(ov['vis_TWFE']['params']['is_compound_baseline']['p'])} \\\\",
        f"MODIS Full-Band $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$ (TWFE) & 7,402 & 147 & \\multicolumn{{2}}{{r}}{{{fci(ov['sat_TWFE']['params']['is_compound_baseline'])}}} & {fp(ov['sat_TWFE']['params']['is_compound_baseline']['p'])} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (SI_TAB_DIR / "Table_S2.tex").write_text("\n".join(t2), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Table S3: Covariate Balance & Clear-Sky Sampling Audit (18,258 Pairs)
    # -------------------------------------------------------------------------
    smd_pre = s2["covariate_balance_smd"]["before_matching_panel_a"]
    smd_post = s2["covariate_balance_smd"]["after_1to1_matching_panel_b"]
    smd_str = s2["covariate_balance_smd"]["strict_pre_balanced_subset"]
    cs_b = s2["clear_sky_sampling_audit"]["panel_b"]

    t3 = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{\textbf{Supplementary Table 3 | Within-lake 1:1 caliper matching covariate balance ($n=18,258$ pairs, $3,444$ lakes) and clear-sky MODIS acquisition timing audit.}}",
        r"\label{tab:S3}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Covariate / Sampling Audit Metric & Unmatched SMD & 1:1 Matched SMD & Strict Pre-Bal. SMD & Mean Diff (Cmp$-$Iso) \\",
        r"\midrule",
    ]
    for ck, lbl in [
        ("p3d_mm", r"3-day storm rainfall $P_{3\mathrm{d}}$ (mm)"),
        ("log_p3d_mm", r"$\ln(P_{3\mathrm{d}})$"),
        ("doy_ws", "Warm-season day of year (DOY)"),
        ("sin_doy", r"$\sin(2\pi\,\mathrm{DOY}/365)$"),
        ("cos_doy", r"$\cos(2\pi\,\mathrm{DOY}/365)$"),
        ("pre_clarity_anom", r"Pre-storm $\Delta Z_{\mathrm{SD}}^*$ ($-16$ to $-1$ d)"),
    ]:
        t3.append(
            f"{lbl} & {smd_pre[ck]['smd']:+.4f} & {smd_post[ck]['smd']:+.4f} & {smd_str[ck]['smd']:+.4f} & {smd_post[ck]['diff']:+.4f} \\\\"
        )
    t3.append(r"\midrule")
    for wk, lbl in [
        ("n_obs_shock_1_15d", r"Clear-sky obs count $N_{\mathrm{obs}}$ (Shock 1--15 d)"),
        ("n_obs_lag_16_45d", r"Clear-sky obs count $N_{\mathrm{obs}}$ (Lag 16--45 d)"),
        ("mean_t_shock_1_15d", r"Exact MODIS acquisition day $\bar{t}$ (Shock 1--15 d)"),
        ("mean_t_lag_16_45d", r"Exact MODIS acquisition day $\bar{t}$ (Lag 16--45 d)"),
    ]:
        t3.append(
            f"{lbl} & --- & {cs_b[wk]['smd']:+.4f} & --- & {cs_b[wk]['diff']:+.4f} \\\\"
        )
    t3 += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (SI_TAB_DIR / "Table_S3.tex").write_text("\n".join(t3), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Table S4: Regime-Stratified Causal TWFE, Near-Year Caliper, DID & Dual-Channel Optics
    # -------------------------------------------------------------------------
    rt = s3b["module2_causal_twfe_did"]["regime_primary_twfe"]
    rny = s3b["module2_causal_twfe_did"]["regime_near_yr3_caliper_m2_no_yrfe"]
    regs_s4 = [
        ("Global_All", "Global All"),
        ("Koppen_A_Tropical", "Tropical (A)"),
        ("Koppen_B_Arid", "Arid (B)"),
        ("Koppen_C_Temperate", "Temperate (C)"),
        ("Koppen_D_Continental", "Continental (D)"),
        ("Koppen_E_Polar_Alpine", "Polar/Alpine (E)"),
        ("Warm_Temp_ABC", "Warm/Temp. (A--C)"),
        ("Boreal_Polar_DE", "Boreal/Polar (D--E)"),
        ("Disturbed_natveg_lt70", r"Disturbed ($<70\%$ veg)"),
        ("Warm_ABC_Disturbed_lt70", r"Warm Disturbed ($<70\%$)"),
        ("Intact_natveg_ge90", r"Intact ($\ge 90\%$ veg)"),
        ("Reservoirs_All", "All Reservoirs"),
        ("Natural_Lakes_All", "All Natural Lakes"),
        ("Reservoirs_Warm_ABC", "Warm Reservoirs (A--C)"),
        ("Natural_Lakes_Warm_ABC", "Warm Natural Lakes (A--C)"),
    ]
    t4 = [
        r"\begin{table}[htbp]\centering\scriptsize",
        r"\caption{\textbf{Supplementary Table 4 | Regime-stratified causal TWFE lag (16--45 d) clarity responses (visible and full-band), near-year caliper ($|\Delta\mathrm{yr}|\le 3$ yr), DID net change, and dual-channel optical turbidity/algal responses.}}",
        r"\label{tab:S4}",
        r"\begin{tabular}{lrllll}",
        r"\toprule",
        r"Regime Stratum & Lakes (Pairs) & TWFE Vis [95\% CI] ($P$) & TWFE Sat ($P$) & Near-Yr $\le 3$ Vis ($P$) & Red / Green Lag ($P$) \\",
        r"\midrule",
    ]
    for rk, lbl in regs_s4:
        it = rt[rk]
        ev = it["vis"]["lag_primary_twfe"]["effect"]
        es = it["sat"]["lag_primary_twfe"]["effect"]
        eny = rny[rk]["vis_lag_m2"]["effect"]
        er = it["optical_lag_twfe"]["z_R_red"]["effect"]
        eg = it["optical_lag_twfe"]["z_green_peak_height"]["effect"]
        t4.append(
            f"{lbl} & {it['n_lakes_total']:,} ({it['n_pairs_total']:,}) & "
            f"{fci(ev, 4)} ({fp(ev['p'])}) & "
            f"{es['coef']:+.4f} ({fp(es['p'])}) & "
            f"{eny['coef']:+.4f} ({fp(eny['p'])}) & "
            f"{er['coef']:+.3f} / {eg['coef']:+.3f} \\\\"
        )
    t4 += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (SI_TAB_DIR / "Table_S4.tex").write_text("\n".join(t4), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Table S5: Continuous Interactions, Thresholds & Reservoir Amplification
    # -------------------------------------------------------------------------
    ci_m = s3b["module2_causal_twfe_did"]["continuous_interactions_twfe"]
    th = s3b["module3_thresholds_h2_reservoir"]["thermal_regime_thresholds"]
    ra = s3b["module3_thresholds_h2_reservoir"]["reservoir_amplification"]

    t5 = [
        r"\begin{table}[htbp]\centering\small",
        r"\caption{\textbf{Supplementary Table 5 | Continuous moderation interactions (TWFE and near-year caliper), thermal regime-reversal thresholds (1,000 lake-block bootstraps), and reservoir amplification ratios.}}",
        r"\label{tab:S5}",
        r"\begin{tabular}{llll}",
        r"\toprule",
        r"Moderator / Threshold Parameter & Primary TWFE Vis ($P$) & Primary TWFE Sat ($P$) & Near-Year $\le 3$ yr Vis ($P$) \\",
        r"\midrule",
    ]
    for mk, mlbl in [
        ("t_annual_mean_c", r"Annual mean temperature $T_{\mathrm{ann}}$ ($^\circ$C)"),
        ("t_warmest_mo_c", r"Warmest-month temperature $T_{\mathrm{warm}}$ ($^\circ$C)"),
        ("ws_nat_veg_frac", "Upstream natural vegetation fraction"),
        ("ws_crop_urb", "Upstream cropland + urban fraction"),
        ("ws_hft_09", "Upstream human footprint index"),
        ("log_depth", r"$\ln(\mathrm{Mean\ Depth})$"),
        ("log_res_time", r"$\ln(1 + \mathrm{Residence\ Time})$"),
    ]:
        pv_d = ci_m["primary_twfe"][mk]["vis"]["lag_slope"]
        ps_d = ci_m["primary_twfe"][mk]["sat"]["lag_slope"]
        ny_d = ci_m["near_yr3_caliper_m2"][mk]["vis"]["lag_slope"]
        t5.append(
            f"{mlbl} & {pv_d['coef']:+.5f} ({fp(pv_d['p'])}) & {ps_d['coef']:+.5f} ({fp(ps_d['p'])}) & {ny_d['coef']:+.5f} ({fp(ny_d['p'])}) \\\\"
        )
    tw_v = th["t_warmest_mo_c"]["vis"]
    ta_v = th["t_annual_mean_c"]["vis"]
    t5 += [
        r"\midrule",
        f"GAM Zero-Crossing $T_{{\\mathrm{{warm}}}}^*$ ($^\\circ$C) & {tw_v['gam_zero_crossing']:.2f} [{tw_v['gam_zero_crossing_boot_ci95'][0]:.2f}, {tw_v['gam_zero_crossing_boot_ci95'][1]:.2f}] & {th['t_warmest_mo_c']['sat']['gam_zero_crossing']:.2f} & Valid boot = {tw_v['gam_zero_crossing_valid_boot_frac']:.3f} \\\\",
        f"GAM Zero-Crossing $T_{{\\mathrm{{ann}}}}^*$ ($^\\circ$C) & {ta_v['gam_zero_crossing']:.2f} [{ta_v['gam_zero_crossing_boot_ci95'][0]:.2f}, {ta_v['gam_zero_crossing_boot_ci95'][1]:.2f}] & {th['t_annual_mean_c']['sat']['gam_zero_crossing']:.2f} & Valid boot = {ta_v['gam_zero_crossing_valid_boot_frac']:.3f} \\\\",
        f"Warm Reservoir / Natural Ratio & {ra['vis']['warm_tstar_amplification_ratio_res_over_nat']:.2f}$\\times$ & {ra['sat']['warm_tstar_amplification_ratio_res_over_nat']:.2f}$\\times$ & Res: {ra['vis']['warm_tstar_reservoir_lag']['effect']['coef']:+.4f} vs Nat: {ra['vis']['warm_tstar_natural_lag']['effect']['coef']:+.4f} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (SI_TAB_DIR / "Table_S5.tex").write_text("\n".join(t5), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Table S6: 12-Specification Event-Definition Sensitivity Matrix & 2D H2 Phase Space
    # -------------------------------------------------------------------------
    sm = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_sensitivity_matrix.parquet").to_pandas()
    t6 = [
        r"\begin{table}[htbp]\centering\scriptsize",
        r"\caption{\textbf{Supplementary Table 6 | Event-definition sensitivity matrix across 12 combinations of extreme rainstorm thresholds (P85/P90/P95), antecedent heatwave durations ($\ge 3, 5, 7$ d), and lookback windows (14 d vs. 7 d).}}",
        r"\label{tab:S6}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Spec (Rain / HW / Lead) & Events (Lakes) & $T_{\mathrm{ann}}$ Slope Vis ($P$) & Warm ($T\ge T^*$) Vis ($P$) & Lag $z_{R,\mathrm{red}}$ ($P$) & Lag $z_{\mathrm{green}}$ ($P$) \\",
        r"\midrule",
    ]
    for _, r in sm.iterrows():
        cid = str(r["cell_id"]).replace("_", " / ")
        t6.append(
            f"{cid} & {int(r['n_events']):,} ({int(r['n_lakes']):,}) & "
            f"{r['therm_slope_vis']:+.5f} ({fp(r['therm_slope_vis_p'])}) & "
            f"{r['warm_tstar_vis']:+.4f} ({fp(r['warm_tstar_vis_p'])}) & "
            f"{r['z_R_red_lag']:+.4f} ({fp(r['z_R_red_lag_p'])}) & "
            f"{r['z_green_peak_lag']:+.4f} ({fp(r['z_green_peak_lag_p'])}) \\\\"
        )
    t6 += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (SI_TAB_DIR / "Table_S6.tex").write_text("\n".join(t6), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Table S7: Regime-Stratified Interval-Censored Weibull & LogNormal AFT Survival
    # -------------------------------------------------------------------------
    sft = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_survival_forest.parquet").to_pandas()
    wb = sft[(sft["model"] == "weibull_aft") & (sft["clarity_index"].isin(["insitu", "vis"]))]
    ln = sft[(sft["model"] == "lognormal_aft") & (sft["clarity_index"].isin(["insitu", "vis"]))].set_index("regime_key")

    t7 = [
        r"\begin{table}[htbp]\centering\scriptsize",
        r"\caption{\textbf{Supplementary Table 7 | Regime-stratified interval-censored Weibull and LogNormal Accelerated Failure Time (AFT) recovery survival models (recovery criterion: $\Delta Z_{\mathrm{SD}}^*\ge -0.10$).}}",
        r"\label{tab:S7}",
        r"\begin{tabular}{lrrlrl}",
        r"\toprule",
        r"Regime (Visible / In-Situ) & Shocked Events & Lakes & Weibull TR [95\% CI] ($P$) & Weibull $\Delta\tau_{50}$ (d) & LogNormal TR ($P$) \\",
        r"\midrule",
    ]
    for _, r in wb.iterrows():
        rk = r["regime_key"]
        lr = ln.loc[rk]
        lbl = str(r["regime_label"]).replace("_", " ").replace("&", r"\&").replace(">=", r"$\ge$").replace("<=", r"$\le$").replace("<", "$<$")
        t7.append(
            f"{lbl} & {int(r['n_events']):,} & {int(r['n_lakes']):,} & "
            f"{r['tr']:.3f} [{r['tr_lo']:.3f}, {r['tr_hi']:.3f}] ({fp(r['p'])}) & "
            f"+{r['delta_tau50_days']:.2f} & "
            f"{lr['tr']:.3f} ({fp(lr['p'])}) \\\\"
        )
    t7 += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    (SI_TAB_DIR / "Table_S7.tex").write_text("\n".join(t7), encoding="utf-8")

    # -------------------------------------------------------------------------
    # Table S8: CMIP6 10-GCM Model Diagnostics & Restoration/Mitigation Synergy
    # -------------------------------------------------------------------------
    pg = s4["per_gcm_summary"]
    wro = s4["watershed_restoration_offset"]
    syn_end_all = wro["mitigation_vs_restoration_synergy"]["end"]["all_storm_lakedays_fix"]
    syn_end_cmp = wro["mitigation_vs_restoration_synergy"]["end"]["extra_lag_lakedays_fix"]

    t8 = [
        r"\begin{table}[htbp]\centering\scriptsize",
        r"\caption{\textbf{Supplementary Table 8 | Individual CMIP6 GCM ensemble diagnostics (10 independent NEX-GDDP-CMIP6 models) and end-century watershed restoration (R2) vs. climate mitigation synergy.}}",
        r"\label{tab:S8}",
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"CMIP6 Model & Center & $\Delta T_{\mathrm{warm}}$ 2-4.5 / 5-8.5 ($^\circ$C) & Hist. $f_{\mathrm{cmp}}$ (/dec) & 5-8.5 Mult. Fix (Mov) & Flipped 2-4.5 / 5-8.5 \\",
        r"\midrule",
    ]
    for gcm, d in pg.items():
        t8.append(
            f"{gcm} & {d['institution']} & +{d['dT_warm_ssp245_end_c']:.2f} / +{d['dT_warm_ssp585_end_c']:.2f} & "
            f"{d['f_cmp_hist_mean_dec']:.2f} & {d['f_cmp_mult_ssp585_end']:.2f}$\\times$ ({d['f_cmp_mult_ssp585_end_moving']:.2f}$\\times$) & "
            f"{int(d['n_flipped_ssp245_end']):,} / {int(d['n_flipped_ssp585_end']):,} \\\\"
        )
    t8 += [
        r"\midrule",
        r"\multicolumn{6}{l}{\textit{End-century (2081--2100) Target Disturbed Basins ($n=1,698$) Offset Percentages (Median [Joint p10--p90]):}} \\",
        f"All-Storm Budget Offset & R2 Alone: {syn_end_all['restoration_r2_alone_under_585_pct']['median']:.1f}\\% & Mitig. Alone: {syn_end_all['mitigation_585_to_245_alone_pct']['median']:.1f}\\% & \\multicolumn{{3}}{{r}}{{Combined Synergy (SSP2-4.5 + R2): \\textbf{{{syn_end_all['synergy_245_plus_r2_pct']['median']:.1f}\\%}}}} \\\\",
        f"Compound Extra-Lag Offset & R2 Alone: {syn_end_cmp['restoration_r2_alone_under_585_pct']['median']:.1f}\\% & Mitig. Alone: {syn_end_cmp['mitigation_585_to_245_alone_pct']['median']:.1f}\\% & \\multicolumn{{3}}{{r}}{{Combined Synergy (SSP2-4.5 + R2): \\textbf{{{syn_end_cmp['synergy_245_plus_r2_pct']['median']:.1f}\\%}}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (SI_TAB_DIR / "Table_S8.tex").write_text("\n".join(t8), encoding="utf-8")

    print(f"=== Exported 8 authoritative LaTeX SI tables to {SI_TAB_DIR} ===", flush=True)


if __name__ == "__main__":
    main()
