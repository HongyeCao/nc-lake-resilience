#!/usr/bin/env python3
"""
Module R1.3: Causal Confounding Decomposition & Near-Year Attenuation Diagnosis:
  1. Near-Year Matching (|Delta yr| <= 3, <= 5) Distribution Shift, Power Audit,
     and Per-Lake Pre-Detrended (Linear & Spline) Full-Sample Regressions.
  2. Antecedent Heatwave x Antecedent Drought (2x2 Four-Quadrant), Strict
     Moisture-Matched Caliper (|Delta P_ante14| <= 10 mm), and Formal Additive
     Excess Interaction I = Y(HW+Rain) - Y(HW) - Y(Rain) + Y(Neither).
  3. Subsequent Secondary Storm Truncation (Right-Censored at Next Storm),
     MODIS Observation-Reuse Audit, & Exclusive-Attribution De-duplication.
  4. Artificial Reservoir vs. Natural Lake Propensity Score Matching (PSM) with
     Bootstrap 95% CI, H2 Continuous Depth x Residence-Time Surface Test, &
     Benjamini-Hochberg FDR Multiplicity Correction.

Outputs:
  - outputs/review_rectification/r1_3_causal_stats.json
"""
from __future__ import annotations

import gc
import json
import math
import time
from datetime import date, timedelta
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import patsy
import polars as pl
import statsmodels.api as sm
from scipy import stats
from scipy.optimize import linear_sum_assignment

from stage_r1_common import (
    CACHE_R1,
    DATA_PROC,
    OUT_R1,
    OUTPUTS,
    bh_fdr,
    ensure_stage3b_enriched_cache,
    get_git_commit,
    ols_cluster_se,
    save_json,
    within_lake_fe_ols_clustered,
)

START_DATE = date(2002, 1, 1)
N_DAYS = 8401
TW_STAR = 14.749
SEED = 20261220


def _decluster_chron(exceed_mask: np.ndarray, score_arr: np.ndarray, min_gap: int = 21) -> list[int]:
    idx_true = np.flatnonzero(exceed_mask)
    if len(idx_true) == 0:
        return []
    splits = np.where(np.diff(idx_true) > 1)[0] + 1
    runs = np.split(idx_true, splits)
    selected: list[int] = []
    last_p = -999999
    min_v, max_v = 16, len(score_arr) - 1 - 45
    for run in runs:
        peak = int(run[int(np.argmax(score_arr[run]))])
        if peak < min_v or peak > max_v:
            continue
        if (peak - last_p) >= min_gap:
            selected.append(peak)
            last_p = peak
    return selected


def _compute_hw5_runs(hot: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Return boolean hw5 mask and list of (start_idx, end_idx_inclusive) for runs >= 5d."""
    n = hot.size
    hw5 = np.zeros(n, dtype=bool)
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if hot[i]:
            j = i + 1
            while j < n and hot[j]:
                j += 1
            if (j - i) >= 5:
                hw5[i:j] = True
                runs.append((i, j - 1))
            i = j
        else:
            i += 1
    return hw5, runs


# ---------------------------------------------------------------------------
# PART 1: Near-Year Attenuation Diagnosis & Per-Lake Pre-Detrended Regressions
# ---------------------------------------------------------------------------

def run_part1_nearyear_and_detrending(
    pa_pd: pd.DataFrame, pb_pd: pd.DataFrame, opt_vis_path: Path, obs_path: Path, yr_a_cols: list[str], yr_b_cols: list[str]
) -> dict[str, Any]:
    print("\n[R1.3 Part 1] Near-Year Matching Attenuation Diagnosis & Per-Lake Pre-Detrending...", flush=True)
    t0 = time.time()

    pb = pb_pd.copy()
    pb["abs_yr_diff"] = (pb["year_c"] - pb["year_i"]).abs()
    ctrl_b = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols
    ctrl_b_m2 = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"]

    # 1A. Distribution shift & power comparison across All vs <=5yr vs <=3yr
    subsets = {
        "All_Pairs": np.ones(len(pb), dtype=bool),
        "NearYear_le5": (pb["abs_yr_diff"] <= 5).to_numpy(),
        "NearYear_le3": (pb["abs_yr_diff"] <= 3).to_numpy(),
        "FarYear_gt3": (pb["abs_yr_diff"] > 3).to_numpy(),
    }
    dist_audit: dict[str, Any] = {}
    for sname, mask in subsets.items():
        s = pb.loc[mask].copy()
        # Warm ABC effect (TWFE and M2) + thermal slope
        sw = s[s["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])].dropna(subset=["d_lag_delta_zsd_vis_star"] + ctrl_b)
        st = s[s["t_warmest_mo_c"] >= TW_STAR].dropna(subset=["d_lag_delta_zsd_vis_star"] + ctrl_b)
        sa = s.dropna(subset=["d_lag_delta_zsd_vis_star", "t_warmest_mo_c"] + ctrl_b)

        rw_twfe = ols_cluster_se(
            sw["d_lag_delta_zsd_vis_star"].to_numpy(),
            np.column_stack([np.ones(len(sw)), sw[ctrl_b].to_numpy()]),
            sw["Hylak_id"].to_numpy(),
            col_names=["Intercept"] + ctrl_b,
        )
        rw_m2 = ols_cluster_se(
            sw["d_lag_delta_zsd_vis_star"].to_numpy(),
            np.column_stack([np.ones(len(sw)), sw[ctrl_b_m2].to_numpy()]),
            sw["Hylak_id"].to_numpy(),
            col_names=["Intercept"] + ctrl_b_m2,
        )
        rt_twfe = ols_cluster_se(
            st["d_lag_delta_zsd_vis_star"].to_numpy(),
            np.column_stack([np.ones(len(st)), st[ctrl_b].to_numpy()]),
            st["Hylak_id"].to_numpy(),
            col_names=["Intercept"] + ctrl_b,
        )
        r_slp = ols_cluster_se(
            sa["d_lag_delta_zsd_vis_star"].to_numpy(),
            np.column_stack([np.ones(len(sa)), sa["t_warmest_mo_c"].to_numpy(), sa[ctrl_b].to_numpy()]),
            sa["Hylak_id"].to_numpy(),
            col_names=["Intercept", "t_warmest_mo_c"] + ctrl_b,
        )
        # Statistical power to detect true effect = -0.0327 at alpha=0.05 given subset SE
        se_w = rw_twfe["params"]["Intercept"]["se"]
        mde_80 = 2.802 * se_w  # z_0.975 + z_0.80 = 1.96 + 0.842
        power_at_0327 = float(stats.norm.sf(1.96 - 0.0327 / max(se_w, 1e-9)) + stats.norm.sf(1.96 + 0.0327 / max(se_w, 1e-9)))

        dist_audit[sname] = {
            "n_pairs": int(len(s)),
            "n_lakes": int(s["Hylak_id"].nunique()),
            "mean_abs_lat": round(float(s["core_lat"].abs().mean()), 3),
            "mean_t_warmest_mo_c": round(float(s["t_warmest_mo_c"].mean()), 3),
            "pct_warm_abc": round(float(100.0 * s["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]).mean()), 2),
            "pct_tropical": round(float(100.0 * (s["koppen_major"] == "A_Tropical").mean()), 2),
            "pct_polar": round(float(100.0 * (s["koppen_major"] == "E_Polar_Alpine").mean()), 2),
            "mean_year_diff_c_minus_i": round(float((s["year_c"] - s["year_i"]).mean()), 3),
            "mean_n_lag_obs_c": round(float(s["n_lag_obs_c"].mean()), 3),
            "mean_n_lag_obs_i": round(float(s["n_lag_obs_i"].mean()), 3),
            "pct_missing_lag_obs_either": round(float(100.0 * s["d_lag_delta_zsd_vis_star"].isna().mean()), 2),
            "warm_abc_n_pairs_valid": int(len(sw)),
            "warm_abc_twfe_coef": round(rw_twfe["params"]["Intercept"]["coef"], 5),
            "warm_abc_twfe_se": round(se_w, 5),
            "warm_abc_twfe_p": rw_twfe["params"]["Intercept"]["p"],
            "warm_abc_m2_coef": round(rw_m2["params"]["Intercept"]["coef"], 5),
            "warm_abc_m2_p": rw_m2["params"]["Intercept"]["p"],
            "warm_abc_mde_80pct": round(mde_80, 5),
            "warm_abc_power_for_0327": round(power_at_0327, 4),
            "warm_tstar_twfe_coef": round(rt_twfe["params"]["Intercept"]["coef"], 5),
            "warm_tstar_twfe_p": rt_twfe["params"]["Intercept"]["p"],
            "thermal_slope_twfe": round(r_slp["params"]["t_warmest_mo_c"]["coef"], 6),
            "thermal_slope_twfe_p": r_slp["params"]["t_warmest_mo_c"]["p"],
        }

    # 1B. Per-Lake Pre-Detrended Clarity Anomalies (Linear & Spline df=3 per lake over 2002-2024)
    # Remove each lake's own secular clarity trend directly from all 1.68M MODIS observations!
    print("  -> Removing per-lake linear and spline (df=3) long-term trends from all 1.68M MODIS obs...", flush=True)
    opt_v = (
        pl.read_parquet(opt_vis_path)
        .with_columns(
            ((pl.col("obs_date") - pl.date(2002, 1, 1)).dt.total_days().cast(pl.Float64) / 365.25 - 11.5).alias("t_yr_c")
        )
        .sort(["Hylak_id", "obs_date"])
    )
    oh = opt_v["Hylak_id"].to_numpy()
    ot = opt_v["t_yr_c"].to_numpy()
    oy = opt_v["delta_zsd_vis_star"].to_numpy().astype(np.float64)

    # Global cubic spline basis on t_yr_c in [-11.5, 11.5] (shared knot positions at -11.5, -3.83, 3.83, 11.5)
    B_t = np.asarray(patsy.dmatrix("cr(t, df=3)", {"t": ot}), dtype=np.float64)  # (N, 4) incl intercept

    resid_lin = np.empty_like(oy)
    resid_sp3 = np.empty_like(oy)
    lake_trend_slopes = []

    uh, sp_a, cnt_a = np.unique(oh, return_index=True, return_counts=True)
    for h, sp, cnt in zip(uh, sp_a, cnt_a):
        sl = slice(sp, sp + cnt)
        yt = oy[sl]
        tt = ot[sl]
        ok = np.isfinite(yt)
        if ok.sum() < 10:
            resid_lin[sl] = yt
            resid_sp3[sl] = yt
            continue
        # Linear detrend
        tm = tt[ok].mean()
        ym = yt[ok].mean()
        dt = tt[ok] - tm
        var_t = float(np.dot(dt, dt))
        slp = float(np.dot(dt, yt[ok] - ym) / max(var_t, 1e-9))
        resid_lin[sl] = yt - (ym + slp * (tt - tm))
        lake_trend_slopes.append((int(h), slp * 10.0))  # per decade

        # Spline df=3 detrend (ridge-stabilized 1e-6 for lakes with sparse years)
        Bt = B_t[sl]
        Bt_ok = Bt[ok]
        A = Bt_ok.T @ Bt_ok + 1e-6 * np.eye(Bt.shape[1])
        beta_s = np.linalg.solve(A, Bt_ok.T @ yt[ok])
        resid_sp3[sl] = yt - Bt @ beta_s

    opt_det = opt_v.select(["Hylak_id", "obs_date"]).with_columns(
        pl.Series("dz_vis_det_lin", resid_lin.astype(np.float32)),
        pl.Series("dz_vis_det_sp3", resid_sp3.astype(np.float32)),
    )

    # Join detrended anomalies to Panel A observation panel and aggregate lag [16, 45] per event_id
    obs_det_ev = (
        pl.scan_parquet(obs_path)
        .filter(pl.col("obs_window") == "lag_16_45d")
        .select(["event_id", "Hylak_id", "obs_exact_date"])
        .join(opt_det.lazy().rename({"obs_date": "obs_exact_date"}), on=["Hylak_id", "obs_exact_date"], how="left")
        .group_by("event_id")
        .agg(
            pl.col("dz_vis_det_lin").mean().alias("lag_det_lin"),
            pl.col("dz_vis_det_sp3").mean().alias("lag_det_sp3"),
        )
        .collect()
        .to_pandas()
    )

    # Merge onto Panel A & Panel B
    pa_d = pa_pd.merge(obs_det_ev, on="event_id", how="left")
    pa_d["cmp"] = pa_d["is_compound_baseline"].astype(np.float64)
    pa_d["cmp_x_tw"] = pa_d["cmp"] * pa_d["t_warmest_mo_c"]
    ctrl_a = ["log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_a_cols

    pb_d = (
        pb.merge(obs_det_ev.rename(columns={"event_id": "event_id_c", "lag_det_lin": "lag_det_lin_c", "lag_det_sp3": "lag_det_sp3_c"}), on="event_id_c", how="left")
        .merge(obs_det_ev.rename(columns={"event_id": "event_id_i", "lag_det_lin": "lag_det_lin_i", "lag_det_sp3": "lag_det_sp3_i"}), on="event_id_i", how="left")
    )
    pb_d["d_lag_det_lin"] = pb_d["lag_det_lin_c"] - pb_d["lag_det_lin_i"]
    pb_d["d_lag_det_sp3"] = pb_d["lag_det_sp3_c"] - pb_d["lag_det_sp3_i"]

    detrend_results: dict[str, Any] = {}
    for spec_name, col_a, col_b in [
        ("Original_Undetrended", "lag_vis_clarity_anom_mean", "d_lag_delta_zsd_vis_star"),
        ("PerLake_Linear_Detrended", "lag_det_lin", "d_lag_det_lin"),
        ("PerLake_Spline3_Detrended", "lag_det_sp3", "d_lag_det_sp3"),
    ]:
        # Panel A: Warm ABC, Warm T>=T*, Thermal Slope
        pa_wabc = within_lake_fe_ols_clustered(pa_d[pa_d["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])], col_a, ["cmp"] + ctrl_a)
        pa_wt = within_lake_fe_ols_clustered(pa_d[pa_d["t_warmest_mo_c"] >= TW_STAR], col_a, ["cmp"] + ctrl_a)
        pa_slp = within_lake_fe_ols_clustered(pa_d, col_a, ["cmp", "cmp_x_tw"] + ctrl_a)

        # Panel B: Warm ABC, Warm T>=T*, Tropical, Reservoirs, Thermal Slope (All & Near-Year <=3)
        pb_valid = pb_d.dropna(subset=[col_b, "t_warmest_mo_c"] + ctrl_b)
        pb_wabc = pb_valid[pb_valid["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])]
        pb_wt = pb_valid[pb_valid["t_warmest_mo_c"] >= TW_STAR]
        pb_trop = pb_valid[pb_valid["koppen_major"] == "A_Tropical"]
        pb_res = pb_valid[pb_valid["is_reservoir"] == 1.0]

        r_pb_wabc = ols_cluster_se(pb_wabc[col_b].to_numpy(), np.column_stack([np.ones(len(pb_wabc)), pb_wabc[ctrl_b].to_numpy()]), pb_wabc["Hylak_id"].to_numpy(), col_names=["Intercept"] + ctrl_b)
        r_pb_wt = ols_cluster_se(pb_wt[col_b].to_numpy(), np.column_stack([np.ones(len(pb_wt)), pb_wt[ctrl_b].to_numpy()]), pb_wt["Hylak_id"].to_numpy(), col_names=["Intercept"] + ctrl_b)
        r_pb_trop = ols_cluster_se(pb_trop[col_b].to_numpy(), np.column_stack([np.ones(len(pb_trop)), pb_trop[ctrl_b].to_numpy()]), pb_trop["Hylak_id"].to_numpy(), col_names=["Intercept"] + ctrl_b)
        r_pb_res = ols_cluster_se(pb_res[col_b].to_numpy(), np.column_stack([np.ones(len(pb_res)), pb_res[ctrl_b].to_numpy()]), pb_res["Hylak_id"].to_numpy(), col_names=["Intercept"] + ctrl_b)
        r_pb_slp = ols_cluster_se(pb_valid[col_b].to_numpy(), np.column_stack([np.ones(len(pb_valid)), pb_valid["t_warmest_mo_c"].to_numpy(), pb_valid[ctrl_b].to_numpy()]), pb_valid["Hylak_id"].to_numpy(), col_names=["Intercept", "t_warmest_mo_c"] + ctrl_b)

        detrend_results[spec_name] = {
            "panel_a_warm_abc": pa_wabc["params"]["cmp"],
            "panel_a_warm_tstar": pa_wt["params"]["cmp"],
            "panel_a_thermal_slope": pa_slp["params"]["cmp_x_tw"],
            "panel_b_warm_abc": r_pb_wabc["params"]["Intercept"],
            "panel_b_warm_tstar": r_pb_wt["params"]["Intercept"],
            "panel_b_tropical": r_pb_trop["params"]["Intercept"],
            "panel_b_reservoirs": r_pb_res["params"]["Intercept"],
            "panel_b_thermal_slope": r_pb_slp["params"]["t_warmest_mo_c"],
        }

    # Summarize lake secular clarity trends across Warm vs Cold lakes!
    tr_df = pd.DataFrame(lake_trend_slopes, columns=["Hylak_id", "clarity_trend_per_decade"]).merge(
        pb.drop_duplicates("Hylak_id")[["Hylak_id", "t_warmest_mo_c", "koppen_major"]], on="Hylak_id", how="inner"
    )
    trend_summary = {
        "n_lakes": int(len(tr_df)),
        "global_mean_trend_per_dec": round(float(tr_df["clarity_trend_per_decade"].mean()), 5),
        "warm_abc_mean_trend_per_dec": round(float(tr_df.loc[tr_df["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]), "clarity_trend_per_decade"].mean()), 5),
        "cold_de_mean_trend_per_dec": round(float(tr_df.loc[tr_df["koppen_major"].isin(["D_Continental", "E_Polar_Alpine"]), "clarity_trend_per_decade"].mean()), 5),
        "corr_trend_vs_twarm_r": round(float(stats.pearsonr(tr_df["t_warmest_mo_c"], tr_df["clarity_trend_per_decade"])[0]), 4),
        "corr_trend_vs_twarm_p": float(stats.pearsonr(tr_df["t_warmest_mo_c"], tr_df["clarity_trend_per_decade"])[1]),
    }

    print(
        f"  [OK] Near-Year <=3yr Warm ABC: coef={dist_audit['NearYear_le3']['warm_abc_twfe_coef']:+.4f} "
        f"(SE={dist_audit['NearYear_le3']['warm_abc_twfe_se']:.4f}, power={dist_audit['NearYear_le3']['warm_abc_power_for_0327']:.2f}) | "
        f"Per-Lake Linear Detrended Panel B Warm ABC={detrend_results['PerLake_Linear_Detrended']['panel_b_warm_abc']['coef']:+.4f} "
        f"(p={detrend_results['PerLake_Linear_Detrended']['panel_b_warm_abc']['p']:.2e}), "
        f"Slope={detrend_results['PerLake_Linear_Detrended']['panel_b_thermal_slope']['coef']:+.5f} "
        f"(p={detrend_results['PerLake_Linear_Detrended']['panel_b_thermal_slope']['p']:.2e}) | "
        f"Spline3 Detrended Warm ABC={detrend_results['PerLake_Spline3_Detrended']['panel_b_warm_abc']['coef']:+.4f} "
        f"(p={detrend_results['PerLake_Spline3_Detrended']['panel_b_warm_abc']['p']:.2e}) [{time.time()-t0:.1f}s]",
        flush=True,
    )

    return {
        "near_year_distribution_and_power_audit": dist_audit,
        "lake_secular_clarity_trend_vs_climate": trend_summary,
        "per_lake_pre_detrended_regressions": detrend_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# PART 2: Heatwave x Drought (2x2), Strict Moisture Caliper, & Additive
# Excess Interaction I = Y(HW+Rain) - Y(HW) - Y(Rain) + Y(Neither)
# ---------------------------------------------------------------------------

def run_part2_drought_and_additive_interaction(
    pa_pd: pd.DataFrame, pb_pd: pd.DataFrame, opt_vis_path: Path, yr_a_cols: list[str], yr_b_cols: list[str]
) -> dict[str, Any]:
    print("\n[R1.3 Part 2] Antecedent Heatwave x Drought (2x2), Moisture Caliper & Additive Interaction...", flush=True)
    t0 = time.time()

    # --- 2A. 2x2 Four-Quadrant (Heatwave x Antecedent 14d Dryness) on Panel A ---
    pa = pa_pd.copy()
    # Within-lake median antecedent 14-day rainfall defines Wet vs Dry for each lake!
    lk_p14_med = pa.groupby("Hylak_id")["p_ante14_mm"].transform("median")
    lk_p14_q33 = pa.groupby("Hylak_id")["p_ante14_mm"].transform(lambda s: np.nanpercentile(s, 33.33))
    pa["is_dry_med"] = (pa["p_ante14_mm"] <= lk_p14_med).astype(np.int8)
    pa["is_dry_q33"] = (pa["p_ante14_mm"] <= lk_p14_q33).astype(np.int8)
    pa["cmp"] = pa["is_compound_baseline"].astype(np.int8)

    ctrl_a_nodry = ["log_p3d_mm", "sin_doy", "cos_doy"] + yr_a_cols
    ctrl_a_full = ["log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_a_cols

    def _fit_2x2(df_s: pd.DataFrame, dry_col: str) -> dict[str, Any]:
        d = df_s.copy()
        # Indicators relative to Group A (No HW + Wet):
        d["gB_hw_wet"] = ((d["cmp"] == 1) & (d[dry_col] == 0)).astype(np.float64)
        d["gC_nohw_dry"] = ((d["cmp"] == 0) & (d[dry_col] == 1)).astype(np.float64)
        d["gD_hw_dry"] = ((d["cmp"] == 1) & (d[dry_col] == 1)).astype(np.float64)

        r = within_lake_fe_ols_clustered(
            d, "lag_vis_clarity_anom_mean",
            ["gB_hw_wet", "gC_nohw_dry", "gD_hw_dry"] + ctrl_a_nodry,
            cluster_col="Hylak_id",
        )
        # Also test net HW effect within Wet (B - A = gB) and within Dry (D - C = gD - gC) via linear contrast!
        b = r["beta"]
        V = r["V"]
        # Index 0=gB, 1=gC, 2=gD
        diff_dc = float(b[2] - b[1])
        se_dc = float(math.sqrt(max(V[2, 2] + V[1, 1] - 2.0 * V[2, 1], 1e-18)))
        t_dc = diff_dc / se_dc
        p_dc = float(2.0 * stats.t.sf(abs(t_dc), df=r["df_t"]))
        # HW x Dry interaction: (D - C) - (B - A) = gD - gC - gB
        c_vec = np.zeros(len(b))
        c_vec[0], c_vec[1], c_vec[2] = -1.0, -1.0, 1.0
        inter = float(c_vec @ b)
        se_int = float(math.sqrt(max(float(c_vec @ V @ c_vec), 1e-18)))
        p_int = float(2.0 * stats.t.sf(abs(inter / se_int), df=r["df_t"]))

        return {
            "n_events": r["n"],
            "n_lakes": r["n_lakes"],
            "counts": {
                "A_NoHW_Wet": int(((d["cmp"] == 0) & (d[dry_col] == 0)).sum()),
                "B_HW_Wet": int(((d["cmp"] == 1) & (d[dry_col] == 0)).sum()),
                "C_NoHW_Dry": int(((d["cmp"] == 0) & (d[dry_col] == 1)).sum()),
                "D_HW_Dry": int(((d["cmp"] == 1) & (d[dry_col] == 1)).sum()),
            },
            "B_HW_Wet_vs_A": r["params"]["gB_hw_wet"],
            "C_NoHW_Dry_vs_A": r["params"]["gC_nohw_dry"],
            "D_HW_Dry_vs_A": r["params"]["gD_hw_dry"],
            "Net_HW_within_Dry_D_minus_C": {
                "coef": round(diff_dc, 5),
                "se": round(se_dc, 5),
                "ci95": [round(diff_dc - 1.96 * se_dc, 5), round(diff_dc + 1.96 * se_dc, 5)],
                "p": p_dc,
            },
            "HW_x_Dry_Interaction_DminusC_minus_BminusA": {
                "coef": round(inter, 5),
                "se": round(se_int, 5),
                "ci95": [round(inter - 1.96 * se_int, 5), round(inter + 1.96 * se_int, 5)],
                "p": p_int,
            },
        }

    quad_2x2 = {
        "Warm_ABC_MedianSplit": _fit_2x2(pa[pa["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])], "is_dry_med"),
        "Warm_Tstar_MedianSplit": _fit_2x2(pa[pa["t_warmest_mo_c"] >= TW_STAR], "is_dry_med"),
        "Cold_Tstar_MedianSplit": _fit_2x2(pa[pa["t_warmest_mo_c"] < TW_STAR], "is_dry_med"),
        "Warm_ABC_BottomTercileDry": _fit_2x2(pa[pa["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])], "is_dry_q33"),
    }

    # Thermal slope separately within Wet-antecedent and Dry-antecedent storms
    pa["cmp_x_tw"] = pa["cmp"].astype(np.float64) * pa["t_warmest_mo_c"]
    slope_wet = within_lake_fe_ols_clustered(pa[pa["is_dry_med"] == 0], "lag_vis_clarity_anom_mean", ["cmp", "cmp_x_tw"] + ctrl_a_full)
    slope_dry = within_lake_fe_ols_clustered(pa[pa["is_dry_med"] == 1], "lag_vis_clarity_anom_mean", ["cmp", "cmp_x_tw"] + ctrl_a_full)

    # --- 2B. Strict Antecedent-Moisture Caliper on Panel B (|Delta P_ante14| <= 10 mm and <= 5 mm) ---
    pb = pb_pd.copy()
    pb["abs_dp14"] = (pb["p_ante14_mm_c"] - pb["p_ante14_mm_i"]).abs()
    ctrl_b = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols
    caliper_res: dict[str, Any] = {}
    for cal_mm in [10.0, 5.0]:
        sub_c = pb[pb["abs_dp14"] <= cal_mm].dropna(subset=["d_lag_delta_zsd_vis_star", "t_warmest_mo_c"] + ctrl_b)
        sub_cw = sub_c[sub_c["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])]
        sub_ct = sub_c[sub_c["t_warmest_mo_c"] >= TW_STAR]
        r_sl = ols_cluster_se(sub_c["d_lag_delta_zsd_vis_star"].to_numpy(), np.column_stack([np.ones(len(sub_c)), sub_c["t_warmest_mo_c"].to_numpy(), sub_c[ctrl_b].to_numpy()]), sub_c["Hylak_id"].to_numpy(), col_names=["Intercept", "t_warmest_mo_c"] + ctrl_b)
        r_wabc = ols_cluster_se(sub_cw["d_lag_delta_zsd_vis_star"].to_numpy(), np.column_stack([np.ones(len(sub_cw)), sub_cw[ctrl_b].to_numpy()]), sub_cw["Hylak_id"].to_numpy(), col_names=["Intercept"] + ctrl_b)
        r_wt = ols_cluster_se(sub_ct["d_lag_delta_zsd_vis_star"].to_numpy(), np.column_stack([np.ones(len(sub_ct)), sub_ct[ctrl_b].to_numpy()]), sub_ct["Hylak_id"].to_numpy(), col_names=["Intercept"] + ctrl_b)
        caliper_res[f"caliper_le_{int(cal_mm)}mm"] = {
            "n_pairs_all": int(len(sub_c)),
            "n_lakes_all": int(sub_c["Hylak_id"].nunique()),
            "mean_dp14_mm": round(float((sub_c["p_ante14_mm_c"] - sub_c["p_ante14_mm_i"]).mean()), 3),
            "thermal_slope": r_sl["params"]["t_warmest_mo_c"],
            "warm_abc_n": int(len(sub_cw)),
            "warm_abc_effect": r_wabc["params"]["Intercept"],
            "warm_tstar_n": int(len(sub_ct)),
            "warm_tstar_effect": r_wt["params"]["Intercept"],
        }

    # --- 2C. Formal Additive Excess Interaction I = Y(HW+Rain) - Y(HW) - Y(Rain) + Y(Neither) ---
    # Extract genuine Isolated Heatwave (HW_only) and Baseline (Neither) windows across all 3,450 Panel A lakes
    # directly from stage1_global_era5_daily.parquet + r1_opt_vis.parquet!
    print("  -> Extracting genuine Isolated Heatwave (HW_only) & Neither baseline windows across 3,450 Panel A lakes...", flush=True)
    t_int = time.time()

    pa_lakes_df = (
        pa_pd.drop_duplicates("Hylak_id")[["Hylak_id", "core_lat", "t_warmest_mo_c", "koppen_major", "spatial_cell_5deg"]]
        .sort_values("Hylak_id")
    )
    pa_hids = pa_lakes_df["Hylak_id"].to_list()
    lat_map = dict(zip(pa_hids, pa_lakes_df["core_lat"].to_list()))
    tw_map = dict(zip(pa_hids, pa_lakes_df["t_warmest_mo_c"].to_list()))
    kp_map = dict(zip(pa_hids, pa_lakes_df["koppen_major"].to_list()))
    cell_map = dict(zip(pa_hids, pa_lakes_df["spatial_cell_5deg"].to_list()))
    band_map = {h: ("NH_temp_boreal" if lat_map[h] >= 23.5 else ("SH_temp" if lat_map[h] <= -23.5 else "Tropical")) for h in pa_hids}

    # Index r1_opt_vis.parquet per lake for O(1) prefix-sum lag [16, 45] queries
    opt_v = (
        pl.read_parquet(opt_vis_path)
        .filter(pl.col("Hylak_id").is_in(pa_hids))
        .with_columns((pl.col("obs_date") - pl.date(2002, 1, 1)).dt.total_days().cast(pl.Int32).alias("obs_idx"))
        .sort(["Hylak_id", "obs_idx"])
    )
    oh = opt_v["Hylak_id"].to_numpy()
    oi = opt_v["obs_idx"].to_numpy()
    ov = opt_v["delta_zsd_vis_star"].to_numpy().astype(np.float64)
    uh, sp_o, cnt_o = np.unique(oh, return_index=True, return_counts=True)
    opt_map = {int(h): (oi[s : s + c], np.concatenate(([0.0], np.cumsum(ov[s : s + c])))) for h, s, c in zip(uh, sp_o, cnt_o)}

    all_dates = [START_DATE + timedelta(days=i) for i in range(N_DAYS)]
    years_cal = np.array([d.year for d in all_dates], dtype=np.int16)
    months_cal = np.array([d.month for d in all_dates], dtype=np.int8)
    doys_cal = np.array([min(d.timetuple().tm_yday, 365) for d in all_dates], dtype=np.int16)
    doy_win_idx = [np.flatnonzero(np.minimum(np.abs(doys_cal - d), 365 - np.abs(doys_cal - d)) <= 7) for d in range(1, 366)]
    month_idx = [np.flatnonzero(months_cal == m) for m in range(1, 13)]
    ws_masks = {
        "NH_temp_boreal": (months_cal >= 5) & (months_cal <= 10),
        "SH_temp": (months_cal >= 11) | (months_cal <= 4),
        "Tropical": np.ones(N_DAYS, dtype=bool),
    }

    # Accumulate HW_only (ref_offset = +7d after HW end AND +0d at HW end for sensitivity) and Neither windows
    # Use columnar lists for speed & low RAM
    ex_hid: list[int] = []
    ex_yr: list[int] = []
    ex_doy: list[int] = []
    ex_hw: list[int] = []
    ex_rain: list[int] = []
    ex_lag: list[float] = []
    ex_lag_off0: list[float] = []  # Sensitivity where HW_only lag starts right after HW end (offset=0)

    con = duckdb.connect()
    con.execute("SET memory_limit='6GB';")
    con.execute("SET threads=4;")

    for c0 in range(0, len(pa_hids), 500):
        ch_hids = pa_hids[c0 : min(len(pa_hids), c0 + 500)]
        con.register("ch_hids", pl.DataFrame({"Hylak_id": ch_hids}).to_arrow())
        era_pl = pl.from_arrow(con.sql(
            f"""
            SELECT e.Hylak_id, e.tmax_c, e.precip_mm
            FROM read_parquet('{(DATA_PROC / "stage1_global_era5_daily.parquet").as_posix()}') e
            SEMI JOIN ch_hids c ON e.Hylak_id = c.Hylak_id
            ORDER BY e.Hylak_id, e.date
            """
        ).to_arrow_table())
        B = len(ch_hids)
        tmax_m = era_pl["tmax_c"].to_numpy().reshape(B, N_DAYS).astype(np.float32)
        prec_m = era_pl["precip_mm"].to_numpy().reshape(B, N_DAYS).astype(np.float32)
        del era_pl

        p3d_m = np.zeros_like(prec_m)
        p3d_m[:, 0] = prec_m[:, 0]
        p3d_m[:, 1] = prec_m[:, 0] + prec_m[:, 1]
        p3d_m[:, 2:] = prec_m[:, 2:] + prec_m[:, 1:-1] + prec_m[:, :-2]

        cs_t = np.concatenate([np.zeros((B, 1), dtype=np.float64), np.cumsum(tmax_m, axis=1, dtype=np.float64)], axis=1)
        tp7 = np.full((B, N_DAYS), -999.0, dtype=np.float32)
        tp7[:, 7:] = ((cs_t[:, 7:N_DAYS] - cs_t[:, 0 : N_DAYS - 7]) / 7.0).astype(np.float32)
        t3d = np.full((B, N_DAYS), -999.0, dtype=np.float32)
        t3d[:, 2:] = ((cs_t[:, 3 : N_DAYS + 1] - cs_t[:, 0 : N_DAYS - 2]) / 3.0).astype(np.float32)
        mc = np.empty((B, 12), dtype=np.float32)
        for m_i, mi in enumerate(month_idx):
            mc[:, m_i] = tmax_m[:, mi].mean(axis=1)
        dmc = mc[:, months_cal - 1]
        q90_d = np.empty((B, 365), dtype=np.float32)
        for d_i, wi in enumerate(doy_win_idx):
            q90_d[:, d_i] = np.quantile(tmax_m[:, wi], 0.90, axis=1)
        hot_m = tmax_m > q90_d[:, doys_cal - 1]

        for bi, hid in enumerate(ch_hids):
            tup = opt_map.get(hid)
            if tup is None:
                continue
            o_idx, cs_v = tup
            act = ws_masks[band_map[hid]] & (dmc[bi] >= 5.0) & (tp7[bi] >= 5.0) & (t3d[bi] >= 3.0)
            if int(act.sum()) < 60:
                continue
            p3d = p3d_m[bi]
            thr90 = max(float(np.quantile(p3d[act], 0.90)), 5.0)
            ex90 = act & (p3d >= thr90)
            cs_ex90 = np.concatenate(([0], np.cumsum(ex90, dtype=np.int32)))

            hw5, hw_runs = _compute_hw5_runs(hot_m[bi])
            cs_hw5 = np.concatenate(([0], np.cumsum(hw5, dtype=np.int32)))

            # 1) Isolated Heatwaves (HW_only): hw_runs in active warm season with NO P90 storm in [run_start-7, run_end+21]
            last_hw_ref = -999
            for rs, re in hw_runs:
                ref_e = re + 7  # aligns with compound storm occurring ~7d after HW end
                if ref_e < 20 or ref_e > N_DAYS - 46:
                    continue
                if not act[re] or not act[ref_e]:
                    continue
                if (ref_e - last_hw_ref) < 21:
                    continue
                # Ensure NO P90 rainstorm near the heatwave [rs - 3, re + 21]
                r0, r1 = max(0, rs - 3), min(N_DAYS, re + 22)
                if cs_ex90[r1] > cs_ex90[r0]:
                    continue
                # Query lag [ref_e + 16, ref_e + 45] AND [re + 16, re + 45]
                lo = int(np.searchsorted(o_idx, ref_e + 16, side="left"))
                hi = int(np.searchsorted(o_idx, ref_e + 45, side="right"))
                if hi <= lo:
                    continue
                v_lag = float((cs_v[hi] - cs_v[lo]) / (hi - lo))
                lo0 = int(np.searchsorted(o_idx, re + 16, side="left"))
                hi0 = int(np.searchsorted(o_idx, re + 45, side="right"))
                v_lag0 = float((cs_v[hi0] - cs_v[lo0]) / (hi0 - lo0)) if hi0 > lo0 else np.nan

                ex_hid.append(hid)
                ex_yr.append(int(years_cal[ref_e]))
                ex_doy.append(int(doys_cal[ref_e]))
                ex_hw.append(1)
                ex_rain.append(0)
                ex_lag.append(v_lag)
                ex_lag_off0.append(v_lag0)
                last_hw_ref = ref_e

            # 2) Baseline Neither windows: active warm-season dates stepped every 30 days with NO hw5 in [-16, 0]
            #    and NO P90 rainstorm in [-16, +14]
            act_days = np.flatnonzero(act)
            act_days = act_days[(act_days >= 20) & (act_days <= N_DAYS - 46)]
            last_n = -999
            for d in act_days[::15]:
                d_int = int(d)
                if (d_int - last_n) < 30:
                    continue
                # No hw5 in [d-16, d] and no P90 rain in [d-16, d+14]
                if cs_hw5[d_int + 1] > cs_hw5[max(0, d_int - 16)]:
                    continue
                if cs_ex90[min(N_DAYS, d_int + 15)] > cs_ex90[max(0, d_int - 16)]:
                    continue
                lo = int(np.searchsorted(o_idx, d_int + 16, side="left"))
                hi = int(np.searchsorted(o_idx, d_int + 45, side="right"))
                if hi <= lo:
                    continue
                v_lag = float((cs_v[hi] - cs_v[lo]) / (hi - lo))
                ex_hid.append(hid)
                ex_yr.append(int(years_cal[d_int]))
                ex_doy.append(int(doys_cal[d_int]))
                ex_hw.append(0)
                ex_rain.append(0)
                ex_lag.append(v_lag)
                ex_lag_off0.append(v_lag)
                last_n = d_int

        del tmax_m, prec_m, p3d_m, tp7, t3d, hot_m
        gc.collect()

    # Combine with Panel A events (Rain_only: hw=0, rain=1; HW+Rain: hw=1, rain=1)
    pa_sub = pa_pd[["Hylak_id", "year", "doy", "is_compound_baseline", "lag_vis_clarity_anom_mean"]].dropna().copy()
    pa_sub = pa_sub.rename(columns={"is_compound_baseline": "hw", "lag_vis_clarity_anom_mean": "lag_vis"})
    pa_sub["hw"] = pa_sub["hw"].astype(np.int8)
    pa_sub["rain"] = np.int8(1)
    pa_sub["lag_vis_off0"] = pa_sub["lag_vis"]

    ctrl_df = pd.DataFrame({
        "Hylak_id": ex_hid,
        "year": ex_yr,
        "doy": ex_doy,
        "hw": np.array(ex_hw, dtype=np.int8),
        "rain": np.array(ex_rain, dtype=np.int8),
        "lag_vis": np.array(ex_lag, dtype=np.float64),
        "lag_vis_off0": np.array(ex_lag_off0, dtype=np.float64),
    })

    comb = pd.concat([pa_sub, ctrl_df], ignore_index=True)
    comb["sin_doy"] = np.sin(2.0 * math.pi * comb["doy"] / 365.0)
    comb["cos_doy"] = np.cos(2.0 * math.pi * comb["doy"] / 365.0)
    comb["hw_f"] = comb["hw"].astype(np.float64)
    comb["rain_f"] = comb["rain"].astype(np.float64)
    comb["hw_x_rain"] = comb["hw_f"] * comb["rain_f"]
    comb["t_warmest_mo_c"] = comb["Hylak_id"].map(tw_map)
    comb["koppen_major"] = comb["Hylak_id"].map(kp_map)
    comb["spatial_cell_5deg"] = comb["Hylak_id"].map(cell_map)

    # Year dummies (base 2002)
    yr_cols_c = []
    for y_v in range(2003, 2025):
        cn = f"yr_{y_v}"
        comb[cn] = (comb["year"] == y_v).astype(np.float64)
        yr_cols_c.append(cn)

    x_int_cols = ["hw_f", "rain_f", "hw_x_rain", "sin_doy", "cos_doy"] + yr_cols_c

    def _fit_additive(df_s: pd.DataFrame, y_c: str = "lag_vis") -> dict[str, Any]:
        r_lk = within_lake_fe_ols_clustered(df_s, y_c, x_int_cols, cluster_col="Hylak_id")
        r_c5 = within_lake_fe_ols_clustered(df_s, y_c, x_int_cols, cluster_col="spatial_cell_5deg")
        cnts = {
            "Neither_00": int(((df_s["hw"] == 0) & (df_s["rain"] == 0)).sum()),
            "Rain_Only_01": int(((df_s["hw"] == 0) & (df_s["rain"] == 1)).sum()),
            "HW_Only_10": int(((df_s["hw"] == 1) & (df_s["rain"] == 0)).sum()),
            "HW_plus_Rain_11": int(((df_s["hw"] == 1) & (df_s["rain"] == 1)).sum()),
        }
        return {
            "n_total": r_lk["n"],
            "n_lakes": r_lk["n_lakes"],
            "cell_counts": cnts,
            "beta_HW_isolated": r_lk["params"]["hw_f"],
            "beta_Rain_isolated": r_lk["params"]["rain_f"],
            "beta_Interaction_I_lake_cl": r_lk["params"]["hw_x_rain"],
            "beta_Interaction_I_cell5_cl": r_c5["params"]["hw_x_rain"],
            "total_compound_vs_neither": round(
                r_lk["params"]["hw_f"]["coef"] + r_lk["params"]["rain_f"]["coef"] + r_lk["params"]["hw_x_rain"]["coef"], 5
            ),
        }

    add_int_results = {
        "Global_All": _fit_additive(comb),
        "Warm_Tge14_75": _fit_additive(comb[comb["t_warmest_mo_c"] >= TW_STAR]),
        "Warm_ABC": _fit_additive(comb[comb["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])]),
        "Koppen_A_Tropical": _fit_additive(comb[comb["koppen_major"] == "A_Tropical"]),
        "Cold_Tlt14_75": _fit_additive(comb[comb["t_warmest_mo_c"] < TW_STAR]),
        "Warm_ABC_Offset0_Sensitivity": _fit_additive(comb[comb["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])], y_c="lag_vis_off0"),
    }

    # 3-way continuous interaction: HW x Rain x T_warm
    comb["hw_x_tw"] = comb["hw_f"] * comb["t_warmest_mo_c"]
    comb["rain_x_tw"] = comb["rain_f"] * comb["t_warmest_mo_c"]
    comb["hw_x_rain_x_tw"] = comb["hw_x_rain"] * comb["t_warmest_mo_c"]
    r_3way = within_lake_fe_ols_clustered(
        comb, "lag_vis",
        ["hw_f", "rain_f", "hw_x_rain", "hw_x_tw", "rain_x_tw", "hw_x_rain_x_tw", "sin_doy", "cos_doy"] + yr_cols_c,
        cluster_col="spatial_cell_5deg",
    )

    print(
        f"  [OK] 2x2 Warm ABC: HW+Wet vs NoHW+Wet = {quad_2x2['Warm_ABC_MedianSplit']['B_HW_Wet_vs_A']['coef']:+.4f} "
        f"(p={quad_2x2['Warm_ABC_MedianSplit']['B_HW_Wet_vs_A']['p']:.2e}), "
        f"Net HW within Dry = {quad_2x2['Warm_ABC_MedianSplit']['Net_HW_within_Dry_D_minus_C']['coef']:+.4f} "
        f"(p={quad_2x2['Warm_ABC_MedianSplit']['Net_HW_within_Dry_D_minus_C']['p']:.2e})",
        flush=True,
    )
    print(
        f"  [OK] Moisture Caliper (|dP14|<=10mm, n={caliper_res['caliper_le_10mm']['n_pairs_all']:,}): "
        f"slope={caliper_res['caliper_le_10mm']['thermal_slope']['coef']:+.5f} (p={caliper_res['caliper_le_10mm']['thermal_slope']['p']:.2e}), "
        f"Warm ABC={caliper_res['caliper_le_10mm']['warm_abc_effect']['coef']:+.4f} (p={caliper_res['caliper_le_10mm']['warm_abc_effect']['p']:.2e})",
        flush=True,
    )
    print(
        f"  [OK] Additive Excess Interaction (Warm T>=14.75): "
        f"beta_HW={add_int_results['Warm_Tge14_75']['beta_HW_isolated']['coef']:+.4f} (p={add_int_results['Warm_Tge14_75']['beta_HW_isolated']['p']:.2e}), "
        f"beta_Rain={add_int_results['Warm_Tge14_75']['beta_Rain_isolated']['coef']:+.4f}, "
        f"Interaction I={add_int_results['Warm_Tge14_75']['beta_Interaction_I_lake_cl']['coef']:+.4f} "
        f"(p_lake={add_int_results['Warm_Tge14_75']['beta_Interaction_I_lake_cl']['p']:.2e}, p_cell5={add_int_results['Warm_Tge14_75']['beta_Interaction_I_cell5_cl']['p']:.2e}) | "
        f"3-way HW*Rain*Twarm={r_3way['params']['hw_x_rain_x_tw']['coef']:+.5f} (p={r_3way['params']['hw_x_rain_x_tw']['p']:.2e}) [{time.time()-t0:.1f}s]",
        flush=True,
    )

    del comb, ctrl_df
    gc.collect()
    return {
        "four_quadrant_hw_x_drought": quad_2x2,
        "thermal_slope_by_antecedent_moisture": {
            "Wet_Antecedent": slope_wet["params"]["cmp_x_tw"],
            "Dry_Antecedent": slope_dry["params"]["cmp_x_tw"],
        },
        "strict_moisture_caliper_panel_b": caliper_res,
        "additive_excess_interaction_hw_rain_neither": add_int_results,
        "three_way_hw_x_rain_x_twarm_cell5": {
            "n_total": r_3way["n"],
            "hw_x_tw": r_3way["params"]["hw_x_tw"],
            "rain_x_tw": r_3way["params"]["rain_x_tw"],
            "hw_x_rain_x_tw": r_3way["params"]["hw_x_rain_x_tw"],
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# PART 3: Subsequent Storm Right-Truncation & MODIS Observation-Reuse Audit
# ---------------------------------------------------------------------------

def run_part3_storm_truncation_and_obs_reuse(
    pa_pd: pd.DataFrame, pb_pd: pd.DataFrame, obs_path: Path, yr_a_cols: list[str], yr_b_cols: list[str]
) -> dict[str, Any]:
    print("\n[R1.3 Part 3] Observation-Reuse Audit & Right-Truncation at Next Storm...", flush=True)
    t0 = time.time()

    obs_df = pl.read_parquet(obs_path)
    total_rows = obs_df.height

    # 3A. Exact observation reuse audit across ALL windows and POST [1, 45] window
    def _reuse_stats(df_o: pl.DataFrame) -> dict[str, Any]:
        vc = df_o.group_by(["Hylak_id", "obs_exact_date"]).len()
        n_uniq = vc.height
        n_rows = df_o.height
        n_once = vc.filter(pl.col("len") == 1).height
        n_twice = vc.filter(pl.col("len") == 2).height
        n_ge3 = vc.filter(pl.col("len") >= 3).height
        max_k = int(vc["len"].max())
        return {
            "total_event_obs_rows": int(n_rows),
            "unique_lake_date_obs": int(n_uniq),
            "mean_events_per_unique_obs": round(n_rows / max(n_uniq, 1), 4),
            "pct_unique_obs_reused_ge2": round(100.0 * (n_uniq - n_once) / max(n_uniq, 1), 2),
            "pct_rows_from_reused_obs": round(100.0 * (n_rows - n_once) / max(n_rows, 1), 2),
            "counts_by_multiplicity": {
                "used_1x": int(n_once),
                "used_2x": int(n_twice),
                "used_ge3x": int(n_ge3),
                "max_events_sharing_one_obs": max_k,
            },
        }

    reuse_all = _reuse_stats(obs_df)
    reuse_post = _reuse_stats(obs_df.filter(pl.col("t_rel_days") >= 1))
    reuse_lag = _reuse_stats(obs_df.filter(pl.col("obs_window") == "lag_16_45d"))

    # 3B. Compute exact t_next_storm (days until next P90 declustered storm start at the same lake)
    # Use ALL 274,559 baseline P90 events from stage2_events_sensitivity_grid.parquet!
    ev_p90 = (
        pl.read_parquet(DATA_PROC / "stage2_events_sensitivity_grid.parquet")
        .filter(pl.col("in_p90_grid"))
        .select(["event_id", "Hylak_id", "storm_end_idx"])
        .sort(["Hylak_id", "storm_end_idx"])
        .with_columns(
            (pl.col("storm_end_idx").shift(-1).over("Hylak_id") - pl.col("storm_end_idx")).alias("gap_to_next_p90_end")
        )
        .with_columns(
            # Next storm starts 2 days before its storm_end_idx -> safe pre-next-storm cutoff is gap - 2
            pl.when(pl.col("gap_to_next_p90_end").is_not_null())
            .then(pl.col("gap_to_next_p90_end") - 2)
            .otherwise(pl.lit(9999))
            .alias("max_clean_t_rel")
        )
    )

    obs_post = (
        obs_df.filter((pl.col("t_rel_days") >= 1) & (pl.col("t_rel_days") <= 45))
        .select(["event_id", "Hylak_id", "obs_exact_date", "t_rel_days", "obs_window", "delta_zsd_vis_star"])
        .join(ev_p90.select(["event_id", "max_clean_t_rel"]), on="event_id", how="left")
    )

    # Pure Truncated-at-Next-Storm observations: t_rel_days < max_clean_t_rel (strictly before next P90 storm starts!)
    obs_trunc = obs_post.filter(pl.col("t_rel_days") < pl.col("max_clean_t_rel"))

    # Exclusive attribution (zero reuse!): each unique (Hylak_id, obs_exact_date) assigned ONLY to its
    # most recent preceding storm (minimum positive t_rel_days)!
    obs_excl = (
        obs_post.sort(["Hylak_id", "obs_exact_date", "t_rel_days"])
        .unique(subset=["Hylak_id", "obs_exact_date"], keep="first")
    )

    # Aggregate lag [16, 45] per event_id under both schemes
    lag_trunc = (
        obs_trunc.filter(pl.col("obs_window") == "lag_16_45d")
        .group_by("event_id")
        .agg(pl.col("delta_zsd_vis_star").mean().alias("lag_vis_trunc"))
        .to_pandas()
    )
    lag_excl = (
        obs_excl.filter(pl.col("obs_window") == "lag_16_45d")
        .group_by("event_id")
        .agg(pl.col("delta_zsd_vis_star").mean().alias("lag_vis_excl"))
        .to_pandas()
    )

    # Also compute 5-day pure truncated trajectory for Warm ABC (days 1..45)
    traj_trunc_rows = []
    pa_wabc_ids = set(pa_pd.loc[pa_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]), "event_id"].to_list())
    obs_tw = (
        obs_trunc.filter(pl.col("event_id").is_in(list(pa_wabc_ids)))
        .join(
            pl.from_pandas(pa_pd[["event_id", "is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_a_cols]),
            on="event_id",
            how="inner",
        )
        .to_pandas()
    )
    obs_tw["cmp"] = obs_tw["is_compound_baseline"].astype(np.float64)
    ctrl_a = ["log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_a_cols
    for d0 in range(1, 46, 5):
        d1 = d0 + 4
        b_df = obs_tw[(obs_tw["t_rel_days"] >= d0) & (obs_tw["t_rel_days"] <= d1)]
        if len(b_df) < 50:
            continue
        rb = within_lake_fe_ols_clustered(b_df, "delta_zsd_vis_star", ["cmp"] + ctrl_a)
        traj_trunc_rows.append({
            "bin": f"{d0}-{d1}d",
            "n_obs": rb["n"],
            "n_lakes": rb["n_lakes"],
            "coef": round(rb["params"]["cmp"]["coef"], 5),
            "se": round(rb["params"]["cmp"]["se"], 5),
            "p": rb["params"]["cmp"]["p"],
        })

    # Side-by-side Panel A & Panel B regressions across 4 contamination-control specs
    pa_m = pa_pd.merge(lag_trunc, on="event_id", how="left").merge(lag_excl, on="event_id", how="left")
    pa_m["cmp"] = pa_m["is_compound_baseline"].astype(np.float64)
    pa_m["cmp_x_tw"] = pa_m["cmp"] * pa_m["t_warmest_mo_c"]

    pb_m = (
        pb_pd.merge(lag_trunc.rename(columns={"event_id": "event_id_c", "lag_vis_trunc": "lt_c"}), on="event_id_c", how="left")
        .merge(lag_trunc.rename(columns={"event_id": "event_id_i", "lag_vis_trunc": "lt_i"}), on="event_id_i", how="left")
        .merge(lag_excl.rename(columns={"event_id": "event_id_c", "lag_vis_excl": "le_c"}), on="event_id_c", how="left")
        .merge(lag_excl.rename(columns={"event_id": "event_id_i", "lag_vis_excl": "le_i"}), on="event_id_i", how="left")
    )
    pb_m["d_lag_trunc"] = pb_m["lt_c"] - pb_m["lt_i"]
    pb_m["d_lag_excl"] = pb_m["le_c"] - pb_m["le_i"]
    ctrl_b = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols

    comp_specs: dict[str, Any] = {}
    for s_label, pa_df_s, y_a, pb_df_s, y_b in [
        ("1_Full_Baseline", pa_m, "lag_vis_clarity_anom_mean", pb_m, "d_lag_delta_zsd_vis_star"),
        ("2_Truncated_At_Next_Storm", pa_m, "lag_vis_trunc", pb_m, "d_lag_trunc"),
        ("3_Exclusive_NoObsReuse", pa_m, "lag_vis_excl", pb_m, "d_lag_excl"),
        (
            "4_Strict_45d_StormFree_Subset",
            pa_m[~pa_m["has_subsequent_storm_45d"]],
            "lag_vis_clarity_anom_mean",
            pb_m[(~pb_m["has_subsequent_storm_45d_c"]) & (~pb_m["has_subsequent_storm_45d_i"])],
            "d_lag_delta_zsd_vis_star",
        ),
    ]:
        r_pa_slp = within_lake_fe_ols_clustered(pa_df_s, y_a, ["cmp", "cmp_x_tw"] + ctrl_a)
        r_pa_wabc = within_lake_fe_ols_clustered(pa_df_s[pa_df_s["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])], y_a, ["cmp"] + ctrl_a)
        r_pa_wt = within_lake_fe_ols_clustered(pa_df_s[pa_df_s["t_warmest_mo_c"] >= TW_STAR], y_a, ["cmp"] + ctrl_a)

        pb_v = pb_df_s.dropna(subset=[y_b, "t_warmest_mo_c"] + ctrl_b)
        pb_vw = pb_v[pb_v["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])]
        pb_vt = pb_v[pb_v["t_warmest_mo_c"] >= TW_STAR]
        r_pb_slp = ols_cluster_se(pb_v[y_b].to_numpy(), np.column_stack([np.ones(len(pb_v)), pb_v["t_warmest_mo_c"].to_numpy(), pb_v[ctrl_b].to_numpy()]), pb_v["Hylak_id"].to_numpy(), col_names=["Intercept", "t_warmest_mo_c"] + ctrl_b)
        r_pb_wabc = ols_cluster_se(pb_vw[y_b].to_numpy(), np.column_stack([np.ones(len(pb_vw)), pb_vw[ctrl_b].to_numpy()]), pb_vw["Hylak_id"].to_numpy(), col_names=["Intercept"] + ctrl_b)
        r_pb_wt = ols_cluster_se(pb_vt[y_b].to_numpy(), np.column_stack([np.ones(len(pb_vt)), pb_vt[ctrl_b].to_numpy()]), pb_vt["Hylak_id"].to_numpy(), col_names=["Intercept"] + ctrl_b)

        comp_specs[s_label] = {
            "panel_a_n_events": r_pa_slp["n"],
            "panel_a_thermal_slope": r_pa_slp["params"]["cmp_x_tw"],
            "panel_a_warm_abc": r_pa_wabc["params"]["cmp"],
            "panel_a_warm_tstar": r_pa_wt["params"]["cmp"],
            "panel_b_n_pairs": r_pb_slp["n"],
            "panel_b_thermal_slope": r_pb_slp["params"]["t_warmest_mo_c"],
            "panel_b_warm_abc": r_pb_wabc["params"]["Intercept"],
            "panel_b_warm_tstar": r_pb_wt["params"]["Intercept"],
        }

    print(
        f"  [OK] Obs reuse (post 1-45d): {reuse_post['pct_unique_obs_reused_ge2']}% of unique obs reused "
        f"(mean {reuse_post['mean_events_per_unique_obs']} events/obs) | "
        f"Truncated-at-Next-Storm Panel B Warm ABC = {comp_specs['2_Truncated_At_Next_Storm']['panel_b_warm_abc']['coef']:+.4f} "
        f"(p={comp_specs['2_Truncated_At_Next_Storm']['panel_b_warm_abc']['p']:.2e}), "
        f"Exclusive No-Reuse Warm ABC = {comp_specs['3_Exclusive_NoObsReuse']['panel_b_warm_abc']['coef']:+.4f} "
        f"(p={comp_specs['3_Exclusive_NoObsReuse']['panel_b_warm_abc']['p']:.2e}), "
        f"45d Storm-Free Panel B Warm ABC = {comp_specs['4_Strict_45d_StormFree_Subset']['panel_b_warm_abc']['coef']:+.4f} "
        f"(p={comp_specs['4_Strict_45d_StormFree_Subset']['panel_b_warm_abc']['p']:.2e}) [{time.time()-t0:.1f}s]",
        flush=True,
    )

    return {
        "observation_reuse_audit": {
            "all_windows_m16_p45": reuse_all,
            "post_storm_1_45d": reuse_post,
            "lag_window_16_45d": reuse_lag,
            "pct_post_obs_removed_by_truncation": round(100.0 * (obs_post.height - obs_trunc.height) / max(obs_post.height, 1), 2),
        },
        "contamination_control_comparison": comp_specs,
        "truncated_pure_5day_trajectory_warm_abc": traj_trunc_rows,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# PART 4: Reservoir vs Natural Lake PSM + H2 Continuous Surface + BH-FDR
# ---------------------------------------------------------------------------

def run_part4_psm_h2_fdr(pb_pd: pd.DataFrame, yr_b_cols: list[str]) -> dict[str, Any]:
    print("\n[R1.3 Part 4] Artificial Reservoir PSM, H2 Continuous Surface & BH-FDR Correction...", flush=True)
    t0 = time.time()

    pb = pb_pd.copy()
    pb["log_area"] = np.log(np.clip(pb["Lake_area"].astype(float), 0.1, None))
    ctrl_b = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols

    # --- 4A. Lake-Level Propensity Score Matching (Reservoir Lake_type==2 vs Natural Lake_type==1) ---
    # Exclude Lake_type==3 (regulated natural lakes) so contrast is strictly artificial reservoirs vs natural lakes
    lk = (
        pb[pb["Lake_type"].isin([1, 2])]
        .drop_duplicates("Hylak_id")[[
            "Hylak_id", "Lake_type", "is_reservoir", "t_warmest_mo_c",
            "log_depth", "log_area", "log_res_time", "ws_crop_urb", "ws_nat_veg_frac", "koppen_major",
        ]]
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .copy()
        .reset_index(drop=True)
    )

    psm_covs = ["t_warmest_mo_c", "log_depth", "log_area", "log_res_time", "ws_crop_urb"]
    X_ps = sm.add_constant(lk[psm_covs].to_numpy(dtype=np.float64))
    y_ps = lk["is_reservoir"].to_numpy(dtype=np.float64)
    logit_fit = sm.Logit(y_ps, X_ps).fit(disp=False)
    ps = np.clip(logit_fit.predict(X_ps), 1e-6, 1.0 - 1e-6)
    lk["ps"] = ps
    lk["logit_ps"] = np.log(ps / (1.0 - ps))

    # 1:1 Optimal Nearest-Neighbor Matching without replacement (caliper = 0.20 SD of logit_ps)
    res_df = lk[lk["is_reservoir"] == 1].reset_index(drop=True)
    nat_df = lk[lk["is_reservoir"] == 0].reset_index(drop=True)
    caliper = 0.20 * float(lk["logit_ps"].std())

    cost = np.abs(res_df["logit_ps"].to_numpy()[:, None] - nat_df["logit_ps"].to_numpy()[None, :])
    BIG = 1e6
    cost_capped = np.where(cost <= caliper, cost, BIG)
    ri, ci = linear_sum_assignment(cost_capped)
    keep = cost[ri, ci] <= caliper
    matched_res_hids = res_df.loc[ri[keep], "Hylak_id"].to_numpy()
    matched_nat_hids = nat_df.loc[ci[keep], "Hylak_id"].to_numpy()

    def _smd_table(df_r: pd.DataFrame, df_n: pd.DataFrame) -> dict[str, float]:
        out = {}
        for c in psm_covs + ["ws_nat_veg_frac"]:
            mr, mn = float(df_r[c].mean()), float(df_n[c].mean())
            sp = math.sqrt(0.5 * (float(df_r[c].var(ddof=1)) + float(df_n[c].var(ddof=1))))
            out[c] = round((mr - mn) / max(sp, 1e-9), 4)
        return out

    smd_before = _smd_table(res_df, nat_df)
    smd_after = _smd_table(res_df.loc[ri[keep]], nat_df.loc[ci[keep]])

    matched_hids = set(matched_res_hids.tolist()) | set(matched_nat_hids.tolist())
    pb_psm = pb[pb["Hylak_id"].isin(matched_hids)].dropna(subset=["d_lag_delta_zsd_vis_star"] + ctrl_b).copy()

    def _eval_res_vs_nat(df_s: pd.DataFrame, label: str, n_boot: int = 1000) -> dict[str, Any]:
        dr = df_s[df_s["is_reservoir"] == 1.0]
        dn = df_s[df_s["is_reservoir"] == 0.0]
        # Joint TWFE regression with shared covariate/Year-FE slopes -> exact apples-to-apples Res vs Nat contrast!
        # Center non-year controls at pooled sample mean so Intercept = Natural effect at pooled mean covariates,
        # Intercept + beta_res = Reservoir effect at identical pooled mean covariates, beta_res = exact Diff (Res - Nat).
        C_raw = df_s[ctrl_b].to_numpy(dtype=np.float64).copy()
        # Center the 4 continuous pair diffs (d_log_p_ante14, d_log_p3d, d_sin_doy, d_cos_doy); keep dyr at 0 (same-year effect)
        C_raw[:, :4] -= C_raw[:, :4].mean(axis=0, keepdims=True)
        X_j = np.column_stack([np.ones(len(df_s)), df_s["is_reservoir"].to_numpy(dtype=np.float64), C_raw])
        yv = df_s["d_lag_delta_zsd_vis_star"].to_numpy(dtype=np.float64)
        r_j = ols_cluster_se(yv, X_j, df_s["Hylak_id"].to_numpy(), col_names=["Intercept_Natural", "is_reservoir_diff"] + ctrl_b)

        # Compute joint Reservoir effect = Intercept_Natural + is_reservoir_diff with exact clustered SE
        b_nat_hat = float(r_j["beta"][0])
        b_diff_hat = float(r_j["beta"][1])
        b_res_hat = b_nat_hat + b_diff_hat
        se_res_hat = float(math.sqrt(max(r_j["V"][0, 0] + r_j["V"][1, 1] + 2.0 * r_j["V"][0, 1], 1e-18)))
        t_res_hat = b_res_hat / se_res_hat
        p_res_hat = float(2.0 * stats.t.sf(abs(t_res_hat), df=r_j["df_t"]))
        res_joint_dict = {
            "coef": b_res_hat,
            "se": se_res_hat,
            "t": t_res_hat,
            "p": p_res_hat,
            "ci95": [b_res_hat - 1.96 * se_res_hat, b_res_hat + 1.96 * se_res_hat],
        }

        # Lake-block bootstrap (1,000 reps) on the JOINT model for exact Diff (Res - Nat) and Ratio (Res / Nat) CIs!
        rng = np.random.default_rng(SEED)
        codes, uniq = pd.factorize(df_s["Hylak_id"].to_numpy(), sort=True)
        G = len(uniq)
        p = X_j.shape[1]
        XtX_g = np.zeros((G, p, p), dtype=np.float64)
        Xty_g = np.zeros((G, p), dtype=np.float64)
        order = np.argsort(codes, kind="mergesort")
        co = codes[order]
        st = np.searchsorted(co, np.arange(G), side="left")
        en = np.searchsorted(co, np.arange(G), side="right")
        for g in range(G):
            ig = order[st[g] : en[g]]
            XtX_g[g] = X_j[ig].T @ X_j[ig]
            Xty_g[g] = X_j[ig].T @ yv[ig]

        reg = 1e-8 * np.eye(p)
        b_res = np.empty(n_boot)
        b_nat = np.empty(n_boot)
        b_diff = np.empty(n_boot)
        for b in range(n_boot):
            w = rng.multinomial(G, np.full(G, 1.0 / G)).astype(np.float64)
            beta_b = np.linalg.solve(np.tensordot(w, XtX_g, axes=(0, 0)) + reg, w @ Xty_g)
            b_nat[b] = beta_b[0]
            b_diff[b] = beta_b[1]
            b_res[b] = beta_b[0] + beta_b[1]

        ok_rat = b_nat < -0.005
        b_rat = b_res[ok_rat] / b_nat[ok_rat]
        return {
            "label": label,
            "n_reservoir_lakes": int(dr["Hylak_id"].nunique()),
            "n_reservoir_pairs": int(len(dr)),
            "n_natural_lakes": int(dn["Hylak_id"].nunique()),
            "n_natural_pairs": int(len(dn)),
            "raw_mean_reservoir": round(float(dr["d_lag_delta_zsd_vis_star"].mean()), 5),
            "raw_mean_natural": round(float(dn["d_lag_delta_zsd_vis_star"].mean()), 5),
            "reservoir_twfe": res_joint_dict,
            "natural_twfe": r_j["params"]["Intercept_Natural"],
            "interaction_diff_res_minus_nat": r_j["params"]["is_reservoir_diff"],
            "boot_diff_res_minus_nat_ci95": [round(float(np.percentile(b_diff, 2.5)), 5), round(float(np.percentile(b_diff, 97.5)), 5)],
            "boot_diff_p_two_sided": round(float(2.0 * min(np.mean(b_diff >= 0), np.mean(b_diff <= 0))), 4),
            "point_ratio_res_over_nat": round(b_res_hat / b_nat_hat, 4) if abs(b_nat_hat) > 1e-5 else None,
            "boot_ratio_valid_frac": round(float(ok_rat.mean()), 4),
            "boot_ratio_ci95": [round(float(np.percentile(b_rat, 2.5)), 3), round(float(np.percentile(b_rat, 97.5)), 3)] if len(b_rat) >= 50 else None,
        }

    psm_global = _eval_res_vs_nat(pb_psm, "PSM_Matched_Global")
    psm_warm = _eval_res_vs_nat(pb_psm[pb_psm["t_warmest_mo_c"] >= TW_STAR], "PSM_Matched_Warm_Tge14_75")
    # Also full unmatched sample with full continuous covariate controls
    pb_full_12 = pb[pb["Lake_type"].isin([1, 2])].dropna(subset=["d_lag_delta_zsd_vis_star"] + psm_covs + ctrl_b)
    r_full_ctrl = ols_cluster_se(
        pb_full_12["d_lag_delta_zsd_vis_star"].to_numpy(),
        np.column_stack([np.ones(len(pb_full_12)), pb_full_12["is_reservoir"].to_numpy(), pb_full_12[psm_covs + ctrl_b].to_numpy()]),
        pb_full_12["Hylak_id"].to_numpy(),
        col_names=["Intercept", "is_reservoir"] + psm_covs + ctrl_b,
    )
    unmatched_warm = _eval_res_vs_nat(pb_full_12[pb_full_12["t_warmest_mo_c"] >= TW_STAR], "Unmatched_Warm_Tge14_75_Benchmark")

    # --- 4B. H2 Continuous Depth x Residence Time Interaction Surface Test (Warm Regime & Global) ---
    def _test_h2_surface(df_s: pd.DataFrame, label: str) -> dict[str, Any]:
        s = df_s.dropna(subset=["d_lag_delta_zsd_vis_star", "log_depth", "log_res_time", "t_warmest_mo_c"] + ctrl_b).copy()
        ld = s["log_depth"].to_numpy(dtype=np.float64)
        lr = s["log_res_time"].to_numpy(dtype=np.float64)
        ld_c = ld - ld.mean()
        lr_c = lr - lr.mean()
        yv = s["d_lag_delta_zsd_vis_star"].to_numpy(dtype=np.float64)
        Cv = s[ctrl_b + ["t_warmest_mo_c"]].to_numpy(dtype=np.float64)
        cl = s["Hylak_id"].to_numpy()

        X0 = np.column_stack([np.ones(len(s)), Cv])
        X1 = np.column_stack([np.ones(len(s)), ld_c, lr_c, Cv])
        X2 = np.column_stack([np.ones(len(s)), ld_c, lr_c, ld_c * lr_c, Cv])
        X3 = np.column_stack([np.ones(len(s)), ld_c, lr_c, ld_c * lr_c, ld_c ** 2, lr_c ** 2, Cv])

        r0 = ols_cluster_se(yv, X0, cl)
        r1 = ols_cluster_se(yv, X1, cl, col_names=["Intercept", "log_depth", "log_res_time"] + ctrl_b + ["t_warmest_mo_c"])
        r2 = ols_cluster_se(yv, X2, cl, col_names=["Intercept", "log_depth", "log_res_time", "depth_x_restime"] + ctrl_b + ["t_warmest_mo_c"])
        r3 = ols_cluster_se(yv, X3, cl, col_names=["Intercept", "log_depth", "log_res_time", "depth_x_restime", "depth_sq", "restime_sq"] + ctrl_b + ["t_warmest_mo_c"])

        # Joint Wald test of quadratic+interaction terms (indices 3, 4, 5) vs linear (X1)
        b_q = r3["beta"][3:6]
        V_q = r3["V"][3:6, 3:6]
        W_quad = float(b_q @ np.linalg.pinv(V_q) @ b_q)
        p_wald_quad = float(stats.chi2.sf(W_quad, df=3))

        # Nested F-test (X2 vs X1 and X3 vs X1)
        F_inter = ((r1["rss"] - r2["rss"]) / 1.0) / (r2["rss"] / (r2["n"] - r2["k"]))
        p_F_inter = float(stats.f.sf(max(F_inter, 0.0), 1, r2["n"] - r2["k"]))
        F_quad = ((r1["rss"] - r3["rss"]) / 3.0) / (r3["rss"] / (r3["n"] - r3["k"]))
        p_F_quad = float(stats.f.sf(max(F_quad, 0.0), 3, r3["n"] - r3["k"]))

        return {
            "label": label,
            "n_pairs": r1["n"],
            "n_lakes": int(s["Hylak_id"].nunique()),
            "aic_no_morph": round(r0["aic"], 2),
            "aic_linear_add": round(r1["aic"], 2),
            "aic_bilinear_inter": round(r2["aic"], 2),
            "aic_quadratic_surface": round(r3["aic"], 2),
            "bic_linear_add": round(r1["bic"], 2),
            "bic_bilinear_inter": round(r2["bic"], 2),
            "bic_quadratic_surface": round(r3["bic"], 2),
            "linear_log_depth": r1["params"]["log_depth"],
            "linear_log_res_time": r1["params"]["log_res_time"],
            "bilinear_interaction_term": r2["params"]["depth_x_restime"],
            "F_test_inter_vs_linear_p": p_F_inter,
            "quad_surface_terms": {
                "depth_x_restime": r3["params"]["depth_x_restime"],
                "depth_sq": r3["params"]["depth_sq"],
                "restime_sq": r3["params"]["restime_sq"],
            },
            "joint_wald_3df_surface_vs_linear": {"chi2": round(W_quad, 4), "p": p_wald_quad},
            "F_test_quad_vs_linear_p": p_F_quad,
        }

    h2_warm = _test_h2_surface(pb[pb["t_warmest_mo_c"] >= TW_STAR], "Warm_Regime_Tge14_75")
    h2_global = _test_h2_surface(pb, "Global_All")

    # --- 4C. Benjamini-Hochberg FDR Correction Across Stage 3B Hypotheses ---
    s3b = json.loads((OUTPUTS / "stage3b_formal_stats.json").read_text())
    # Family 1: 16 Regime strata (Module 2 primary TWFE vis lag)
    reg_dict = s3b["module2_causal_twfe_did"]["regime_primary_twfe"]
    reg_names = list(reg_dict.keys())
    reg_pvals = [float(reg_dict[k]["vis"]["lag_primary_twfe"]["effect"]["p"]) for k in reg_names]
    reg_qvals = bh_fdr(reg_pvals)
    fdr_regimes = [
        {"stratum": nm, "coef": reg_dict[nm]["vis"]["lag_primary_twfe"]["effect"]["coef"], "p_raw": p, "q_bh_fdr": float(q), "sig_fdr_05": bool(q < 0.05)}
        for nm, p, q in zip(reg_names, reg_pvals, reg_qvals)
    ]

    # Family 2: 8 Continuous moderators (Module 2 continuous interactions vis lag_slope)
    mod_dict = s3b["module2_causal_twfe_did"]["continuous_interactions_twfe"]["primary_twfe"]
    mod_names = list(mod_dict.keys())
    mod_pvals = [float(mod_dict[k]["vis"]["lag_slope"]["p"]) for k in mod_names]
    mod_qvals = bh_fdr(mod_pvals)
    fdr_mods = [
        {"moderator": nm, "slope": mod_dict[nm]["vis"]["lag_slope"]["coef"], "p_raw": p, "q_bh_fdr": float(q), "sig_fdr_05": bool(q < 0.05)}
        for nm, p, q in zip(mod_names, mod_pvals, mod_qvals)
    ]

    # Family 3: 9 H2 2D Depth x Residence Time cells (Module 3 H2 phase space Warm_TgeTstar vis lag)
    h2_cells = s3b["module3_thresholds_h2_reservoir"]["h2_2d_phase_space"]["Warm_TgeTstar"]
    h2_names = list(h2_cells.keys())
    h2_pvals = [float(h2_cells[k]["vis_lag_twfe"]["effect"]["p"]) for k in h2_names]
    h2_qvals = bh_fdr(h2_pvals)
    fdr_h2 = [
        {"cell": nm, "coef": h2_cells[nm]["vis_lag_twfe"]["effect"]["coef"], "p_raw": p, "q_bh_fdr": float(q), "sig_fdr_05": bool(q < 0.05)}
        for nm, p, q in zip(h2_names, h2_pvals, h2_qvals)
    ]

    print(
        f"  [OK] PSM Reservoir vs Natural ({len(matched_res_hids)} matched pairs, max |SMD| after={max(abs(v) for v in smd_after.values()):.3f}): "
        f"PSM Global diff={psm_global['interaction_diff_res_minus_nat']['coef']:+.4f} (p={psm_global['interaction_diff_res_minus_nat']['p']:.4f}), "
        f"PSM Warm diff={psm_warm['interaction_diff_res_minus_nat']['coef']:+.4f} (p={psm_warm['interaction_diff_res_minus_nat']['p']:.4f}, "
        f"ratio={psm_warm['point_ratio_res_over_nat']}, boot CI={psm_warm['boot_ratio_ci95']})",
        flush=True,
    )
    print(
        f"  [OK] H2 Continuous Surface (Warm): depth*res_time coef={h2_warm['bilinear_interaction_term']['coef']:+.5f} "
        f"(p={h2_warm['bilinear_interaction_term']['p']:.4f}), quad surface 3df Wald p={h2_warm['joint_wald_3df_surface_vs_linear']['p']:.4f} | "
        f"BH-FDR sig: {sum(r['sig_fdr_05'] for r in fdr_regimes)}/{len(fdr_regimes)} regimes, "
        f"{sum(r['sig_fdr_05'] for r in fdr_mods)}/{len(fdr_mods)} moderators, "
        f"{sum(r['sig_fdr_05'] for r in fdr_h2)}/{len(fdr_h2)} H2 cells [{time.time()-t0:.1f}s]",
        flush=True,
    )

    return {
        "reservoir_psm_analysis": {
            "n_reservoirs_available": int(len(res_df)),
            "n_natural_available": int(len(nat_df)),
            "n_matched_lake_pairs_1to1": int(len(matched_res_hids)),
            "caliper_logit_ps": round(caliper, 4),
            "smd_before_psm": smd_before,
            "smd_after_psm": smd_after,
            "psm_global": psm_global,
            "psm_warm_tge14_75": psm_warm,
            "unmatched_warm_benchmark": unmatched_warm,
            "full_sample_covariate_adjusted_is_reservoir": r_full_ctrl["params"]["is_reservoir"],
        },
        "h2_continuous_morphometric_surface": {
            "warm_regime": h2_warm,
            "global_all": h2_global,
        },
        "bh_fdr_multiplicity_correction": {
            "family1_16_regime_strata": fdr_regimes,
            "family2_8_continuous_moderators": fdr_mods,
            "family3_9_h2_phase_space_cells": fdr_h2,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    t0 = time.time()
    cache = ensure_stage3b_enriched_cache()
    meta = json.loads(cache["meta"].read_text())
    yr_a_cols = meta["yr_a_cols"]
    yr_b_cols = meta["yr_b_cols"]

    pa_pd = pl.read_parquet(cache["pa"]).to_pandas()
    pb_pd = pl.read_parquet(cache["pb"]).to_pandas()

    p1 = run_part1_nearyear_and_detrending(pa_pd, pb_pd, cache["opt_vis"], cache["obs"], yr_a_cols, yr_b_cols)
    p2 = run_part2_drought_and_additive_interaction(pa_pd, pb_pd, cache["opt_vis"], yr_a_cols, yr_b_cols)
    p3 = run_part3_storm_truncation_and_obs_reuse(pa_pd, pb_pd, cache["obs"], yr_a_cols, yr_b_cols)
    p4 = run_part4_psm_h2_fdr(pb_pd, yr_b_cols)

    save_json(OUT_R1 / "r1_3_causal_stats.json", {
        "module": "R1.3",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": get_git_commit(),
        "part1_nearyear_and_detrending": p1,
        "part2_drought_and_additive_interaction": p2,
        "part3_storm_truncation_and_obs_reuse": p3,
        "part4_psm_h2_fdr": p4,
        "total_elapsed_sec": round(time.time() - t0, 2),
    })
    print(f"\n[R1.3 DONE] Completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
