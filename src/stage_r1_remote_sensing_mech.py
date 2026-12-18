#!/usr/bin/env python3
"""
Module R1.4: Remote-Sensing Event-Level Dynamic Anomaly Error / Bias Audit,
Fair Head-to-Head GLORIA Pure-Water-Core Model Comparison (n=89 / 36 lakes),
and Same-Lake Same-Storm Co-Located Biochemical Verification (Secchi + Chl-a + TSS).

Outputs:
  - outputs/review_rectification/r1_4_rs_mech_stats.json
"""
from __future__ import annotations

import gc
import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from stage_r1_common import (
    DATA_PROC,
    OUT_R1,
    ensure_stage3b_enriched_cache,
    get_git_commit,
    ols_cluster_se,
    save_json,
    within_lake_fe_ols_clustered,
)

TW_STAR = 14.749
BOOT_SEED = 20261221


def _err_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    yt, yp = y_true[ok], y_pred[ok]
    n = int(len(yt))
    if n < 5:
        return {"n": n}
    diff = yp - yt
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    mae = float(np.mean(np.abs(diff)))
    bias = float(np.mean(diff))
    r, p_r = stats.pearsonr(yt, yp)
    rho, p_rho = stats.spearmanr(yt, yp)
    slp, icpt, _, _, _ = stats.linregress(yt, yp)
    # R2 relative to y_true variance
    r2 = float(1.0 - np.sum(diff ** 2) / max(float(np.sum((yt - yt.mean()) ** 2)), 1e-12))
    return {
        "n": n,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "bias_sat_minus_insitu": round(bias, 4),
        "pearson_r": round(float(r), 4),
        "pearson_p": float(p_r),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(p_rho),
        "ols_slope_sat_on_insitu": round(float(slp), 4),
        "r2": round(r2, 4),
    }


def _classify_owt(df: pd.DataFrame) -> pd.Series:
    """
    Physical optical water type (OWT) classification based on visible MODIS
    reflectance features (R_red, R_green, R_blue, green_red_ratio, green_peak_height):
      - OWT1_Clear_BlueGreen: low R_red (<0.025) & high clarity / blue-green dominated
      - OWT2_Dark_CDOM_LowRefl: very low total reflectance (R_red+R_green+R_blue < 0.045) & R_blue < 0.015
      - OWT3_Algal_GreenPeak: moderate-high green_peak_height (>= median among non-clear) & green_red_ratio >= 1.15
      - OWT4_Turbid_Sediment_Red: elevated R_red (>= 0.035) & green_red_ratio < 1.15
    """
    tot_vis = df["R_red"] + df["R_green"] + df["R_blue"]
    gph_med = float(df["green_peak_height"].median())
    owt = np.full(len(df), "OWT3_Algal_GreenDominated", dtype=object)
    # Turbid / sediment-rich red
    m_turb = (df["R_red"] >= 0.035) & (df["green_red_ratio"] < 1.15)
    # Clear blue-green
    m_clear = (df["R_red"] < 0.022) & (df["red_blue_ratio"] < 1.15) & (tot_vis >= 0.045)
    # Dark / CDOM-rich low reflectance
    m_dark = (tot_vis < 0.045) & (df["R_blue"] < 0.015)
    # Apply in priority order
    owt[m_clear] = "OWT1_Clear_BlueGreen"
    owt[m_dark] = "OWT2_Dark_CDOM_LowRefl"
    owt[m_turb] = "OWT4_Turbid_Sediment_Red"
    # Remaining: split moderate algal vs moderate mixed
    m_rem = ~(m_clear | m_dark | m_turb)
    owt[m_rem & (df["green_peak_height"] >= gph_med)] = "OWT3_Algal_GreenPeak"
    owt[m_rem & (df["green_peak_height"] < gph_med)] = "OWT5_Moderate_Mixed"
    return pd.Series(owt, index=df.index)


# ---------------------------------------------------------------------------
# PART 1: Matchup-Level & Event-Level Anomaly Error/Bias + Fair GLORIA (n=89)
# ---------------------------------------------------------------------------

def run_part1_rs_anomaly_error_and_gloria(
    pa_pd: pd.DataFrame, yr_a_cols: list[str]
) -> dict[str, Any]:
    print("\n[R1.4 Part 1] Auditing Event-Level RS Anomaly Errors, OWT/Climate Bias & Fair GLORIA (n=89)...", flush=True)
    t0 = time.time()

    # 1A. Matchup-level within-lake deseasonalized anomaly errors on 26,498 AquaSat OOF pairs
    oof = pl.read_parquet(DATA_PROC / "stage5_aquasat_oof_vis.parquet").with_columns(
        pl.col("obs_date").cast(pl.Date),
        pl.col("obs_date").cast(pl.Date).dt.month().alias("month"),
    )
    opt_raw = (
        pl.read_parquet(DATA_PROC / "stage1_global_optical_clarity.parquet")
        .select(["Hylak_id", "obs_date", "R_red", "R_green", "R_blue", "red_blue_ratio", "green_red_ratio", "green_peak_height"])
        .unique(subset=["Hylak_id", "obs_date"])
    )
    lakes_meta = pl.read_parquet(DATA_PROC / "stage1_global_lakes.parquet").select([
        "Hylak_id", "koppen_major", "t_warmest_mo_c", "Lake_type", "Depth_avg"
    ])

    m_df = (
        oof.join(opt_raw, on=["Hylak_id", "obs_date"], how="left")
        .join(lakes_meta, on="Hylak_id", how="left")
        .to_pandas()
    )

    # Compute lake-month deseasonalized relative anomaly Delta Z_SD* identically for in-situ, vis OOF, and sat
    for col, out_col in [
        ("secchi_m", "dz_insitu"),
        ("zsd_vis_m", "dz_vis_oof"),
        ("zsd_sat_m", "dz_sat"),
    ]:
        lm_mu = m_df.groupby(["Hylak_id", "month"])[col].transform("mean")
        lm_n = m_df.groupby(["Hylak_id", "month"])[col].transform("count")
        lk_mu = m_df.groupby("Hylak_id")[col].transform("mean")
        mu_use = np.where(lm_n >= 5, lm_mu, lk_mu)
        m_df[out_col] = (m_df[col] - mu_use) / np.maximum(mu_use, 1e-6)
        m_df[f"log_{out_col}"] = np.log(np.maximum(m_df[col], 1e-4) / np.maximum(mu_use, 1e-4))

    m_df["lake_mean_secchi"] = m_df.groupby("Hylak_id")["secchi_m"].transform("mean")
    m_df["turbidity_class"] = pd.cut(
        m_df["lake_mean_secchi"],
        bins=[0.0, 1.0, 2.5, 100.0],
        labels=["Turbid_lt1m", "Mesotrophic_1_2.5m", "Clear_ge2.5m"],
    ).astype(str)
    m_df["owt"] = _classify_owt(m_df)
    m_df["thermal_regime"] = np.where(m_df["t_warmest_mo_c"] >= TW_STAR, "Warm_Tge14_75", "Cold_Tlt14_75")
    m_df["koppen_group"] = np.where(m_df["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]), "Warm_ABC", "Boreal_Polar_DE")

    matchup_anom_audit = {
        "overall_26498_vis_oof_vs_insitu": _err_metrics(m_df["dz_insitu"].to_numpy(), m_df["dz_vis_oof"].to_numpy()),
        "overall_26498_sat_vs_insitu": _err_metrics(m_df["dz_insitu"].to_numpy(), m_df["dz_sat"].to_numpy()),
        "overall_26498_log_anom_vis_vs_insitu": _err_metrics(m_df["log_dz_insitu"].to_numpy(), m_df["log_dz_vis_oof"].to_numpy()),
        "by_thermal_regime": {
            k: _err_metrics(g["dz_insitu"].to_numpy(), g["dz_vis_oof"].to_numpy())
            for k, g in m_df.groupby("thermal_regime")
        },
        "by_koppen_group": {
            k: _err_metrics(g["dz_insitu"].to_numpy(), g["dz_vis_oof"].to_numpy())
            for k, g in m_df.groupby("koppen_group")
        },
        "by_turbidity_class": {
            k: _err_metrics(g["dz_insitu"].to_numpy(), g["dz_vis_oof"].to_numpy())
            for k, g in m_df.groupby("turbidity_class")
        },
        "by_optical_water_type": {
            k: _err_metrics(g["dz_insitu"].to_numpy(), g["dz_vis_oof"].to_numpy())
            for k, g in m_df.groupby("owt")
        },
    }

    # 1B. Exact Same-Storm Overlap Event-Level Anomaly Error & Differential Bias (147 lakes, 2002-2018)
    s0_met = (
        pl.scan_parquet(DATA_PROC / "stage0_lake_met_clarity.parquet")
        .filter(pl.col("delta_zsd_star").is_not_null() & (pl.col("year") >= 2002))
        .select(["Hylak_id", "date", "secchi_m", "delta_zsd_star"])
        .collect()
        .with_columns((pl.col("date") - pl.date(2002, 1, 1)).dt.total_days().cast(pl.Int32).alias("obs_idx"))
        .sort(["Hylak_id", "obs_idx"])
    )
    sh = s0_met["Hylak_id"].to_numpy()
    si = s0_met["obs_idx"].to_numpy()
    sdz = s0_met["delta_zsd_star"].to_numpy().astype(np.float64)
    su, ssp, scnt = np.unique(sh, return_index=True, return_counts=True)
    s0_map = {int(h): (si[sp : sp + c], np.concatenate(([0.0], np.cumsum(sdz[sp : sp + c])))) for h, sp, c in zip(su, ssp, scnt)}
    s0_lake_secchi = s0_met.group_by("Hylak_id").agg(pl.col("secchi_m").mean().alias("insitu_mean_secchi_m")).to_pandas()

    # Lake-dominant OWT from global optical table for overlap lakes
    ov_lakes = sorted(list(set(pa_pd["Hylak_id"].unique()) & set(su.tolist())))
    opt_ov = (
        pl.read_parquet(DATA_PROC / "stage1_global_optical_clarity.parquet")
        .filter(pl.col("Hylak_id").is_in(ov_lakes))
        .group_by("Hylak_id")
        .agg([
            pl.col("R_red").median(),
            pl.col("R_green").median(),
            pl.col("R_blue").median(),
            pl.col("red_blue_ratio").median(),
            pl.col("green_red_ratio").median(),
            pl.col("green_peak_height").median(),
        ])
        .to_pandas()
    )
    opt_ov["lake_owt"] = _classify_owt(opt_ov)

    ov_pa = pa_pd[pa_pd["Hylak_id"].isin(ov_lakes) & (pa_pd["year"] <= 2018)].copy().reset_index(drop=True)
    ins_lag = np.full(len(ov_pa), np.nan, dtype=np.float64)
    ins_shk = np.full(len(ov_pa), np.nan, dtype=np.float64)
    e_hids = ov_pa["Hylak_id"].to_numpy()
    e_idxs = ov_pa["storm_end_idx"].to_numpy()
    for i in range(len(ov_pa)):
        tup = s0_map.get(int(e_hids[i]))
        if tup is None:
            continue
        oi, cs = tup
        # Lag [16, 45]
        lo = int(np.searchsorted(oi, e_idxs[i] + 16, side="left"))
        hi = int(np.searchsorted(oi, e_idxs[i] + 45, side="right"))
        if hi > lo:
            ins_lag[i] = float((cs[hi] - cs[lo]) / (hi - lo))
        # Shock [1, 15]
        lo_s = int(np.searchsorted(oi, e_idxs[i] + 1, side="left"))
        hi_s = int(np.searchsorted(oi, e_idxs[i] + 15, side="right"))
        if hi_s > lo_s:
            ins_shk[i] = float((cs[hi_s] - cs[lo_s]) / (hi_s - lo_s))

    ov_pa["insitu_lag_anom"] = ins_lag
    ov_pa["insitu_shock_anom"] = ins_shk
    ov_pa = ov_pa.merge(s0_lake_secchi, on="Hylak_id", how="left").merge(opt_ov[["Hylak_id", "lake_owt"]], on="Hylak_id", how="left")
    ov_pa["turbidity_class"] = pd.cut(
        ov_pa["insitu_mean_secchi_m"],
        bins=[0.0, 1.0, 2.5, 100.0],
        labels=["Turbid_lt1m", "Mesotrophic_1_2.5m", "Clear_ge2.5m"],
    ).astype(str)
    ov_pa["thermal_regime"] = np.where(ov_pa["t_warmest_mo_c"] >= TW_STAR, "Warm_Tge14_75", "Cold_Tlt14_75")
    ov_pa["cmp"] = ov_pa["is_compound_baseline"].astype(np.float64)

    ev_both = ov_pa.dropna(subset=["insitu_lag_anom", "lag_vis_clarity_anom_mean"]).copy()
    ev_both["err_vis_minus_insitu"] = ev_both["lag_vis_clarity_anom_mean"] - ev_both["insitu_lag_anom"]
    ev_both["err_sat_minus_insitu"] = ev_both["lag_clarity_anom_mean"] - ev_both["insitu_lag_anom"]

    # Test differential bias (Does MODIS error differ between Compound vs Isolated storms?!)
    def _safe_diff_bias(df_s: pd.DataFrame) -> dict[str, Any]:
        if len(df_s) < 30 or df_s["Hylak_id"].nunique() < 3:
            return {"n_events": int(len(df_s)), "n_lakes": int(df_s["Hylak_id"].nunique()), "note": "insufficient_sample"}
        c_ok = [c for c in ["log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_a_cols if c in df_s.columns and df_s[c].std() > 1e-10]
        r = within_lake_fe_ols_clustered(df_s, "err_vis_minus_insitu", ["cmp"] + c_ok)
        return {**r["params"]["cmp"], "n_events": r["n"], "n_lakes": r["n_lakes"]}

    ctrl_ov = [c for c in ["log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_a_cols if c in ev_both.columns and ev_both[c].std() > 1e-10]
    diff_bias_all = within_lake_fe_ols_clustered(ev_both, "err_vis_minus_insitu", ["cmp"] + ctrl_ov)
    diff_bias_warm = _safe_diff_bias(ev_both[ev_both["t_warmest_mo_c"] >= TW_STAR])
    diff_bias_cold = _safe_diff_bias(ev_both[ev_both["t_warmest_mo_c"] < TW_STAR])
    diff_bias_koppen_abc = _safe_diff_bias(ev_both[ev_both["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])])
    diff_bias_koppen_d = _safe_diff_bias(ev_both[ev_both["koppen_major"] == "D_Continental"])
    tw_med_ov = float(ev_both["t_warmest_mo_c"].median())
    diff_bias_warmer_half = _safe_diff_bias(ev_both[ev_both["t_warmest_mo_c"] >= tw_med_ov])
    diff_bias_cooler_half = _safe_diff_bias(ev_both[ev_both["t_warmest_mo_c"] < tw_med_ov])

    # Check if OWT modulates compound lag error (err ~ cmp + cmp*OWT)
    ev_both["cmp_x_turbid"] = ev_both["cmp"] * (ev_both["turbidity_class"] == "Turbid_lt1m").astype(float)
    ev_both["cmp_x_clear"] = ev_both["cmp"] * (ev_both["turbidity_class"] == "Clear_ge2.5m").astype(float)
    diff_bias_turb_int = within_lake_fe_ols_clustered(ev_both, "err_vis_minus_insitu", ["cmp", "cmp_x_turbid", "cmp_x_clear"] + ctrl_ov)

    event_level_audit = {
        "n_overlap_events_both_lag": int(len(ev_both)),
        "n_overlap_lakes": int(ev_both["Hylak_id"].nunique()),
        "n_compound_events": int(ev_both["is_compound_baseline"].sum()),
        "lag_vis_vs_insitu_overall": _err_metrics(ev_both["insitu_lag_anom"].to_numpy(), ev_both["lag_vis_clarity_anom_mean"].to_numpy()),
        "lag_sat_vs_insitu_overall": _err_metrics(ev_both["insitu_lag_anom"].to_numpy(), ev_both["lag_clarity_anom_mean"].to_numpy()),
        "lag_vis_by_storm_type": {
            "Compound": _err_metrics(ev_both.loc[ev_both["cmp"] == 1, "insitu_lag_anom"].to_numpy(), ev_both.loc[ev_both["cmp"] == 1, "lag_vis_clarity_anom_mean"].to_numpy()),
            "Isolated": _err_metrics(ev_both.loc[ev_both["cmp"] == 0, "insitu_lag_anom"].to_numpy(), ev_both.loc[ev_both["cmp"] == 0, "lag_vis_clarity_anom_mean"].to_numpy()),
        },
        "lag_vis_by_koppen": {
            k: _err_metrics(g["insitu_lag_anom"].to_numpy(), g["lag_vis_clarity_anom_mean"].to_numpy())
            for k, g in ev_both.groupby("koppen_major")
        },
        "lag_vis_by_turbidity_class": {
            k: _err_metrics(g["insitu_lag_anom"].to_numpy(), g["lag_vis_clarity_anom_mean"].to_numpy())
            for k, g in ev_both.groupby("turbidity_class")
        },
        "lag_vis_by_lake_owt": {
            k: _err_metrics(g["insitu_lag_anom"].to_numpy(), g["lag_vis_clarity_anom_mean"].to_numpy())
            for k, g in ev_both.groupby("lake_owt")
        },
        "differential_bias_cmp_minus_iso_twfe": {
            "Overall_147_Lakes": diff_bias_all["params"]["cmp"],
            "Warm_Tge14_75": diff_bias_warm,
            "Cold_Tlt14_75": diff_bias_cold,
            "Koppen_Warm_ABC": diff_bias_koppen_abc,
            "Koppen_D_Continental": diff_bias_koppen_d,
            "Warmer_Half_NA_ge_median_Tw": diff_bias_warmer_half,
            "Cooler_Half_NA_lt_median_Tw": diff_bias_cooler_half,
            "Turbidity_Interaction_cmp_x_turbid": diff_bias_turb_int["params"]["cmp_x_turbid"],
            "Turbidity_Interaction_cmp_x_clear": diff_bias_turb_int["params"]["cmp_x_clear"],
        },
    }

    # 1C. Fair Head-to-Head GLORIA Pure-Water-Core Model Comparison (exact same n=89 / 36 lakes!)
    import stage3b_formal_modeling as s3b

    matchups = pl.read_parquet(DATA_PROC / "stage1_calibration_matchups.parquet").with_columns(pl.col("obs_date").cast(pl.Date))
    opt_u = (
        pl.read_parquet(DATA_PROC / "stage1_global_optical_clarity.parquet")
        .select(["Hylak_id", "obs_date", "R_red", "R_green", "R_blue", "R_nir", "red_blue_ratio", "green_red_ratio", "green_peak_height", "nd_nir_red"])
        .unique(subset=["Hylak_id", "obs_date"])
    )
    joined = matchups.join(opt_u, on=["Hylak_id", "obs_date"], how="inner").to_pandas()
    aq = joined[joined["dataset"] == "AquaSat_OOF_CV"].copy().reset_index(drop=True)
    gl = joined[joined["dataset"] == "GLORIA_non_NA"].copy().reset_index(drop=True)

    # Fit Visible Ridge & Sign-Constrained 6-Feature on AquaSat, predict on exact same n=89 GLORIA rows
    y_aq = np.log(aq["secchi_m"].to_numpy(dtype=np.float64))
    y_gl = np.log(gl["secchi_m"].to_numpy(dtype=np.float64))
    p_vis = s3b.fit_ridge_std(s3b.build_vis_rich_features(aq), y_aq, 15.0)
    y_gl_vis = s3b.predict_linear(s3b.build_vis_rich_features(gl), p_vis)

    lb6 = np.array([-np.inf, -np.inf, 0.0, -np.inf, 0.0, -np.inf])
    ub6 = np.array([0.0, 0.0, np.inf, 0.0, np.inf, 0.0])
    p_s6 = s3b.fit_sign_constrained_ridge(s3b.build_vis_linear6_features(aq), y_aq, 15.0, lb6, ub6)
    y_gl_s6 = s3b.predict_linear(s3b.build_vis_linear6_features(gl), p_s6)

    y_gl_sat = np.log(gl["zsd_sat_m"].to_numpy(dtype=np.float64))

    # Paired lake-block bootstrap (1,000 reps) comparing Visible vs Full-Band on exact same 89 GLORIA pairs
    rng = np.random.default_rng(BOOT_SEED)
    u_gl_lakes = gl["Hylak_id"].unique()
    n_gl_lk = len(u_gl_lakes)
    lk_to_idx = {h: np.flatnonzero(gl["Hylak_id"].to_numpy() == h) for h in u_gl_lakes}
    b_dr2, b_drmse = [], []
    for _ in range(1000):
        samp_lk = rng.choice(u_gl_lakes, size=n_gl_lk, replace=True)
        idx = np.concatenate([lk_to_idx[h] for h in samp_lk])
        yt = y_gl[idx]
        tss = float(np.sum((yt - yt.mean()) ** 2))
        if tss < 1e-9:
            continue
        r2_v = 1.0 - float(np.sum((yt - y_gl_vis[idx]) ** 2)) / tss
        r2_s = 1.0 - float(np.sum((yt - y_gl_sat[idx]) ** 2)) / tss
        rmse_v = float(np.sqrt(np.mean((yt - y_gl_vis[idx]) ** 2)))
        rmse_s = float(np.sqrt(np.mean((yt - y_gl_sat[idx]) ** 2)))
        b_dr2.append(r2_v - r2_s)
        b_drmse.append(rmse_v - rmse_s)

    gloria_fair = {
        "n_pairs": int(len(gl)),
        "n_lakes": int(gl["Hylak_id"].nunique()),
        "continents": gl["hl_continent"].value_counts().to_dict(),
        "visible_ridge_zero_nir": _err_metrics(y_gl, y_gl_vis),
        "sign_constrained_6feat_visible": _err_metrics(y_gl, y_gl_s6),
        "fullband_with_nir": _err_metrics(y_gl, y_gl_sat),
        "paired_lake_bootstrap_vis_minus_fullband": {
            "delta_r2_log_point": round(_err_metrics(y_gl, y_gl_vis)["r2"] - _err_metrics(y_gl, y_gl_sat)["r2"], 4),
            "delta_r2_log_boot_ci95": [round(float(np.percentile(b_dr2, 2.5)), 4), round(float(np.percentile(b_dr2, 97.5)), 4)],
            "delta_rmse_log_point": round(_err_metrics(y_gl, y_gl_vis)["rmse"] - _err_metrics(y_gl, y_gl_sat)["rmse"], 4),
            "delta_rmse_log_boot_ci95": [round(float(np.percentile(b_drmse, 2.5)), 4), round(float(np.percentile(b_drmse, 97.5)), 4)],
        },
        "note": "Exact same n=89 non-North-American GLORIA pure-water-core matchups (36 lakes) evaluated for all 3 models; eliminates the apples-to-oranges comparison against the 338-pair Stage 1 table.",
    }

    print(
        f"  [OK] Event-level lag anomaly (n={len(ev_both):,}, {ev_both['Hylak_id'].nunique()} lakes): "
        f"RMSE={event_level_audit['lag_vis_vs_insitu_overall']['rmse']}, MAE={event_level_audit['lag_vis_vs_insitu_overall']['mae']}, "
        f"Bias={event_level_audit['lag_vis_vs_insitu_overall']['bias_sat_minus_insitu']:+.4f}, r={event_level_audit['lag_vis_vs_insitu_overall']['pearson_r']} | "
        f"Differential Cmp-Iso Bias TWFE = {diff_bias_all['params']['cmp']['coef']:+.4f} (p={diff_bias_all['params']['cmp']['p']:.4f}), "
        f"Warm={diff_bias_warm.get('coef', 0.0):+.4f} (p={diff_bias_warm.get('p', 1.0):.4f})",
        flush=True,
    )
    print(
        f"  [OK] Fair GLORIA (n=89, 36 lakes): Vis R2={gloria_fair['visible_ridge_zero_nir']['r2']} (RMSE={gloria_fair['visible_ridge_zero_nir']['rmse']}) "
        f"vs Full-Band R2={gloria_fair['fullband_with_nir']['r2']} (RMSE={gloria_fair['fullband_with_nir']['rmse']}) "
        f"[delta_R2 CI={gloria_fair['paired_lake_bootstrap_vis_minus_fullband']['delta_r2_log_boot_ci95']}] [{time.time()-t0:.1f}s]",
        flush=True,
    )

    return {
        "aquasat_matchup_anomaly_audit_26498": matchup_anom_audit,
        "same_storm_overlap_event_audit_147_lakes": event_level_audit,
        "fair_gloria_pure_water_core_89": gloria_fair,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# PART 2: Same-Lake, Same-Storm Co-Located Biochemical Verification
#         (Secchi + Chl-a AND Secchi + Chl-a + TSS Intersection in AquaSat)
# ---------------------------------------------------------------------------

def run_part2_colocated_biochem_mechanism() -> dict[str, Any]:
    print("\n[R1.4 Part 2] Same-Lake, Same-Storm Co-Located Secchi + Chl-a (+ TSS) Mechanism Verification...", flush=True)
    t0 = time.time()

    s0_met = pl.read_parquet(DATA_PROC / "stage0_lake_met_clarity.parquet")
    ct_df = pl.read_parquet(DATA_PROC / "stage1_insitu_chl_tss.parquet")

    # Join daily meteorology/Secchi with daily Chl-a & TSS on exact (Hylak_id, date)!
    # Keep lake-month deseasonalized Secchi (delta_zsd_star, log_zsd_anom), log_chla_anom, log_tss_anom, log_chla_to_tss_anom
    merged = (
        s0_met.join(
            ct_df.select(["Hylak_id", "date", "chl_a_ugl", "tss_mgl", "log_chla_anom", "log_tss_anom", "log_chla_to_tss_anom"]),
            on=["Hylak_id", "date"],
            how="left",
        )
        .sort(["Hylak_id", "date"])
    )

    # Extract exact Stage 0 baseline storm events (Rain P90, HW >= 5d in 14d, declustered >= 21d)
    # and aggregate Pre [-14, -1], Shock [1, 15], Lag [16, 45] ONLY for co-located observations & events!
    ev_rows: list[dict[str, Any]] = []
    sameday_obs_rows: list[dict[str, Any]] = []

    for h_tup, g in merged.group_by("Hylak_id", maintain_order=False):
        hid = int(h_tup[0])
        g = g.sort("date")
        years = g["year"].to_numpy()
        months = g["month"].to_numpy()
        doys = g["doy"].to_numpy()
        tmax = g["tmax_c"].to_numpy().astype(np.float64)
        precip = np.clip(g["precip_mm"].to_numpy().astype(np.float64), 0.0, None)
        dz = g["delta_zsd_star"].to_numpy().astype(np.float64)
        l_zsd = g["log_zsd_anom"].to_numpy().astype(np.float64)
        l_chl = g["log_chla_anom"].to_numpy().astype(np.float64)
        l_tss = g["log_tss_anom"].to_numpy().astype(np.float64)
        l_rat = g["log_chla_to_tss_anom"].to_numpy().astype(np.float64)
        n = len(years)
        if n < 200:
            continue

        p3d = precip.copy()
        p3d[1:] += np.where(years[1:] == years[:-1], precip[:-1], 0.0)
        p3d[2:] += np.where(years[2:] == years[:-2], precip[:-2], 0.0)

        ws = (months >= 5) & (months <= 10)
        p_ws = p3d[ws & np.isfinite(p3d)]
        if len(p_ws) < 30:
            continue
        q90 = float(np.quantile(p_ws, 0.90))
        if q90 <= 0:
            continue

        t90_doy = np.full(367, np.nan)
        for d in range(120, 310):
            m_d = np.abs(doys - d) <= 7
            v = tmax[m_d & np.isfinite(tmax)]
            if len(v) >= 20:
                t90_doy[d] = float(np.quantile(v, 0.90))
        is_hot = np.zeros(n, dtype=np.int32)
        vd = (doys >= 120) & (doys < 310)
        is_hot[vd] = (tmax[vd] >= t90_doy[doys[vd]]).astype(np.int32)
        cs_p = np.concatenate(([0.0], np.cumsum(precip)))

        cand = np.where(ws & (p3d >= q90))[0]
        if len(cand) == 0:
            continue
        order = cand[np.argsort(-p3d[cand])]
        chosen: list[int] = []
        for idx in order:
            if all(abs(int(idx) - c) >= 21 for c in chosen):
                chosen.append(int(idx))
        chosen.sort()

        for idx in chosen:
            yr = int(years[idx])
            hw_lo = max(0, idx - 14)
            hw_days = int(np.sum(is_hot[hw_lo:idx] & (years[hw_lo:idx] == yr)))
            is_cmp = 1 if hw_days >= 5 else 0
            p14 = float(cs_p[max(0, idx - 2)] - cs_p[max(0, idx - 16)])
            lp3 = math.log1p(float(p3d[idx]))
            lp14 = math.log1p(p14)
            sdoy = math.sin(2.0 * math.pi * doys[idx] / 365.25)
            cdoy = math.cos(2.0 * math.pi * doys[idx] / 365.25)

            for wname, lo_off, hi_off in [("pre_m14_m1", -14, -1), ("shock_1_15d", 1, 15), ("lag_16_45d", 16, 45)]:
                k0 = max(0, idx + lo_off)
                k1 = min(n - 1, idx + hi_off)
                sl_yr = years[k0 : k1 + 1] == yr
                sl_ws = (months[k0 : k1 + 1] >= 5) & (months[k0 : k1 + 1] <= 10)
                ok = sl_yr & sl_ws
                if not np.any(ok):
                    continue
                z_v = dz[k0 : k1 + 1][ok]
                lz_v = l_zsd[k0 : k1 + 1][ok]
                c_v = l_chl[k0 : k1 + 1][ok]
                t_v = l_tss[k0 : k1 + 1][ok]
                r_v = l_rat[k0 : k1 + 1][ok]

                has_z = np.isfinite(z_v)
                has_c = np.isfinite(c_v)
                has_t = np.isfinite(t_v)

                # Event-window co-location: event has BOTH Secchi and Chl-a in this window
                if np.any(has_z) and np.any(has_c):
                    # Exact same-day co-located subset within window
                    both_zc = has_z & has_c
                    all_zct = has_z & has_c & has_t
                    ev_rows.append({
                        "Hylak_id": hid,
                        "year": yr,
                        "window": wname,
                        "cmp": is_cmp,
                        "log_p3d": lp3,
                        "log_p_ante14": lp14,
                        "sin_doy": sdoy,
                        "cos_doy": cdoy,
                        "ev_dz": float(np.nanmean(z_v[has_z])),
                        "ev_lz": float(np.nanmean(lz_v[has_z])),
                        "ev_chl": float(np.nanmean(c_v[has_c])),
                        "ev_tss": float(np.nanmean(t_v[has_t])) if np.any(has_t) else np.nan,
                        "ev_chl_to_tss": float(np.nanmean(r_v[np.isfinite(r_v)])) if np.any(np.isfinite(r_v)) else np.nan,
                        "has_same_day_zc": bool(np.any(both_zc)),
                        "sd_dz": float(np.nanmean(z_v[both_zc])) if np.any(both_zc) else np.nan,
                        "sd_chl": float(np.nanmean(c_v[both_zc])) if np.any(both_zc) else np.nan,
                        "has_same_day_zct": bool(np.any(all_zct)),
                        "sd3_dz": float(np.nanmean(z_v[all_zct])) if np.any(all_zct) else np.nan,
                        "sd3_chl": float(np.nanmean(c_v[all_zct])) if np.any(all_zct) else np.nan,
                        "sd3_tss": float(np.nanmean(t_v[all_zct])) if np.any(all_zct) else np.nan,
                    })

    df_ev = pd.DataFrame(ev_rows)
    # Add Year FE indicators
    yrs_u = sorted(df_ev["year"].unique())[1:]
    yr_cols = []
    for yv in yrs_u:
        cn = f"yr_{yv}"
        df_ev[cn] = (df_ev["year"] == yv).astype(np.float64)
        yr_cols.append(cn)
    ctrl_base = ["log_p3d", "log_p_ante14", "sin_doy", "cos_doy"]
    ctrl_twfe = ctrl_base + yr_cols

    def _run_window_panel(sub: pd.DataFrame, y_cols: list[str], extra_ctrl: list[str] | None = None) -> dict[str, Any]:
        # Restrict to paired lakes (>=1 compound AND >=1 isolated in this exact intersection!)
        vc = sub.groupby(["Hylak_id", "cmp"]).size().unstack(fill_value=0)
        ok_lk = vc[(vc.get(0, 0) >= 1) & (vc.get(1, 0) >= 1)].index
        s = sub[sub["Hylak_id"].isin(ok_lk)].copy()
        if len(s) < 30:
            return {"n_events": int(len(s)), "n_paired_lakes": int(len(ok_lk)), "note": "insufficient_sample"}
        out: dict[str, Any] = {
            "n_events": int(len(s)),
            "n_compound": int((s["cmp"] == 1).sum()),
            "n_isolated": int((s["cmp"] == 0).sum()),
            "n_paired_lakes": int(s["Hylak_id"].nunique()),
        }
        use_ctrl = ctrl_twfe if extra_ctrl is None else ctrl_twfe + extra_ctrl
        use_ctrl_valid = [c for c in use_ctrl if s[c].std() > 1e-10]
        for yc in y_cols:
            r_tw = within_lake_fe_ols_clustered(s, yc, ["cmp"] + use_ctrl_valid, cluster_col="Hylak_id")
            r_fe = within_lake_fe_ols_clustered(s, yc, ["cmp"] + ctrl_base, cluster_col="Hylak_id")
            out[yc] = {
                "twfe": r_tw["params"]["cmp"],
                "lake_fe_only": r_fe["params"]["cmp"],
            }
        return out

    # 1) Intersection A: Same-Lake, Same-Storm Event has BOTH Secchi & Chl-a
    inter_sc: dict[str, Any] = {}
    # 2) Strict Same-Day Co-Located Secchi + Chl-a
    inter_sc_sameday: dict[str, Any] = {}
    # 3) Intersection B: Same-Lake, Same-Storm Event has ALL THREE (Secchi + Chl-a + TSS)
    inter_sct: dict[str, Any] = {}
    # 4) Strict Same-Day Co-Located Triple (Secchi + Chl-a + TSS)
    inter_sct_sameday: dict[str, Any] = {}

    for w in ["pre_m14_m1", "shock_1_15d", "lag_16_45d"]:
        sw = df_ev[df_ev["window"] == w]
        inter_sc[w] = _run_window_panel(sw, ["ev_dz", "ev_lz", "ev_chl"])
        inter_sc_sameday[w] = _run_window_panel(sw[sw["has_same_day_zc"]], ["sd_dz", "sd_chl"])
        sw_t = sw.dropna(subset=["ev_tss"])
        inter_sct[w] = _run_window_panel(sw_t, ["ev_dz", "ev_chl", "ev_tss", "ev_chl_to_tss"])
        inter_sct_sameday[w] = _run_window_panel(sw[sw["has_same_day_zct"]], ["sd3_dz", "sd3_chl", "sd3_tss"])

    # 5) Formal Statistical Mediation / Attenuation Decomposition on Lag (16-45 d) Co-Located Panels:
    #    How much of the compound Secchi deficit is explained by controlling for Chl-a, TSS, or both?
    lag_sc = df_ev[(df_ev["window"] == "lag_16_45d") & df_ev["has_same_day_zc"]].copy()
    vc_sc = lag_sc.groupby(["Hylak_id", "cmp"]).size().unstack(fill_value=0)
    lag_sc = lag_sc[lag_sc["Hylak_id"].isin(vc_sc[(vc_sc.get(0, 0) >= 1) & (vc_sc.get(1, 0) >= 1)].index)]
    use_c_sc = [c for c in ctrl_twfe if lag_sc[c].std() > 1e-10]
    m_sc_base = within_lake_fe_ols_clustered(lag_sc, "sd_dz", ["cmp"] + use_c_sc)
    m_sc_adj_chl = within_lake_fe_ols_clustered(lag_sc, "sd_dz", ["cmp", "sd_chl"] + use_c_sc)
    b_base_sc = m_sc_base["params"]["cmp"]["coef"]
    b_adj_sc = m_sc_adj_chl["params"]["cmp"]["coef"]
    pct_expl_chl_sc = 100.0 * (1.0 - b_adj_sc / b_base_sc) if abs(b_base_sc) > 1e-6 else None

    lag_sct = df_ev[(df_ev["window"] == "lag_16_45d") & df_ev["ev_tss"].notna()].copy()
    vc_sct = lag_sct.groupby(["Hylak_id", "cmp"]).size().unstack(fill_value=0)
    lag_sct = lag_sct[lag_sct["Hylak_id"].isin(vc_sct[(vc_sct.get(0, 0) >= 1) & (vc_sct.get(1, 0) >= 1)].index)]
    use_c_sct = [c for c in ctrl_twfe if lag_sct[c].std() > 1e-10]
    m_sct_base = within_lake_fe_ols_clustered(lag_sct, "ev_dz", ["cmp"] + use_c_sct)
    m_sct_chl = within_lake_fe_ols_clustered(lag_sct, "ev_dz", ["cmp", "ev_chl"] + use_c_sct)
    m_sct_tss = within_lake_fe_ols_clustered(lag_sct, "ev_dz", ["cmp", "ev_tss"] + use_c_sct)
    m_sct_both = within_lake_fe_ols_clustered(lag_sct, "ev_dz", ["cmp", "ev_chl", "ev_tss"] + use_c_sct)

    b0_t = m_sct_base["params"]["cmp"]["coef"]
    mediation = {
        "same_day_secchi_chla_lag_panel": {
            "n_events": m_sc_base["n"],
            "n_lakes": m_sc_base["n_lakes"],
            "cmp_on_secchi_unadjusted": m_sc_base["params"]["cmp"],
            "cmp_on_secchi_controlling_chla": m_sc_adj_chl["params"]["cmp"],
            "chla_slope_on_secchi": m_sc_adj_chl["params"]["sd_chl"],
            "pct_secchi_deficit_mediated_by_chla": round(pct_expl_chl_sc, 2) if pct_expl_chl_sc is not None else None,
        },
        "same_storm_secchi_chla_tss_lag_panel": {
            "n_events": m_sct_base["n"],
            "n_lakes": m_sct_base["n_lakes"],
            "cmp_on_secchi_unadjusted": m_sct_base["params"]["cmp"],
            "cmp_on_secchi_controlling_chla": m_sct_chl["params"]["cmp"],
            "cmp_on_secchi_controlling_tss": m_sct_tss["params"]["cmp"],
            "cmp_on_secchi_controlling_both": m_sct_both["params"]["cmp"],
            "chla_slope_in_joint": m_sct_both["params"]["ev_chl"],
            "tss_slope_in_joint": m_sct_both["params"]["ev_tss"],
            "pct_explained_by_chla_alone": round(100.0 * (1.0 - m_sct_chl["params"]["cmp"]["coef"] / b0_t), 2) if abs(b0_t) > 1e-6 else None,
            "pct_explained_by_tss_alone": round(100.0 * (1.0 - m_sct_tss["params"]["cmp"]["coef"] / b0_t), 2) if abs(b0_t) > 1e-6 else None,
            "pct_explained_by_both": round(100.0 * (1.0 - m_sct_both["params"]["cmp"]["coef"] / b0_t), 2) if abs(b0_t) > 1e-6 else None,
        },
    }

    print(
        f"  [OK] Co-located Same-Storm Secchi+Chl-a Lag (n={inter_sc['lag_16_45d']['n_events']:,}, {inter_sc['lag_16_45d']['n_paired_lakes']} lakes): "
        f"Secchi={inter_sc['lag_16_45d']['ev_dz']['twfe']['coef']:+.4f} (p={inter_sc['lag_16_45d']['ev_dz']['twfe']['p']:.2e}), "
        f"Chl-a={inter_sc['lag_16_45d']['ev_chl']['twfe']['coef']:+.4f} (p={inter_sc['lag_16_45d']['ev_chl']['twfe']['p']:.2e}) | "
        f"Mediation by Chl-a = {mediation['same_day_secchi_chla_lag_panel']['pct_secchi_deficit_mediated_by_chla']}%",
        flush=True,
    )
    print(
        f"  [OK] Co-located Same-Storm Secchi+Chl-a+TSS Lag (n={inter_sct['lag_16_45d']['n_events']:,}, {inter_sct['lag_16_45d']['n_paired_lakes']} lakes): "
        f"Secchi={inter_sct['lag_16_45d']['ev_dz']['twfe']['coef']:+.4f} (p={inter_sct['lag_16_45d']['ev_dz']['twfe']['p']:.3g}), "
        f"Chl-a={inter_sct['lag_16_45d']['ev_chl']['twfe']['coef']:+.4f} (p={inter_sct['lag_16_45d']['ev_chl']['twfe']['p']:.3g}), "
        f"TSS={inter_sct['lag_16_45d']['ev_tss']['twfe']['coef']:+.4f} (p={inter_sct['lag_16_45d']['ev_tss']['twfe']['p']:.3g}) [{time.time()-t0:.1f}s]",
        flush=True,
    )

    return {
        "same_storm_secchi_chla_intersection": inter_sc,
        "same_day_colocated_secchi_chla": inter_sc_sameday,
        "same_storm_secchi_chla_tss_triple": inter_sct,
        "same_day_colocated_secchi_chla_tss_triple": inter_sct_sameday,
        "mediation_attenuation_decomposition": mediation,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    t0 = time.time()
    cache = ensure_stage3b_enriched_cache()
    meta = json.loads(cache["meta"].read_text())
    yr_a_cols = meta["yr_a_cols"]
    pa_pd = pl.read_parquet(cache["pa"]).to_pandas()

    p1 = run_part1_rs_anomaly_error_and_gloria(pa_pd, yr_a_cols)
    p2 = run_part2_colocated_biochem_mechanism()

    save_json(OUT_R1 / "r1_4_rs_mech_stats.json", {
        "module": "R1.4",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": get_git_commit(),
        "part1_rs_anomaly_error_and_gloria": p1,
        "part2_colocated_biochem_mechanism": p2,
        "total_elapsed_sec": round(time.time() - t0, 2),
    })
    print(f"\n[R1.4 DONE] Completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
