#!/usr/bin/env python3
"""
Stage 5 — Module 1: Authoritative Cross-Stage Statistics Reconciliation,
Auxiliary Plot-Ready Table Extraction & Zero-Drift LaTeX Macro Export.

Strict Zero-Mock-Data Policy:
  - Reads ONLY verified Stage 0–4 JSON outputs and real Parquet tables in data_proc/.
  - Cross-checks key sample counts across all stages and fails fast on any mismatch.
  - Exports single authoritative summary: outputs/stats_summary.json
  - Exports purely alphabetic camelCase LaTeX macros: manuscript/metrics_macros.tex
  - Caches real auxiliary plotting tables in data_proc/stage5_*.parquet for Figs 1–4 & ED Figs 1–6.
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

ROOT = Path(".")
sys.path.insert(0, str(ROOT))

from src.stage3b_formal_modeling import (
    build_vis_rich_features,
    fit_ridge_std,
    predict_linear,
)

OUTPUTS = ROOT / "outputs"
DATA_PROC = ROOT / "data_proc"
MANUSCRIPT = ROOT / "manuscript"
MANUSCRIPT.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing authoritative stage stats file: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def fmt_int(v: float | int) -> str:
    return f"{int(round(v)):,}"


def fmt_dec(v: float, nd: int = 2, signed: bool = False) -> str:
    if signed:
        return f"{v:+.{nd}f}"
    return f"{v:.{nd}f}"


def fmt_p_latex(p: float) -> str:
    """Format p-value cleanly for peer-reviewed journal LaTeX prose."""
    if p == 0.0 or p < 1e-16:
        return r"< 10^{-16}"
    if p < 0.001:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0 ** exp)
        if mant >= 9.95:
            mant = 1.0
            exp += 1
        return rf"{mant:.2f} \times 10^{{{exp}}}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def compute_auxiliary_plot_tables(
    s3b: dict[str, Any],
    s4: dict[str, Any],
) -> dict[str, Any]:
    """
    Compute 100% real auxiliary tables directly from Stage 1–4 Parquet files
    needed by Figs. 1b, 1c, ED Fig. 1, ED Fig. 4, and ED Fig. 6.
    """
    t0 = time.time()
    print("[Module 1] Computing real auxiliary plot-ready tables from data_proc/...", flush=True)

    # ------------------------------------------------------------------
    # 1. Annual global compound rainstorm share (2002-2024) for Fig. 1b
    # ------------------------------------------------------------------
    ev_p90 = (
        pl.scan_parquet(DATA_PROC / "stage2_events_sensitivity_grid.parquet")
        .filter(pl.col("in_p90_grid"))
        .group_by("year")
        .agg([
            pl.len().alias("n_storms"),
            pl.col("is_compound_baseline").sum().alias("n_compound"),
            (pl.col("is_compound_baseline").mean() * 100.0).alias("compound_share_pct"),
            pl.col("Hylak_id").n_unique().alias("n_lakes_active"),
        ])
        .sort("year")
        .collect()
    )
    yrs = ev_p90["year"].to_numpy().astype(np.float64)
    shares = ev_p90["compound_share_pct"].to_numpy().astype(np.float64)
    ols = stats.linregress(yrs, shares)
    ts = stats.theilslopes(shares, yrs, alpha=0.95)
    # 95% CI on OLS fitted line
    n_yr = len(yrs)
    t_crit = stats.t.ppf(0.975, df=n_yr - 2)
    y_hat = ols.intercept + ols.slope * yrs
    resid = shares - y_hat
    s_err = np.sqrt(np.sum(resid ** 2) / (n_yr - 2))
    x_mean = np.mean(yrs)
    sxx = np.sum((yrs - x_mean) ** 2)
    se_fit = s_err * np.sqrt(1.0 / n_yr + (yrs - x_mean) ** 2 / sxx)
    ci_lo = y_hat - t_crit * se_fit
    ci_hi = y_hat + t_crit * se_fit

    # Also compute Warm (T_warm >= 14.75) vs Cold (T_warm < 14.75) annual share
    tw_star = float(s4["regime_crossing"]["primary_threshold_t_warm_star_c"])
    ev_by_reg = (
        pl.scan_parquet(DATA_PROC / "stage2_events_sensitivity_grid.parquet")
        .filter(pl.col("in_p90_grid"))
        .with_columns((pl.col("t_warmest_mo_c") >= tw_star).alias("is_warm_regime"))
        .group_by(["year", "is_warm_regime"])
        .agg((pl.col("is_compound_baseline").mean() * 100.0).alias("share_pct"))
        .collect()
        .pivot(on="is_warm_regime", index="year", values="share_pct")
        .rename({"true": "warm_share_pct", "false": "cold_share_pct"})
        .sort("year")
    )

    ev_annual = ev_p90.join(ev_by_reg, on="year", how="left").with_columns([
        pl.Series("ols_fit_pct", y_hat),
        pl.Series("ols_ci_lo_pct", ci_lo),
        pl.Series("ols_ci_hi_pct", ci_hi),
    ])
    ev_annual.write_parquet(DATA_PROC / "stage5_annual_compound_share.parquet")

    early_5yr = float(np.mean(shares[:5]))     # 2002-2006
    late_5yr = float(np.mean(shares[-5:]))     # 2020-2024
    annual_trend_stats = {
        "years_range": [int(yrs.min()), int(yrs.max())],
        "n_years": int(n_yr),
        "share_2002_pct": round(float(shares[0]), 2),
        "share_2024_pct": round(float(shares[-1]), 2),
        "mean_2002_2006_pct": round(early_5yr, 2),
        "mean_2020_2024_pct": round(late_5yr, 2),
        "ratio_2020_2024_vs_2002_2006": round(late_5yr / early_5yr, 2),
        "ols_slope_pct_per_decade": round(float(ols.slope * 10.0), 2),
        "ols_se_pct_per_decade": round(float(ols.stderr * 10.0), 2),
        "ols_r2": round(float(ols.rvalue ** 2), 3),
        "ols_p": float(ols.pvalue),
        "theil_sen_slope_pct_per_decade": round(float(ts.slope * 10.0), 2),
    }
    print(
        f"  Annual compound share 2002-2024: {shares[0]:.2f}% -> {shares[-1]:.2f}%, "
        f"slope = +{ols.slope*10:.2f} pp/decade (p={ols.pvalue:.2e}).",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 2. Pure-Visible Clarity Model -> Per-Lake Lag (16-45 d) Map Table
    #    & AquaSat/GLORIA Visible Predictions (for Fig. 1c & ED Fig. 1)
    # ------------------------------------------------------------------
    matchups = pl.read_parquet(DATA_PROC / "stage1_calibration_matchups.parquet").with_columns(
        pl.col("obs_date").cast(pl.Date)
    )
    opt_all = pl.read_parquet(DATA_PROC / "stage1_global_optical_clarity.parquet")
    opt_u = (
        opt_all.select([
            "Hylak_id", "obs_date", "R_red", "R_green", "R_blue",
            "red_blue_ratio", "green_red_ratio", "green_peak_height",
        ])
        .unique(subset=["Hylak_id", "obs_date"])
    )
    joined = matchups.join(opt_u, on=["Hylak_id", "obs_date"], how="inner").to_pandas()
    aq = joined[joined["dataset"] == "AquaSat_OOF_CV"].copy().reset_index(drop=True)
    y_aq = np.log(aq["secchi_m"].to_numpy(dtype=np.float64))
    X_aq = build_vis_rich_features(aq)
    alpha_vis = float(s3b["module1_visible_calibration"]["primary_visible_model"]["selected_alpha"])
    vis_params = fit_ridge_std(X_aq, y_aq, alpha_vis)

    # Also compute deterministic 5-fold OOF visible predictions for AquaSat
    uniq_lakes = np.sort(np.unique(aq["Hylak_id"].to_numpy()))
    fold_map = {int(lid): int((int(lid) * 2654435761) % 5) for lid in uniq_lakes}
    folds = np.array([fold_map[int(lid)] for lid in aq["Hylak_id"].to_numpy()])
    oof_vis = np.zeros_like(y_aq)
    for k in range(5):
        tr, va = folds != k, folds == k
        pk = fit_ridge_std(X_aq[tr], y_aq[tr], alpha_vis)
        oof_vis[va] = predict_linear(X_aq[va], pk)
    aq["zsd_vis_m"] = np.clip(np.exp(oof_vis), 0.08, 35.0)
    aq_out = pl.from_pandas(aq[["Hylak_id", "obs_date", "day_diff", "secchi_m", "zsd_sat_m", "zsd_vis_m", "dataset", "hl_continent"]])

    # Predict zsd_vis_m for all global optical rows & compute lake-month anomaly delta_zsd_vis_star
    n_tot = opt_all.height
    zsd_vis_all = np.empty(n_tot, dtype=np.float32)
    chunk_sz = 250_000
    for i0 in range(0, n_tot, chunk_sz):
        i1 = min(n_tot, i0 + chunk_sz)
        sub_pd = opt_all.slice(i0, i1 - i0).select([
            "R_red", "R_green", "R_blue", "red_blue_ratio", "green_red_ratio", "green_peak_height"
        ]).to_pandas()
        log_zv = predict_linear(build_vis_rich_features(sub_pd), vis_params)
        zsd_vis_all[i0:i1] = np.clip(np.exp(log_zv), 0.08, 35.0).astype(np.float32)

    opt_vis = opt_all.select(["Hylak_id", "obs_date", "month"]).with_columns(
        pl.Series("zsd_vis_m", zsd_vis_all, dtype=pl.Float32)
    )
    lk_mean = opt_vis.group_by("Hylak_id").agg(pl.col("zsd_vis_m").mean().alias("_mu_all"))
    lm_mean = opt_vis.group_by(["Hylak_id", "month"]).agg(
        pl.col("zsd_vis_m").mean().alias("_mu_mo"),
        pl.len().alias("_n_mo"),
    )
    opt_vis = (
        opt_vis
        .join(lk_mean, on="Hylak_id", how="left")
        .join(lm_mean, on=["Hylak_id", "month"], how="left")
        .with_columns(
            pl.when(pl.col("_n_mo") >= 5)
            .then(pl.col("_mu_mo"))
            .otherwise(pl.col("_mu_all"))
            .alias("_mu_ref")
        )
        .with_columns(
            ((pl.col("zsd_vis_m") - pl.col("_mu_ref")) / pl.col("_mu_ref"))
            .clip(-2.0, 3.0)
            .alias("delta_zsd_vis_star")
        )
        .select(["Hylak_id", "obs_date", "delta_zsd_vis_star"])
        .unique(subset=["Hylak_id", "obs_date"])
    )

    # Aggregate event-level lag_16_45d visible anomaly on Panel A obs, then join to Panel B 18,258 pairs
    ev_lag_vis = (
        pl.scan_parquet(DATA_PROC / "stage2_event_obs_panel.parquet")
        .filter(pl.col("obs_window") == "lag_16_45d")
        .select(["event_id", "Hylak_id", "obs_exact_date"])
        .join(opt_vis.lazy().rename({"obs_date": "obs_exact_date"}), on=["Hylak_id", "obs_exact_date"], how="left")
        .group_by("event_id")
        .agg(pl.col("delta_zsd_vis_star").mean().alias("lag_vis"))
        .collect()
    )

    pb = (
        pl.read_parquet(DATA_PROC / "stage2_matched_pairs.parquet")
        .join(ev_lag_vis.rename({"event_id": "event_id_c", "lag_vis": "lag_vis_c"}), on="event_id_c", how="left")
        .join(ev_lag_vis.rename({"event_id": "event_id_i", "lag_vis": "lag_vis_i"}), on="event_id_i", how="left")
        .with_columns([
            (pl.col("lag_vis_c") - pl.col("lag_vis_i")).alias("d_lag_vis"),
            (pl.col("lag_clarity_anom_c") - pl.col("lag_clarity_anom_i")).alias("d_lag_sat"),
            (pl.col("lag_z_R_red_c") - pl.col("lag_z_R_red_i")).alias("d_lag_z_R_red"),
            (pl.col("lag_z_green_peak_c") - pl.col("lag_z_green_peak_i")).alias("d_lag_z_green_peak"),
            (pl.col("year_c") - pl.col("year_i")).alias("year_diff_c_minus_i"),
        ])
    )

    # Residualize Year FE on d_lag_vis across Panel B pairs (identical to Stage 3B TWFE) so mapped values
    # reflect warming-detrended compound lag responses!
    pb_pd = pb.to_pandas()
    valid_mask = pb_pd["d_lag_vis"].notna()
    yrs_all = sorted(set(pb_pd["year_c"].dropna().astype(int)) | set(pb_pd["year_i"].dropna().astype(int)))
    base_yr = yrs_all[0]
    Y_yr = np.zeros((len(pb_pd), len(yrs_all) - 1), dtype=np.float64)
    for j, yr in enumerate(yrs_all[1:]):
        Y_yr[:, j] = (pb_pd["year_c"].to_numpy() == yr).astype(np.float64) - (pb_pd["year_i"].to_numpy() == yr).astype(np.float64)
    # Fit OLS with intercept + year FE dummies on valid pairs
    X_twfe = np.column_stack([np.ones(valid_mask.sum()), Y_yr[valid_mask]])
    y_twfe = pb_pd.loc[valid_mask, "d_lag_vis"].to_numpy(dtype=np.float64)
    beta_twfe, *_ = np.linalg.lstsq(X_twfe, y_twfe, rcond=None)
    # Year-FE adjusted pair response = intercept + residual = d_lag_vis - Y_yr @ beta_yr
    yr_adj_all = np.full(len(pb_pd), np.nan, dtype=np.float64)
    yr_adj_all[valid_mask] = y_twfe - Y_yr[valid_mask] @ beta_twfe[1:]
    pb_pd["d_lag_vis_yrfe_adj"] = yr_adj_all

    lake_map = (
        pl.from_pandas(pb_pd)
        .group_by("Hylak_id")
        .agg([
            pl.col("core_lon").first(),
            pl.col("core_lat").first(),
            pl.col("Continent").first(),
            pl.col("koppen_major").first(),
            pl.col("lake_type_label").first(),
            pl.col("t_warmest_mo_c").first(),
            pl.col("t_annual_mean_c").first(),
            pl.col("ws_nat_veg_frac").first(),
            pl.len().alias("n_pairs"),
            pl.col("d_lag_vis").mean().alias("mean_d_lag_vis_raw"),
            pl.col("d_lag_vis_yrfe_adj").mean().alias("mean_d_lag_vis_twfe"),
            pl.col("d_lag_sat").mean().alias("mean_d_lag_sat_raw"),
            pl.col("d_lag_z_R_red").mean().alias("mean_d_lag_z_R_red"),
            pl.col("d_lag_z_green_peak").mean().alias("mean_d_lag_z_green_peak"),
        ])
        .sort("Hylak_id")
    )
    lake_map.write_parquet(DATA_PROC / "stage5_lake_lag_vis_map.parquet")
    aq_out.write_parquet(DATA_PROC / "stage5_aquasat_oof_vis.parquet")
    print(f"  Per-lake TWFE lag map cached: {lake_map.height:,} lakes.", flush=True)

    # ------------------------------------------------------------------
    # 3. CMIP6 ERA5 Validation + Parallel T_ann* Crossing Table (ED Fig. 6)
    # ------------------------------------------------------------------
    t_ann_star = float(s4["regime_crossing"]["parallel_threshold_t_ann_star_c"])
    cmip = pl.read_parquet(DATA_PROC / "stage4_cmip6_ensemble_metrics.parquet")

    hist_val = (
        cmip.filter(pl.col("period_key") == "historical")
        .group_by("Hylak_id")
        .agg([
            pl.col("core_lon").first(),
            pl.col("core_lat").first(),
            pl.col("Continent").first(),
            pl.col("koppen_major").first(),
            pl.col("t_annual_mean_c").first(),
            pl.col("t_warmest_mo_c").first(),
            pl.col("era5_f_storm_dec").first(),
            pl.col("era5_f_cmp_dec").first(),
            pl.col("f_storm_dec").median().alias("cmip6_mmm_f_storm_dec"),
            pl.col("f_cmp_fix_dec").median().alias("cmip6_mmm_f_cmp_dec"),
        ])
    )
    tann_245 = (
        cmip.filter(pl.col("period_key") == "ssp245_end")
        .group_by("Hylak_id")
        .agg(
            ((pl.col("t_annual_mean_c") < t_ann_star) & (pl.col("t_ann_proj_c") >= t_ann_star))
            .mean()
            .alias("tann_flip_prob_ssp245_end")
        )
    )
    tann_585 = (
        cmip.filter(pl.col("period_key") == "ssp585_end")
        .group_by("Hylak_id")
        .agg(
            ((pl.col("t_annual_mean_c") < t_ann_star) & (pl.col("t_ann_proj_c") >= t_ann_star))
            .mean()
            .alias("tann_flip_prob_ssp585_end")
        )
    )
    cmip_ed6 = (
        hist_val
        .join(tann_245, on="Hylak_id", how="left")
        .join(tann_585, on="Hylak_id", how="left")
        .with_columns(
            pl.when(pl.col("t_annual_mean_c") >= t_ann_star)
            .then(pl.lit("Persistent_Warm"))
            .when(pl.col("tann_flip_prob_ssp585_end") >= 0.75)
            .then(pl.lit("Newly_Flipped_HC"))
            .when(pl.col("tann_flip_prob_ssp585_end") >= 0.50)
            .then(pl.lit("Moderate_Flip"))
            .otherwise(pl.lit("Remaining_Cold"))
            .alias("tann_class_ssp585_end")
        )
        .sort("Hylak_id")
    )
    cmip_ed6.write_parquet(DATA_PROC / "stage5_cmip6_tann_and_val.parquet")

    # Verify exact match with Stage 4 parallel T_ann* high-confidence flipped count
    n_hc_tann = int((cmip_ed6["tann_class_ssp585_end"] == "Newly_Flipped_HC").sum())
    expected_hc_tann = int(s4["regime_crossing"]["by_period"]["ssp585_end"]["n_flipped_t_ann_parallel_hc_ge75pct"])
    assert n_hc_tann == expected_hc_tann, f"T_ann HC flipped mismatch: {n_hc_tann} vs {expected_hc_tann}"
    print(f"  CMIP6 ED Fig. 6 table cached & verified: T_ann* HC flipped = {n_hc_tann} (exact match).", flush=True)
    print(f"[Module 1] Auxiliary tables completed in {time.time() - t0:.1f}s.", flush=True)

    return {
        "annual_compound_share_2002_2024": annual_trend_stats,
        "lake_lag_vis_map_count": int(lake_map.height),
        "tann_hc_flipped_ssp585_end_verified": n_hc_tann,
    }


def cross_validate_stages(
    s0: dict[str, Any],
    s1_cal: dict[str, Any],
    s1_mech: dict[str, Any],
    s2: dict[str, Any],
    s3a: dict[str, Any],
    s3b: dict[str, Any],
    s4: dict[str, Any],
) -> dict[str, Any]:
    """Verify cross-stage numerical identity across all JSON and Parquet deliverables."""
    checks: list[dict[str, Any]] = []

    def _chk(name: str, a: Any, b: Any, tol: float = 0.0) -> None:
        if tol > 0:
            ok = abs(float(a) - float(b)) <= tol
        else:
            ok = a == b
        checks.append({"check": name, "left": a, "right": b, "passed": bool(ok)})
        if not ok:
            raise AssertionError(f"Cross-stage consistency failure [{name}]: {a} != {b}")

    # 1. Global lake pool consistency (Stage 1 -> Stage 2 -> Stage 4)
    n_lakes_s2 = int(s2["step1_icefree_optical"]["raw_optical_lakes"])
    n_lakes_s4 = int(s4["n_lakes"])
    n_lakes_hotspots = pl.read_parquet(DATA_PROC / "stage4_plot_ready_lake_hotspots.parquet").height
    _chk("global_valid_lakes_s2_vs_s4", n_lakes_s2, n_lakes_s4)
    _chk("global_valid_lakes_s4_vs_parquet", n_lakes_s4, n_lakes_hotspots)

    # 2. Panel A / Panel B counts (Stage 2 -> Stage 3B -> Parquet)
    pb_parquet_rows = pl.read_parquet(DATA_PROC / "stage2_matched_pairs.parquet").height
    _chk("panel_b_pairs_s2_vs_s3b", s2["step3_panel_summary"]["panel_b_matched_pairs"], s3b["sample_counts"]["panel_b_pairs"])
    _chk("panel_b_pairs_s2_vs_parquet", s2["step3_panel_summary"]["panel_b_matched_pairs"], pb_parquet_rows)
    _chk("panel_b_lakes_s2_vs_s3b", s2["step3_panel_summary"]["panel_b_matched_lakes"], s3b["sample_counts"]["panel_b_lakes"])
    _chk("panel_a_lakes_s2_vs_s3b", s2["step3_panel_summary"]["panel_a_paired_lakes"], s3b["sample_counts"]["panel_a_lakes"])
    _chk("panel_a_events_s2_vs_s3b", s2["step3_panel_summary"]["panel_a_events_total"], s3b["sample_counts"]["panel_a_events"])

    # 3. Calibration matchup consistency (Stage 1 vs Stage 3B)
    _chk(
        "aquasat_cv_n_pairs_s1_vs_s3b",
        s1_cal["calibration"]["aquasat_5fold_lake_grouped_cv_pm2d"]["n_pairs"],
        s3b["module1_visible_calibration"]["primary_visible_model"]["aquasat_5fold_lake_grouped_cv_pm2d"]["n_pairs"],
    )

    # 4. Thermal thresholds consistency (Stage 3B vs Stage 4)
    tw_3b = round(float(s3b["module3_thresholds_h2_reservoir"]["thermal_regime_thresholds"]["t_warmest_mo_c"]["vis"]["gam_zero_crossing"]), 3)
    tw_4 = round(float(s4["regime_crossing"]["primary_threshold_t_warm_star_c"]), 3)
    _chk("t_warm_star_s3b_vs_s4", tw_3b, tw_4, tol=0.005)

    ta_3b = round(float(s3b["module3_thresholds_h2_reservoir"]["thermal_regime_thresholds"]["t_annual_mean_c"]["vis"]["gam_zero_crossing"]), 2)
    ta_4 = round(float(s4["regime_crossing"]["parallel_threshold_t_ann_star_c"]), 2)
    _chk("t_ann_star_s3b_vs_s4", ta_3b, ta_4, tol=0.01)

    # 5. Stage 0 paired lakes & events
    _chk("stage0_paired_lakes", s0["specifications"]["q90_hw5"]["sample"]["paired_lakes"], 791)
    _chk("stage1_chl_lag_lakes", s1_mech["mechanism_check_stage0_events"]["windows"]["lag_16_45d"]["log_chla_anom"]["n_paired_lakes"], 616)

    # 6. Stage 4 high-confidence flipped count vs hotspot parquet
    hs = pl.read_parquet(DATA_PROC / "stage4_plot_ready_lake_hotspots.parquet")
    n_hc_585_pq = int((hs["flip_prob_ssp585_end"] >= 0.75).sum())
    n_hc_585_js = int(s4["regime_crossing"]["by_period"]["ssp585_end"]["n_hc_flipped_ge75pct_gcm"])
    _chk("ssp585_end_hc_flipped_json_vs_parquet", n_hc_585_js, n_hc_585_pq)
    n_hc_245_pq = int((hs["flip_prob_ssp245_end"] >= 0.75).sum())
    n_hc_245_js = int(s4["regime_crossing"]["by_period"]["ssp245_end"]["n_hc_flipped_ge75pct_gcm"])
    _chk("ssp245_end_hc_flipped_json_vs_parquet", n_hc_245_js, n_hc_245_pq)

    return {"all_passed": all(c["passed"] for c in checks), "n_checks": len(checks), "checks": checks}


def build_latex_macros(
    s0: dict[str, Any],
    s1_cal: dict[str, Any],
    s1_mech: dict[str, Any],
    s2: dict[str, Any],
    s3b: dict[str, Any],
    s4: dict[str, Any],
    aux: dict[str, Any],
) -> dict[str, str]:
    """
    Build >= 80 strictly alphabetic camelCase LaTeX macros covering every key number
    from Stages 0–4 so Stage 6 manuscript prose requires ZERO manually typed metrics.
    """
    s0b = s0["specifications"]["q90_hw5"]
    s0_fe = s0b["calibration_a_fe"]
    s0_surv = s0b["calibration_b_survival"]["B1_shocked_events"]["aft_models"]["weibull_aft"]

    m1_vis = s3b["module1_visible_calibration"]["primary_visible_model"]
    m1_orig_s1 = s1_cal["calibration"]
    m1_ov = s3b["module1_overlap_reconciliation"]

    m2_twfe = s3b["module2_causal_twfe_did"]["regime_primary_twfe"]
    m2_ny = s3b["module2_causal_twfe_did"]["regime_near_yr3_caliper_m2_no_yrfe"]
    m2_ny_cnt = s3b["module2_causal_twfe_did"]["near_year_caliper_sample_counts"]
    m2_int = s3b["module2_causal_twfe_did"]["continuous_interactions_twfe"]["primary_twfe"]

    m3 = s3b["module3_thresholds_h2_reservoir"]
    tw_vis = m3["thermal_regime_thresholds"]["t_warmest_mo_c"]["vis"]
    ta_vis = m3["thermal_regime_thresholds"]["t_annual_mean_c"]["vis"]
    res_amp = m3["reservoir_amplification"]["vis"]

    sf = pl.read_parquet(DATA_PROC / "stage3b_plot_ready_survival_forest.parquet")
    def _aft(reg: str, idx: str = "vis") -> dict[str, Any]:
        row = sf.filter((pl.col("regime_key") == reg) & (pl.col("clarity_index") == idx) & (pl.col("model") == "weibull_aft"))
        return row.to_dicts()[0]

    aft_insitu = _aft("InSitu_AquaSat_Stage0", "insitu")
    aft_global = _aft("Global_All", "vis")
    aft_warm = _aft("Warm_TgeTstar", "vis")
    aft_trop = _aft("Koppen_A_Tropical", "vis")
    aft_dist = _aft("Disturbed_natveg_lt70", "vis")
    aft_res = _aft("Reservoirs_All", "vis")
    aft_cold = _aft("Cold_TltTstar_Intact_ge85", "vis")

    s1_lag_chl = s1_mech["mechanism_check_stage0_events"]["windows"]["lag_16_45d"]["log_chla_anom"]
    s1_shk_chl = s1_mech["mechanism_check_stage0_events"]["windows"]["shock_1_15d"]["log_chla_anom"]
    s1_lag_tss = s1_mech["mechanism_check_stage0_events"]["windows"]["lag_16_45d"]["log_tss_anom"]

    rc_base = s4["regime_crossing"]["historical_baseline_counts"]
    rc_245_mid = s4["regime_crossing"]["by_period"]["ssp245_mid"]
    rc_245_end = s4["regime_crossing"]["by_period"]["ssp245_end"]
    rc_585_mid = s4["regime_crossing"]["by_period"]["ssp585_mid"]
    rc_585_end = s4["regime_crossing"]["by_period"]["ssp585_end"]

    cfs_245_end = s4["compound_frequency_surge"]["ssp245_end"]["Global_All"]
    cfs_585_end = s4["compound_frequency_surge"]["ssp585_end"]["Global_All"]

    clb_hist = s4["cumulative_lag_burden"]["historical"]["extra_lag_lakedays_fix"]["Global_All"]
    clb_245_end = s4["cumulative_lag_burden"]["ssp245_end"]["extra_lag_lakedays_fix"]["Global_All"]
    clb_585_end = s4["cumulative_lag_burden"]["ssp585_end"]["extra_lag_lakedays_fix"]["Global_All"]
    clb_585_mov = s4["cumulative_lag_burden"]["ssp585_end"]["extra_lag_lakedays_mov"]["Global_All"]
    clb_res_585 = s4["cumulative_lag_burden"]["ssp585_end"]["extra_lag_lakedays_fix"]["Reservoirs"]
    clb_nat_585 = s4["cumulative_lag_burden"]["ssp585_end"]["extra_lag_lakedays_fix"]["Natural_Lakes"]
    clb_res_hist = s4["cumulative_lag_burden"]["historical"]["extra_lag_lakedays_fix"]["Reservoirs"]
    clb_nat_hist = s4["cumulative_lag_burden"]["historical"]["extra_lag_lakedays_fix"]["Natural_Lakes"]

    wro = s4["watershed_restoration_offset"]
    syn_end_cmp = wro["mitigation_vs_restoration_synergy"]["end"]["extra_lag_lakedays_fix"]
    syn_end_all = wro["mitigation_vs_restoration_synergy"]["end"]["all_storm_lakedays_fix"]

    tr_ann = aux["annual_compound_share_2002_2024"]
    hv = s4["historical_validation_vs_era5"]

    macros: dict[str, str] = {
        # --- Sample & Global Coverage ---
        "nGlobalLakes": fmt_int(s4["n_lakes"]),
        "nModisObsRaw": fmt_int(s2["step1_icefree_optical"]["raw_optical_obs"]),
        "nModisObsIceFree": fmt_int(s2["step1_icefree_optical"]["active_icefree_optical_obs"]),
        "nEraFiveRows": fmt_int(s1_cal["era5_audit"]["total_rows"]),
        "nStraddlingObsExcluded": fmt_int(s2["step2_event_alignment"]["baseline_straddling_obs_excluded"]),
        "pctStraddlingObsExcluded": fmt_dec(s2["step2_event_alignment"]["baseline_straddling_excluded_pct"], 2),
        "nSensitivityGridEvents": fmt_int(s2["step2_event_alignment"]["total_union_grid_events"]),
        "nPanelALakes": fmt_int(s2["step3_panel_summary"]["panel_a_paired_lakes"]),
        "nPanelAEvents": fmt_int(s2["step3_panel_summary"]["panel_a_events_total"]),
        "nPanelACompoundEvents": fmt_int(s2["step3_panel_summary"]["panel_a_compound_events"]),
        "nPanelAIsolatedEvents": fmt_int(s2["step3_panel_summary"]["panel_a_isolated_events"]),
        "nPanelAObs": fmt_int(s2["step3_panel_summary"]["panel_a_total_obs"]),
        "nPanelBLakes": fmt_int(s2["step3_panel_summary"]["panel_b_matched_lakes"]),
        "nPanelBPairs": fmt_int(s2["step3_panel_summary"]["panel_b_matched_pairs"]),
        "nStrictPreBalPairs": fmt_int(s2["step3_panel_summary"]["panel_b_strict_pre_balanced_pairs"]),
        "nDisturbedLakesB": fmt_int(s2["coverage_breakdowns"]["human_disturbed_ws_lt0.70"]["lakes_panel_b"]),
        "nReservoirsB": fmt_int(m2_twfe["Reservoirs_All"]["n_lakes_total"]),
        "nNaturalLakesB": fmt_int(m2_twfe["Natural_Lakes_All"]["n_lakes_total"]),
        "maxCoreSmdAfterMatch": fmt_dec(s2["gate_checks"]["max_core_covariate_abs_smd_panel_b"], 4),
        "meanRelRainDiffPct": fmt_dec(s2["caliper_precision"]["mean_abs_rel_p3d_diff_pct"], 2),
        "lagTimingShiftDays": fmt_dec(s2["gate_checks"]["lag_16_45d_mean_t_abs_diff_days"], 3),
        "antThermalContrastC": fmt_dec(s2["caliper_precision"]["ant14_tmax_anom_diff_c"], 2),

        # --- Historical 2002-2024 Compound Share Trend ---
        "cmpShareStartPct": fmt_dec(tr_ann["share_2002_pct"], 1),
        "cmpShareEndPct": fmt_dec(tr_ann["share_2024_pct"], 1),
        "cmpShareTrendPerDecade": fmt_dec(tr_ann["ols_slope_pct_per_decade"], 2, signed=True),
        "cmpShareTrendP": fmt_p_latex(tr_ann["ols_p"]),
        "cmpShareEarlyLateRatio": fmt_dec(tr_ann["ratio_2020_2024_vs_2002_2006"], 2),

        # --- Stage 0 In-Situ Pilot & Stage 1 Chl-a / TSS Mechanistic Relay ---
        "nStageZeroLakes": fmt_int(s0b["sample"]["paired_lakes"]),
        "nStageZeroCompoundEvents": fmt_int(s0b["sample"]["compound_events"]),
        "nStageZeroIsolatedEvents": fmt_int(s0b["sample"]["isolated_events"]),
        "nStageZeroPostObs": fmt_int(s0b["sample"]["post_clarity_obs"]),
        "insituShockCoef": fmt_dec(s0_fe["shock_1_15d"]["coef"], 4, signed=True),
        "insituShockP": fmt_p_latex(s0_fe["shock_1_15d"]["p"]),
        "insituLagCoef": fmt_dec(s0_fe["lag_16_45d"]["coef"], 4, signed=True),
        "insituLagCiLo": fmt_dec(s0_fe["lag_16_45d"]["ci95"][0], 4, signed=True),
        "insituLagCiHi": fmt_dec(s0_fe["lag_16_45d"]["ci95"][1], 4, signed=True),
        "insituLagP": fmt_p_latex(s0_fe["lag_16_45d"]["p"]),
        "insituStageZeroWeibullTr": fmt_dec(s0_surv["time_ratio"], 3),
        "insituStageZeroWeibullDelayDays": fmt_dec(s0_surv["pred_median_diff_days"], 2),
        "chlaShockCoef": fmt_dec(s1_shk_chl["fe_coef"], 4, signed=True),
        "chlaShockP": fmt_p_latex(s1_shk_chl["p"]),
        "chlaLagCoef": fmt_dec(s1_lag_chl["fe_coef"], 4, signed=True),
        "chlaLagRelPct": fmt_dec((math.exp(s1_lag_chl["fe_coef"]) - 1.0) * 100.0, 1),
        "chlaLagP": fmt_p_latex(s1_lag_chl["p"]),
        "chlaLagObs": fmt_int(s1_lag_chl["n_obs"]),
        "chlaLagLakes": fmt_int(s1_lag_chl["n_paired_lakes"]),
        "tssLagCoef": fmt_dec(s1_lag_tss["fe_coef"], 4, signed=True),
        "tssLagP": fmt_p_latex(s1_lag_tss["p"]),

        # --- Satellite Optical Calibration & Overlap Reconciliation ---
        "nCalibMatchups": fmt_int(m1_vis["aquasat_5fold_lake_grouped_cv_pm2d"]["n_pairs"]),
        "nCalibLakes": fmt_int(m1_vis["aquasat_5fold_lake_grouped_cv_pm2d"]["n_lakes"]),
        "visCvRsq": fmt_dec(m1_vis["aquasat_5fold_lake_grouped_cv_pm2d"]["r2_log_zsd"], 3),
        "visCvRho": fmt_dec(m1_vis["aquasat_5fold_lake_grouped_cv_pm2d"]["spearman_rho"], 3),
        "visCvWithinRho": fmt_dec(m1_vis["aquasat_5fold_lake_grouped_cv_pm2d"]["within_lake_anom_spearman_rho"], 3),
        "satCvRsq": fmt_dec(m1_orig_s1["aquasat_5fold_lake_grouped_cv_pm2d"]["r2_log_zsd"], 3),
        "satCvRho": fmt_dec(m1_orig_s1["aquasat_5fold_lake_grouped_cv_pm2d"]["spearman_rho"], 3),
        "gloriaNonNaPairs": fmt_int(m1_orig_s1["gloria_non_north_america_independent_validation_pm4d"]["n_pairs"]),
        "gloriaNonNaLakes": fmt_int(m1_orig_s1["gloria_non_north_america_independent_validation_pm4d"]["n_lakes"]),
        "gloriaSatRsq": fmt_dec(m1_orig_s1["gloria_non_north_america_independent_validation_pm4d"]["r2_log_zsd"], 3),
        "gloriaSatRho": fmt_dec(m1_orig_s1["gloria_non_north_america_independent_validation_pm4d"]["spearman_rho"], 3),
        "gloriaVisRsq": fmt_dec(m1_vis["gloria_non_na_local_validation_pm4d"]["r2_log_zsd"], 3),
        "gloriaVisRho": fmt_dec(m1_vis["gloria_non_na_local_validation_pm4d"]["spearman_rho"], 3),
        "nOverlapLakes": fmt_int(m1_ov["n_lag_lakes"]),
        "nOverlapEvents": fmt_int(m1_ov["n_lag_events"]),
        "overlapInsituTwfe": fmt_dec(m1_ov["lag_16_45d"]["insitu_TWFE"]["params"]["is_compound_baseline"]["coef"], 4, signed=True),
        "overlapInsituTwfeP": fmt_p_latex(m1_ov["lag_16_45d"]["insitu_TWFE"]["params"]["is_compound_baseline"]["p"]),
        "overlapVisTwfe": fmt_dec(m1_ov["lag_16_45d"]["vis_TWFE"]["params"]["is_compound_baseline"]["coef"], 4, signed=True),
        "overlapVisTwfeP": fmt_p_latex(m1_ov["lag_16_45d"]["vis_TWFE"]["params"]["is_compound_baseline"]["p"]),
        "overlapSatTwfe": fmt_dec(m1_ov["lag_16_45d"]["sat_TWFE"]["params"]["is_compound_baseline"]["coef"], 4, signed=True),
        "overlapSatTwfeP": fmt_p_latex(m1_ov["lag_16_45d"]["sat_TWFE"]["params"]["is_compound_baseline"]["p"]),

        # --- Stage 3B Global & Regime TWFE Effects + Dual-Channel Optics ---
        "twfeGlobalVisLag": fmt_dec(m2_twfe["Global_All"]["vis"]["lag_primary_twfe"]["effect"]["coef"], 4, signed=True),
        "twfeGlobalVisLagP": fmt_p_latex(m2_twfe["Global_All"]["vis"]["lag_primary_twfe"]["effect"]["p"]),
        "twfeGlobalRedLag": fmt_dec(m2_twfe["Global_All"]["optical_lag_twfe"]["z_R_red"]["effect"]["coef"], 4, signed=True),
        "twfeGlobalRedLagP": fmt_p_latex(m2_twfe["Global_All"]["optical_lag_twfe"]["z_R_red"]["effect"]["p"]),
        "twfeGlobalGreenLag": fmt_dec(m2_twfe["Global_All"]["optical_lag_twfe"]["z_green_peak_height"]["effect"]["coef"], 4, signed=True),
        "twfeGlobalGreenLagP": fmt_p_latex(m2_twfe["Global_All"]["optical_lag_twfe"]["z_green_peak_height"]["effect"]["p"]),
        "twfeWarmAbcVisLag": fmt_dec(m2_twfe["Warm_Temp_ABC"]["vis"]["lag_primary_twfe"]["effect"]["coef"], 4, signed=True),
        "twfeWarmAbcVisLagP": fmt_p_latex(m2_twfe["Warm_Temp_ABC"]["vis"]["lag_primary_twfe"]["effect"]["p"]),
        "twfeTropicalVisLag": fmt_dec(m2_twfe["Koppen_A_Tropical"]["vis"]["lag_primary_twfe"]["effect"]["coef"], 4, signed=True),
        "twfeTropicalVisLagP": fmt_p_latex(m2_twfe["Koppen_A_Tropical"]["vis"]["lag_primary_twfe"]["effect"]["p"]),
        "twfeTemperateVisLag": fmt_dec(m2_twfe["Koppen_C_Temperate"]["vis"]["lag_primary_twfe"]["effect"]["coef"], 4, signed=True),
        "twfeTemperateVisLagP": fmt_p_latex(m2_twfe["Koppen_C_Temperate"]["vis"]["lag_primary_twfe"]["effect"]["p"]),
        "twfePolarVisLag": fmt_dec(m2_twfe["Koppen_E_Polar_Alpine"]["vis"]["lag_primary_twfe"]["effect"]["coef"], 4, signed=True),
        "twfePolarVisLagP": fmt_p_latex(m2_twfe["Koppen_E_Polar_Alpine"]["vis"]["lag_primary_twfe"]["effect"]["p"]),
        "twfeDisturbedVisLag": fmt_dec(m2_twfe["Disturbed_natveg_lt70"]["vis"]["lag_primary_twfe"]["effect"]["coef"], 4, signed=True),
        "twfeDisturbedVisLagP": fmt_p_latex(m2_twfe["Disturbed_natveg_lt70"]["vis"]["lag_primary_twfe"]["effect"]["p"]),
        "twfeWarmDisturbedVisLag": fmt_dec(m2_twfe["Warm_ABC_Disturbed_lt70"]["vis"]["lag_primary_twfe"]["effect"]["coef"], 4, signed=True),
        "twfeWarmDisturbedVisLagP": fmt_p_latex(m2_twfe["Warm_ABC_Disturbed_lt70"]["vis"]["lag_primary_twfe"]["effect"]["p"]),
        "twfeReservoirVisLag": fmt_dec(m2_twfe["Reservoirs_All"]["vis"]["lag_primary_twfe"]["effect"]["coef"], 4, signed=True),
        "twfeReservoirVisLagP": fmt_p_latex(m2_twfe["Reservoirs_All"]["vis"]["lag_primary_twfe"]["effect"]["p"]),
        "twfeReservoirWarmVisLag": fmt_dec(m2_twfe["Reservoirs_Warm_ABC"]["vis"]["lag_primary_twfe"]["effect"]["coef"], 4, signed=True),
        "twfeReservoirWarmVisLagP": fmt_p_latex(m2_twfe["Reservoirs_Warm_ABC"]["vis"]["lag_primary_twfe"]["effect"]["p"]),
        "twfeNaturalWarmVisLag": fmt_dec(m2_twfe["Natural_Lakes_Warm_ABC"]["vis"]["lag_primary_twfe"]["effect"]["coef"], 4, signed=True),
        "twfeNaturalWarmVisLagP": fmt_p_latex(m2_twfe["Natural_Lakes_Warm_ABC"]["vis"]["lag_primary_twfe"]["effect"]["p"]),
        "nNearYearPairs": fmt_int(m2_ny_cnt["near_yr3_pairs"]),
        "nNearYearLakes": fmt_int(m2_ny_cnt["near_yr3_lakes"]),
        "nearYearMeanGap": fmt_dec(m2_ny_cnt["near_yr3_mean_year_gap"], 2),
        "slopeTannVis": fmt_dec(m2_int["t_annual_mean_c"]["vis"]["lag_slope"]["coef"], 5, signed=True),
        "slopeTannVisP": fmt_p_latex(m2_int["t_annual_mean_c"]["vis"]["lag_slope"]["p"]),
        "slopeTwarmVis": fmt_dec(m2_int["t_warmest_mo_c"]["vis"]["lag_slope"]["coef"], 5, signed=True),
        "slopeTwarmVisP": fmt_p_latex(m2_int["t_warmest_mo_c"]["vis"]["lag_slope"]["p"]),
        "slopeCropUrbVis": fmt_dec(m2_int["ws_crop_urb"]["vis"]["lag_slope"]["coef"], 4, signed=True),
        "slopeCropUrbVisP": fmt_p_latex(m2_int["ws_crop_urb"]["vis"]["lag_slope"]["p"]),
        "slopeHftVis": fmt_dec(m2_int["ws_hft_09"]["vis"]["lag_slope"]["coef"], 5, signed=True),
        "slopeHftVisP": fmt_p_latex(m2_int["ws_hft_09"]["vis"]["lag_slope"]["p"]),

        # --- Thermal Thresholds, Reservoir Amplification & H2 Morphometry ---
        "twarmThresholdC": fmt_dec(tw_vis["gam_zero_crossing"], 2),
        "twarmThresholdCiLoC": fmt_dec(tw_vis["gam_zero_crossing_boot_ci95"][0], 2),
        "twarmThresholdCiHiC": fmt_dec(tw_vis["gam_zero_crossing_boot_ci95"][1], 2),
        "tannThresholdC": fmt_dec(ta_vis["gam_zero_crossing"], 2),
        "tannThresholdCiLoC": fmt_dec(ta_vis["gam_zero_crossing_boot_ci95"][0], 2),
        "tannThresholdCiHiC": fmt_dec(ta_vis["gam_zero_crossing_boot_ci95"][1], 2),
        "reservoirWarmAmpRatioVis": fmt_dec(res_amp["warm_tstar_amplification_ratio_res_over_nat"], 2),
        "reservoirWarmAmpRatioSat": fmt_dec(m3["reservoir_amplification"]["sat"]["warm_tstar_amplification_ratio_res_over_nat"], 2),
        "reservoirWarmLagVis": fmt_dec(res_amp["warm_tstar_reservoir_lag"]["effect"]["coef"], 4, signed=True),
        "naturalWarmLagVis": fmt_dec(res_amp["warm_tstar_natural_lag"]["effect"]["coef"], 4, signed=True),

        # --- Stage 3B Interval-Censored Weibull AFT Survival ---
        "aftInsituTr": fmt_dec(aft_insitu["tr"], 3),
        "aftInsituDelayDays": fmt_dec(aft_insitu["delta_tau50_days"], 2),
        "aftGlobalEvents": fmt_int(aft_global["n_events"]),
        "aftGlobalTr": fmt_dec(aft_global["tr"], 3),
        "aftGlobalDelayDays": fmt_dec(aft_global["delta_tau50_days"], 2),
        "aftGlobalP": fmt_p_latex(aft_global["p"]),
        "aftWarmTr": fmt_dec(aft_warm["tr"], 3),
        "aftWarmTrLo": fmt_dec(aft_warm["tr_lo"], 3),
        "aftWarmTrHi": fmt_dec(aft_warm["tr_hi"], 3),
        "aftWarmDelayDays": fmt_dec(aft_warm["delta_tau50_days"], 2),
        "aftWarmP": fmt_p_latex(aft_warm["p"]),
        "aftTropicalTr": fmt_dec(aft_trop["tr"], 3),
        "aftTropicalDelayDays": fmt_dec(aft_trop["delta_tau50_days"], 2),
        "aftTropicalP": fmt_p_latex(aft_trop["p"]),
        "aftDisturbedTr": fmt_dec(aft_dist["tr"], 3),
        "aftDisturbedDelayDays": fmt_dec(aft_dist["delta_tau50_days"], 2),
        "aftReservoirTr": fmt_dec(aft_res["tr"], 3),
        "aftReservoirDelayDays": fmt_dec(aft_res["delta_tau50_days"], 2),
        "aftColdIntactTr": fmt_dec(aft_cold["tr"], 3),
        "aftColdIntactDelayDays": fmt_dec(aft_cold["delta_tau50_days"], 2),

        # --- Stage 4 CMIP6 Multi-Model Ensemble Projections ---
        "nCmipGcms": fmt_int(s4["n_gcms"]),
        "nUniqueNexCells": fmt_int(s4["n_unique_nex_cells"]),
        "cmipStormSpatialR": fmt_dec(hv["f_storm_spatial_pearson_r"], 2),
        "cmipCmpSpatialRho": fmt_dec(hv["f_cmp_spatial_spearman_rho"], 2),
        "cmipTwarmSpatialR": fmt_dec(hv["t_warm_raw_pearson_r"], 3),
        "nHistWarmLakes": fmt_int(rc_base["n_warm_tw"]),
        "nHistColdLakes": fmt_int(rc_base["n_cold_tw"]),
        "sspTwoFourFiveMidHcFlipped": fmt_int(rc_245_mid["n_hc_flipped_ge75pct_gcm"]),
        "sspTwoFourFiveEndHcFlipped": fmt_int(rc_245_end["n_hc_flipped_ge75pct_gcm"]),
        "sspTwoFourFiveEndPctCold": fmt_dec(rc_245_end["pct_of_cold_hc_flipped"], 1),
        "sspTwoFourFiveEndFlippedAreaKmSq": fmt_int(rc_245_end["area_km2_hc_flipped"]),
        "sspTwoFourFiveEndFlippedVolKmCu": fmt_dec(rc_245_end["vol_km3_hc_flipped"], 1),
        "sspFiveEightFiveMidHcFlipped": fmt_int(rc_585_mid["n_hc_flipped_ge75pct_gcm"]),
        "sspFiveEightFiveEndHcFlipped": fmt_int(rc_585_end["n_hc_flipped_ge75pct_gcm"]),
        "sspFiveEightFiveEndMmmFlipped": fmt_int(rc_585_end["n_flipped_tw_gcm_median"]),
        "sspFiveEightFiveEndPctCold": fmt_dec(rc_585_end["pct_of_cold_hc_flipped"], 1),
        "sspFiveEightFiveEndFlippedAreaKmSq": fmt_int(rc_585_end["area_km2_hc_flipped"]),
        "sspFiveEightFiveEndFlippedVolKmCu": fmt_int(rc_585_end["vol_km3_hc_flipped"]),
        "sspFiveEightFiveEndTannHcFlipped": fmt_int(rc_585_end["n_flipped_t_ann_parallel_hc_ge75pct"]),
        "sspFiveEightFiveEndDtwarmC": fmt_dec(rc_585_end["delta_t_warm_global_median_c"], 2),
        "sspTwoFourFiveEndDtwarmC": fmt_dec(rc_245_end["delta_t_warm_global_median_c"], 2),
        "cmpFreqMultSspTwoFourFiveEnd": fmt_dec(cfs_245_end["mult_fix_med"], 2),
        "cmpFreqMultSspFiveEightFiveEnd": fmt_dec(cfs_585_end["mult_fix_med"], 2),
        "cmpFreqMultSspFiveEightFiveEndMov": fmt_dec(cfs_585_end["mult_mov_med"], 2),
        "lagBurdenHistKDays": fmt_dec(clb_hist["absolute"]["median"] / 1000.0, 1),
        "lagBurdenSspTwoFourFiveEndKDays": fmt_dec(clb_245_end["absolute"]["median"] / 1000.0, 1),
        "lagBurdenSspFiveEightFiveEndKDays": fmt_dec(clb_585_end["absolute"]["median"] / 1000.0, 1),
        "lagBurdenRatioSspTwoFourFiveEnd": fmt_dec(clb_245_end["ratio_vs_hist"]["median"], 2),
        "lagBurdenRatioSspFiveEightFiveEnd": fmt_dec(clb_585_end["ratio_vs_hist"]["median"], 2),
        "lagBurdenRatioSspFiveEightFiveMov": fmt_dec(clb_585_mov["ratio_vs_hist"]["median"], 2),
        "reservoirPerLakeLagHist": fmt_dec(clb_res_hist["per_lake_median"], 1),
        "naturalPerLakeLagHist": fmt_dec(clb_nat_hist["per_lake_median"], 1),
        "reservoirPerLakeLagEnd": fmt_dec(clb_res_585["per_lake_median"], 1),
        "naturalPerLakeLagEnd": fmt_dec(clb_nat_585["per_lake_median"], 1),
        "reservoirPerLakeRatioHist": fmt_dec(clb_res_hist["per_lake_median"] / clb_nat_hist["per_lake_median"], 2),
        "reservoirPerLakeRatioEnd": fmt_dec(clb_res_585["per_lake_median"] / clb_nat_585["per_lake_median"], 2),

        # --- Stage 4 Watershed Restoration (R1/R2) & Mitigation Synergy ---
        "nTargetDisturbedLakes": fmt_int(wro["n_target_lakes"]),
        "nTargetWarmFlippedLakes": fmt_int(wro["n_warm_and_flipped_target_lakes"]),
        "meanDvegRonePp": fmt_dec(wro["mean_dveg_r1_target_pp"], 1),
        "meanDvegRtwoPp": fmt_dec(wro["mean_dveg_r2_target_pp"], 1),
        "rOneAllStormOffsetSspTwoFourFiveMidPct": fmt_dec(wro["scenarios"]["ssp245_mid"]["R1"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]["median"], 1),
        "rTwoAllStormOffsetSspTwoFourFiveMidPct": fmt_dec(wro["scenarios"]["ssp245_mid"]["R2"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]["median"], 1),
        "rTwoAllStormOffsetSspTwoFourFiveEndPct": fmt_dec(wro["scenarios"]["ssp245_end"]["R2"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]["median"], 1),
        "rTwoAllStormOffsetSspFiveEightFiveMidPct": fmt_dec(wro["scenarios"]["ssp585_mid"]["R2"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]["median"], 1),
        "rTwoAllStormOffsetSspFiveEightFiveEndPct": fmt_dec(wro["scenarios"]["ssp585_end"]["R2"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]["median"], 1),
        "rTwoCmpOnlyOffsetSspTwoFourFiveMidPct": fmt_dec(wro["scenarios"]["ssp245_mid"]["R2"]["extra_lag_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]["median"], 1),
        "rTwoCmpOnlyOffsetSspFiveEightFiveEndPct": fmt_dec(wro["scenarios"]["ssp585_end"]["R2"]["extra_lag_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]["median"], 1),
        "mitigationAloneCmpEndPct": fmt_dec(syn_end_cmp["mitigation_585_to_245_alone_pct"]["median"], 1),
        "synergyCmpEndPct": fmt_dec(syn_end_cmp["synergy_245_plus_r2_pct"]["median"], 1),
        "mitigationAloneAllStormEndPct": fmt_dec(syn_end_all["mitigation_585_to_245_alone_pct"]["median"], 1),
        "synergyAllStormEndPct": fmt_dec(syn_end_all["synergy_245_plus_r2_pct"]["median"], 1),
    }

    # Strict validation: every macro name must be pure ASCII letters [A-Za-z]+
    pat = re.compile(r"^[A-Za-z]+$")
    for k, v in macros.items():
        if not pat.match(k):
            raise ValueError(f"Illegal LaTeX macro name (must be purely alphabetic camelCase): {k}")
        if not isinstance(v, str) or len(v.strip()) == 0:
            raise ValueError(f"Empty macro value for {k}")
    return macros


def write_metrics_tex(macros: dict[str, str], out_path: Path) -> None:
    lines = [
        "% ==========================================================================",
        "% AUTO-GENERATED BY src/stage5_export_macros.py — DO NOT EDIT MANUALLY",
        f"% Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "% Source: outputs/stats_summary.json (Stages 0–4 verified pipeline outputs)",
        f"% Total verified quantitative macros: {len(macros)}",
        "% ==========================================================================",
        "",
    ]
    for name, val in macros.items():
        lines.append(rf"\newcommand{{\{name}}}{{{val}}}")
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("=== Stage 5 Module 1: Authoritative Stats Summary & LaTeX Macro Export ===", flush=True)

    s0 = load_json(OUTPUTS / "stage0_stats.json")
    s1_cal = load_json(OUTPUTS / "stage1_calibration_stats.json")
    s1_mech = load_json(OUTPUTS / "stage1_insitu_mechanism_stats.json")
    s2 = load_json(OUTPUTS / "stage2_matching_stats.json")
    s3a = load_json(OUTPUTS / "stage3a_diagnostic_stats.json")
    s3b = load_json(OUTPUTS / "stage3b_formal_stats.json")
    s4 = load_json(OUTPUTS / "stage4_cmip6_stats.json")

    audit = cross_validate_stages(s0, s1_cal, s1_mech, s2, s3a, s3b, s4)
    print(f"[Module 1] Cross-stage consistency audit PASSED ({audit['n_checks']}/{audit['n_checks']} checks).", flush=True)

    aux = compute_auxiliary_plot_tables(s3b, s4)
    macros = build_latex_macros(s0, s1_cal, s1_mech, s2, s3b, s4, aux)
    print(f"[Module 1] Validated {len(macros)} strictly alphabetic camelCase LaTeX macros.", flush=True)

    macros_path = MANUSCRIPT / "metrics_macros.tex"
    write_metrics_tex(macros, macros_path)

    # Assemble single authoritative compact stats_summary.json (excluding huge raw per-boot arrays)
    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_stages_verified": ["stage0", "stage1", "stage2", "stage3a", "stage3b", "stage4"],
        "cross_stage_consistency_audit": audit,
        "annual_compound_share_2002_2024": aux["annual_compound_share_2002_2024"],
        "stage0_pilot": {
            "sample": s0["specifications"]["q90_hw5"]["sample"],
            "covariate_balance": s0["specifications"]["q90_hw5"]["covariate_balance"],
            "calibration_a_fe": s0["specifications"]["q90_hw5"]["calibration_a_fe"],
            "calibration_b_survival_b1": {
                k: v for k, v in s0["specifications"]["q90_hw5"]["calibration_b_survival"]["B1_shocked_events"].items()
                if k != "surv_curves"
            },
        },
        "stage1_global_calibration_and_mechanism": {
            "calibration": s1_cal["calibration"],
            "era5_audit": s1_cal["era5_audit"],
            "insitu_chl_tss_mechanism": s1_mech["mechanism_check_stage0_events"],
            "gloria_cross_continental": s1_mech["gloria_cross_continental"],
        },
        "stage2_matching_and_sampling_audit": {
            "step1_icefree_optical": s2["step1_icefree_optical"],
            "step2_event_alignment": s2["step2_event_alignment"],
            "step3_panel_summary": s2["step3_panel_summary"],
            "coverage_breakdowns": s2["coverage_breakdowns"],
            "covariate_balance_smd": s2["covariate_balance_smd"],
            "caliper_precision": s2["caliper_precision"],
            "clear_sky_sampling_audit": s2["clear_sky_sampling_audit"],
            "gate_checks": s2["gate_checks"],
        },
        "stage3b_formal_modeling": {
            "sample_counts": s3b["sample_counts"],
            "module1_visible_calibration": s3b["module1_visible_calibration"],
            "module1_overlap_reconciliation": s3b["module1_overlap_reconciliation"],
            "module2_causal_twfe_did": {
                k: v for k, v in s3b["module2_causal_twfe_did"].items()
                if k != "global_specification_ladder"
            },
            "module3_thresholds_h2_reservoir": s3b["module3_thresholds_h2_reservoir"],
            "module4_survival_aft": s3b["module4_survival_aft"],
            "module5_sensitivity_matrix": s3b["module5_sensitivity_matrix"],
        },
        "stage4_cmip6_projections": {
            "n_lakes": s4["n_lakes"],
            "n_unique_nex_cells": s4["n_unique_nex_cells"],
            "n_gcms": s4["n_gcms"],
            "selected_gcms": s4["selected_gcms"],
            "per_gcm_summary": s4["per_gcm_summary"],
            "historical_validation_vs_era5": s4["historical_validation_vs_era5"],
            "coupled_stage3b_models": s4["coupled_stage3b_models"],
            "regime_crossing": s4["regime_crossing"],
            "compound_frequency_surge": s4["compound_frequency_surge"],
            "cumulative_lag_burden": s4["cumulative_lag_burden"],
            "watershed_restoration_offset": s4["watershed_restoration_offset"],
        },
        "latex_macros_count": len(macros),
        "latex_macros": macros,
    }

    summary_path = OUTPUTS / "stats_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[Module 1] Exported {summary_path} ({summary_path.stat().st_size/1024:.1f} KB) and "
        f"{macros_path} ({len(macros)} macros) in {time.time() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
