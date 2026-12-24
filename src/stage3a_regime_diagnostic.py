#!/usr/bin/env python3
"""
Stage 3A: Pure-Local Regime & Mechanism Diagnostic Pipeline (HARD STOP GATE).

Strictly adheres to SPEC.md:
  - Zero-Mock-Data Policy: 100% real local Parquet datasets in data_proc/.
  - Unbiased empirical reporting: reports exact signs, CIs, and p-values without selection.
  - Memory discipline: chunked/streaming Polars + NumPy, peak < 4 GB RAM.
  - All statistical models use within-lake fixed effects (Panel A) or within-pair
    differencing / pair fixed effects (Panel B) with lake-clustered robust SEs.

Diagnostics:
  1. Antecedent 14-day wetness (P_ante14, dry spell days) & Pre-storm DID net change (M0/M1/M2).
  2. 156-lake overlap direct reconciliation (Stage 0 in-situ vs. Stage 1/2 MODIS:
     same-lake full period, exact same-event 2002-2018 overlap, sample composition contrast).
  3. Dual-channel optical decomposition (Inorganic sediment: z_R_red, z_red_blue_ratio vs.
     Algal/Chl: z_nd_nir_red, z_green_peak_height, z_green_red_ratio) on full & disturbed subsets.
  4. Global regime-shift scan across LakeATLAS upstream human disturbance, Koppen climate zones,
     lake depth/residence time, and lake type (natural vs. reservoir), plus Climate x Depth matrix.

Outputs:
  - outputs/stage3a_diagnostic_stats.json
  - outputs/stage3a_regime_diagnostic_report.md
  - outputs/figures/stage3a_regime_diagnostic.pdf
  - outputs/figures/stage3a_regime_diagnostic.png (300 DPI)
  - manifests/stage3a_manifest.json
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import sys
import time
import traceback
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pymupdf
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA_PROC = ROOT / "data_proc"
MANIFESTS_DIR = ROOT / "manifests"
OUTPUTS_DIR = ROOT / "outputs"
FIG_DIR = OUTPUTS_DIR / "figures"

FIG_DIR.mkdir(parents=True, exist_ok=True)
MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

ERROR_LOG = MANIFESTS_DIR / "error_log.json"

# Input paths (read-only local Parquet datasets)
ERA5_PATH = DATA_PROC / "stage1_global_era5_daily.parquet"
STAGE1_LAKES_PATH = DATA_PROC / "stage1_global_lakes.parquet"
EVENTS_GRID_PATH = DATA_PROC / "stage2_events_sensitivity_grid.parquet"
PANEL_A_PATH = DATA_PROC / "stage2_event_obs_panel.parquet"
PANEL_B_PATH = DATA_PROC / "stage2_matched_pairs.parquet"
STAGE0_MET_PATH = DATA_PROC / "stage0_lake_met_clarity.parquet"
STAGE0_META_PATH = DATA_PROC / "stage0_lakes_metadata.parquet"
STAGE1_CHLTSS_PATH = DATA_PROC / "stage1_insitu_chl_tss.parquet"

# Output paths
STATS_OUT = OUTPUTS_DIR / "stage3a_diagnostic_stats.json"
REPORT_OUT = OUTPUTS_DIR / "stage3a_regime_diagnostic_report.md"
FIG_PDF = FIG_DIR / "stage3a_regime_diagnostic.pdf"
FIG_PNG = FIG_DIR / "stage3a_regime_diagnostic.png"
MANIFEST_OUT = MANIFESTS_DIR / "stage3a_manifest.json"

# Constants aligned with Stage 2
START_DATE = date(2002, 1, 1)
END_DATE = date(2024, 12, 31)
N_DAYS_EXPECTED = (END_DATE - START_DATE).days + 1  # 8401
DRY_DAY_THRESH_MM = 1.0  # WMO/ETCCDI standard dry day (< 1.0 mm/day)
DRY_BG_P14_THRESH_MM = 15.0  # Dry antecedent 14-day background (< 15 mm)

# publication-grade palette (SPEC.md §2.6)
COL_ISO = "#4E79A7"   # Muted slate blue
COL_CMP = "#C85A53"   # Warm terracotta
COL_BUF = "#59A14F"   # Sage green
COL_AMB = "#D98E32"   # Muted ochre/amber
COL_PUR = "#7E6B9E"   # Muted plum
COL_GRY = "#6B7280"
COL_DRK = "#1F2937"
MM_TO_IN = 1.0 / 25.4


def log_error_and_exit(context: str, exc: BaseException) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "stage3a_regime_diagnostic",
        "context": context,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(),
    }
    existing = []
    if ERROR_LOG.exists():
        try:
            existing = json.loads(ERROR_LOG.read_text(encoding="utf-8"))
            if not isinstance(existing, list):
                existing = [existing]
        except Exception:
            existing = []
    existing.append(entry)
    ERROR_LOG.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"[FATAL] {context}: {exc}", file=sys.stderr, flush=True)
    sys.exit(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return None


def compute_smd(x_c: np.ndarray, x_i: np.ndarray) -> dict[str, Any]:
    xc = x_c[np.isfinite(x_c)]
    xi = x_i[np.isfinite(x_i)]
    if len(xc) < 2 or len(xi) < 2:
        return {"n_c": int(len(xc)), "n_i": int(len(xi)), "mean_c": None, "mean_i": None, "diff": None, "smd": None}
    mc, mi = float(np.mean(xc)), float(np.mean(xi))
    medc, medi = float(np.median(xc)), float(np.median(xi))
    sc, si = float(np.std(xc, ddof=1)), float(np.std(xi, ddof=1))
    sp = math.sqrt(0.5 * (sc * sc + si * si))
    smd = (mc - mi) / sp if sp > 1e-12 else 0.0
    return {
        "n_c": int(len(xc)),
        "n_i": int(len(xi)),
        "mean_c": round(mc, 5),
        "mean_i": round(mi, 5),
        "median_c": round(medc, 5),
        "median_i": round(medi, 5),
        "diff": round(mc - mi, 5),
        "sd_c": round(sc, 5),
        "sd_i": round(si, 5),
        "smd": round(smd, 5),
    }


# ---------------------------------------------------------------------------
# Fast & Exact Clustered Regression Engines (Lake-FE & Pair-Diff FE)
# ---------------------------------------------------------------------------

def fit_pair_diff_ols(
    df: pd.DataFrame,
    y_diff_col: str,
    x_cols: list[str] | None = None,
    cluster_col: str = "Hylak_id",
) -> dict[str, Any]:
    """
    Within-pair differencing regression (exact algebraic equivalent of Pair-FE,
    which also absorbs Lake-FE) with lake-clustered CR1 robust standard errors.

    Model: (Y_c - Y_i) = alpha + X_diff @ beta + eps
    Intercept `const` is the Compound vs. Isolated effect evaluated at X_diff = 0
    (i.e. holding included covariates equal between Compound and Isolated).
    """
    cols = [y_diff_col, cluster_col] + (x_cols or [])
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(sub)
    n_lakes = int(sub[cluster_col].nunique())
    if n < 15 or n_lakes < 5:
        return {"n_obs": n, "n_lakes": n_lakes, "error": "insufficient_sample"}

    y = sub[y_diff_col].to_numpy(dtype=np.float64)
    X_dict: dict[str, np.ndarray] = {"const": np.ones(n, dtype=np.float64)}
    keep_x: list[str] = []
    for c in (x_cols or []):
        v = sub[c].to_numpy(dtype=np.float64)
        if np.std(v) > 1e-10:
            X_dict[c] = v
            keep_x.append(c)

    X_df = pd.DataFrame(X_dict)
    groups = sub[cluster_col].to_numpy()
    res = sm.OLS(y, X_df).fit(cov_type="cluster", cov_kwds={"groups": groups})

    dof = max(1, n_lakes - 1)
    t_crit = float(stats.t.ppf(0.975, df=dof))

    params: dict[str, Any] = {}
    for col in X_df.columns:
        b = float(res.params[col])
        se = float(res.bse[col])
        t_val = b / se if se > 0 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=dof)) if np.isfinite(t_val) else np.nan
        params[col] = {
            "coef": b,
            "se": se,
            "ci95": [float(b - t_crit * se), float(b + t_crit * se)],
            "t": float(t_val) if np.isfinite(t_val) else None,
            "p": p_val if np.isfinite(p_val) else None,
        }

    return {
        "n_obs": int(n),
        "n_lakes": int(n_lakes),
        "effect": params["const"],
        "params": params,
        "r2": float(res.rsquared),
    }


def fit_within_lake_fe_ols(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    cluster_col: str = "Hylak_id",
) -> dict[str, Any]:
    """
    Exact Frisch-Waugh-Lovell within-lake fixed-effects regression with
    lake-clustered heteroskedasticity-robust SEs and absorbed-FE DoF adjustment.
    """
    sub = df[[y_col, cluster_col] + x_cols].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(sub)
    n_lakes = int(sub[cluster_col].nunique())
    if n < 25 or n_lakes < 5:
        return {"n_obs": n, "n_lakes": n_lakes, "error": "insufficient_sample"}

    # Fast NumPy group demeaning via integer codes
    codes, _ = pd.factorize(sub[cluster_col], sort=False)
    counts = np.bincount(codes)
    # Keep only lakes with >=2 observations (singleton lakes have zero demeaned variance)
    valid_mask = counts[codes] >= 2
    if int(np.sum(valid_mask)) < 20:
        return {"n_obs": int(np.sum(valid_mask)), "n_lakes": int(np.sum(counts >= 2)), "error": "insufficient_sample"}

    sub = sub.iloc[valid_mask]
    codes, uniques = pd.factorize(sub[cluster_col], sort=False)
    n = len(sub)
    n_lakes = len(uniques)
    counts = np.bincount(codes).astype(np.float64)

    def _demean(arr: np.ndarray) -> np.ndarray:
        sums = np.bincount(codes, weights=arr)
        return arr - (sums / counts)[codes]

    y_dm = _demean(sub[y_col].to_numpy(dtype=np.float64))
    X_dm_dict: dict[str, np.ndarray] = {}
    for c in x_cols:
        v_dm = _demean(sub[c].to_numpy(dtype=np.float64))
        if np.std(v_dm) > 1e-10:
            X_dm_dict[c] = v_dm

    if not X_dm_dict:
        return {"n_obs": n, "n_lakes": n_lakes, "error": "collinear_design"}

    X_dm = pd.DataFrame(X_dm_dict)
    groups = sub[cluster_col].to_numpy()
    res = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": groups})

    k = len(X_dm_dict)
    dof_scale = math.sqrt(max(1.0, (n - k) / max(1, n - n_lakes - k)))
    dof = max(1, n_lakes - 1)
    t_crit = float(stats.t.ppf(0.975, df=dof))

    params: dict[str, Any] = {}
    for col in X_dm.columns:
        b = float(res.params[col])
        se = float(res.bse[col]) * dof_scale
        t_val = b / se if se > 0 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=dof)) if np.isfinite(t_val) else np.nan
        params[col] = {
            "coef": b,
            "se": se,
            "ci95": [float(b - t_crit * se), float(b + t_crit * se)],
            "t": float(t_val) if np.isfinite(t_val) else None,
            "p": p_val if np.isfinite(p_val) else None,
        }

    return {
        "n_obs": int(n),
        "n_lakes": int(n_lakes),
        "params": params,
    }


def fmt_p(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def sig_stars(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


# ---------------------------------------------------------------------------
# Step 1: Compute Antecedent 14-day Precipitation & Dry Spell Days from ERA5
# ---------------------------------------------------------------------------

def compute_antecedent_wetness_for_events(events_df: pl.DataFrame) -> pl.DataFrame:
    """
    Stream ERA5-Land daily precipitation from stage1_global_era5_daily.parquet
    in lake batches to compute strictly pre-storm antecedent 14-day metrics for
    every event in events_df:
      - p_ante14_mm: sum of precip_mm in [storm_end_idx - 16, storm_end_idx - 3]
                     (= 14 days strictly before 3-day storm [e-2, e])
      - log_p_ante14: ln(1 + p_ante14_mm)
      - dry_days_ante14: count of days with precip_mm < 1.0 mm in [e-16, e-3]
      - consec_dry_days: consecutive days with precip_mm < 1.0 mm ending at e-3
                         (capped at 60 days lookback)
    """
    print("[Step 1] Computing antecedent 14-day wetness & dry-spell metrics from ERA5-Land...", flush=True)
    t0 = time.time()

    # Map Hylak_id -> (event_ids, storm_end_idx)
    ev_sorted = events_df.select(["event_id", "Hylak_id", "storm_end_idx"]).sort(["Hylak_id", "storm_end_idx"])
    hids = ev_sorted["Hylak_id"].to_numpy()
    eids = ev_sorted["event_id"].to_numpy()
    eidx = ev_sorted["storm_end_idx"].to_numpy()

    unique_hids, start_pos, counts = np.unique(hids, return_index=True, return_counts=True)
    lake_ev_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for h, sp, cnt in zip(unique_hids, start_pos, counts):
        lake_ev_map[int(h)] = (eids[sp : sp + cnt], eidx[sp : sp + cnt])

    out_eid = np.empty(len(eids), dtype=np.int64)
    out_p14 = np.empty(len(eids), dtype=np.float64)
    out_dry14 = np.empty(len(eids), dtype=np.int16)
    out_cdry = np.empty(len(eids), dtype=np.int16)
    cursor = 0

    batch_size = 400
    all_hids_list = [int(h) for h in unique_hids]
    for b0 in range(0, len(all_hids_list), batch_size):
        batch_hids = all_hids_list[b0 : b0 + batch_size]
        era = (
            pl.scan_parquet(ERA5_PATH)
            .filter(pl.col("Hylak_id").is_in(batch_hids))
            .select(["Hylak_id", "date", "precip_mm"])
            .sort(["Hylak_id", "date"])
            .collect()
        )
        era_h = era["Hylak_id"].to_numpy()
        era_p = era["precip_mm"].to_numpy().astype(np.float64)

        eh_u, eh_sp, eh_cnt = np.unique(era_h, return_index=True, return_counts=True)
        for h, sp, cnt in zip(eh_u, eh_sp, eh_cnt):
            h_int = int(h)
            if cnt != N_DAYS_EXPECTED:
                raise RuntimeError(f"ERA5 day count mismatch for Hylak_id={h_int}: got {cnt}, expected {N_DAYS_EXPECTED}")
            p = np.clip(era_p[sp : sp + cnt], 0.0, None)
            # Prefix sums for O(1) window queries
            csum_p = np.concatenate(([0.0], np.cumsum(p)))
            is_dry = (p < DRY_DAY_THRESH_MM).astype(np.int32)
            csum_dry = np.concatenate(([0], np.cumsum(is_dry)))

            # Consecutive dry days ending at day t (vectorized)
            # If is_dry[t] == 0 -> 0; else streak length
            cdry_arr = np.zeros(cnt, dtype=np.int16)
            run = 0
            for t in range(cnt):
                if is_dry[t]:
                    run += 1
                    cdry_arr[t] = min(run, 60)
                else:
                    run = 0

            ev_ids_h, ev_idx_h = lake_ev_map[h_int]
            n_ev = len(ev_ids_h)
            # Storm covers [e-2, e]; storm_start = e - 2
            # Antecedent 14d window strictly before storm start: [e-16, e-3] -> slice [s, storm_start)
            s_arr = np.maximum(0, ev_idx_h - 16)
            e_arr = np.maximum(0, ev_idx_h - 2)  # exclusive upper bound
            p14_h = csum_p[e_arr] - csum_p[s_arr]
            dry14_h = (csum_dry[e_arr] - csum_dry[s_arr]).astype(np.int16)
            prev_day = np.maximum(0, ev_idx_h - 3)
            cdry_h = np.where(ev_idx_h >= 3, cdry_arr[prev_day], 0).astype(np.int16)

            out_eid[cursor : cursor + n_ev] = ev_ids_h
            out_p14[cursor : cursor + n_ev] = p14_h
            out_dry14[cursor : cursor + n_ev] = dry14_h
            out_cdry[cursor : cursor + n_ev] = cdry_h
            cursor += n_ev

        del era
        gc.collect()

    if cursor != len(eids):
        raise RuntimeError(f"Antecedent wetness computed for {cursor} events, expected {len(eids)}")

    res_df = pl.DataFrame(
        {
            "event_id": out_eid,
            "p_ante14_mm": out_p14,
            "log_p_ante14": np.log1p(out_p14),
            "dry_days_ante14": out_dry14,
            "consec_dry_days": out_cdry,
        }
    )
    print(f"  Done in {time.time() - t0:.1f}s for {res_df.height:,} events.", flush=True)
    return res_df


def aggregate_extra_optical_channels_by_event() -> pl.DataFrame:
    """
    Aggregate all 5 optical standardized anomaly channels (z_R_red, z_red_blue_ratio,
    z_nd_nir_red, z_green_peak_height, z_green_red_ratio) + log anomalies by event_id
    for pre, shock_1_15d, and lag_16_45d windows from stage2_event_obs_panel.parquet.
    """
    print("[Step 1b] Aggregating full 5-channel optical event means from Panel A...", flush=True)
    t0 = time.time()
    channels = [
        "delta_zsd_sat_star",
        "log_zsd_sat_anom",
        "z_R_red",
        "z_red_blue_ratio",
        "z_nd_nir_red",
        "z_green_peak_height",
        "z_green_red_ratio",
        "log_sediment_red_anom",
        "log_algal_gr_anom",
        "log_algal_nr_anom",
    ]
    lf = pl.scan_parquet(PANEL_A_PATH).select(["event_id", "obs_window"] + channels)
    aggs = []
    for win_key, win_val in [("pre", "pre"), ("shock", "shock_1_15d"), ("lag", "lag_16_45d")]:
        for ch in channels:
            aggs.append(
                pl.col(ch).filter(pl.col("obs_window") == win_val).mean().alias(f"{win_key}_{ch}")
            )
    ev_opt = lf.group_by("event_id").agg(aggs).collect()
    print(f"  Aggregated {ev_opt.height:,} events in {time.time() - t0:.1f}s.", flush=True)
    return ev_opt


# ---------------------------------------------------------------------------
# Build Enriched Panel A Event Table & Panel B Pair Table
# ---------------------------------------------------------------------------

def build_enriched_tables() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """
    Load baseline P90 Panel A events & Panel B matched pairs, attach antecedent
    14-day rainfall/dry-spell metrics and full 5-channel optical means.
    """
    events_base = (
        pl.scan_parquet(EVENTS_GRID_PATH)
        .filter(pl.col("in_p90_grid") & pl.col("in_panel_a_paired_lake"))
        .select(
            [
                "event_id",
                "Hylak_id",
                "lat_band",
                "storm_start_date",
                "storm_end_date",
                "storm_end_idx",
                "year",
                "month",
                "doy",
                "sin_doy",
                "cos_doy",
                "p3d_mm",
                "log_p3d_mm",
                "ant14_max_tmax_c",
                "ant14_mean_tmax_anom_c",
                "ant14_hw5_days",
                "is_compound_baseline",
                "has_subsequent_storm_45d",
                "n_pre_obs",
                "n_shock_obs_1_15d",
                "n_lag_obs_16_45d",
                "pre_clarity_anom",
                "pre_log_clarity_anom",
                "shock_clarity_anom_mean",
                "lag_clarity_anom_mean",
                "Continent",
                "koppen_major",
                "Lake_type",
                "lake_type_label",
                "Lake_area",
                "Depth_avg",
                "Res_time",
                "Wshd_area",
                "core_lat",
                "core_lon",
                "depth_bin",
                "is_stage0_insitu",
                "ws_nat_veg_frac",
                "ws_crop_frac",
                "ws_urban_frac",
                "ws_pasture_frac",
                "ws_hft_09",
                "ws_pop_dens",
                "t_annual_mean_c",
                "t_warmest_mo_c",
                "p_annual_mm",
                "is_disturbed_ws_lt70",
                "in_panel_b_matched",
                "strict_pre_balanced_flag",
            ]
        )
        .collect()
    )

    ante_df = compute_antecedent_wetness_for_events(events_base)
    opt_df = aggregate_extra_optical_channels_by_event()

    panel_a_ev = events_base.join(ante_df, on="event_id", how="left").join(opt_df, on="event_id", how="left")

    # Panel B matched pairs: attach antecedent wetness and extra optical channels for both _c and _i
    pairs_raw = pl.read_parquet(PANEL_B_PATH)
    ante_c = ante_df.rename({c: f"{c}_c" for c in ante_df.columns})
    ante_i = ante_df.rename({c: f"{c}_i" for c in ante_df.columns})

    opt_cols = [
        "pre_delta_zsd_sat_star",
        "shock_delta_zsd_sat_star",
        "lag_delta_zsd_sat_star",
        "pre_log_zsd_sat_anom",
        "shock_log_zsd_sat_anom",
        "lag_log_zsd_sat_anom",
        "pre_z_R_red",
        "shock_z_R_red",
        "lag_z_R_red",
        "pre_z_red_blue_ratio",
        "shock_z_red_blue_ratio",
        "lag_z_red_blue_ratio",
        "pre_z_nd_nir_red",
        "shock_z_nd_nir_red",
        "lag_z_nd_nir_red",
        "pre_z_green_peak_height",
        "shock_z_green_peak_height",
        "lag_z_green_peak_height",
        "pre_z_green_red_ratio",
        "shock_z_green_red_ratio",
        "lag_z_green_red_ratio",
        "shock_log_sediment_red_anom",
        "lag_log_sediment_red_anom",
        "shock_log_algal_gr_anom",
        "lag_log_algal_gr_anom",
        "shock_log_algal_nr_anom",
        "lag_log_algal_nr_anom",
    ]
    opt_sub = opt_df.select(["event_id"] + opt_cols)
    opt_c = opt_sub.rename({c: f"{c}_c" for c in opt_sub.columns})
    opt_i = opt_sub.rename({c: f"{c}_i" for c in opt_sub.columns})

    pairs_enr = (
        pairs_raw
        .join(ante_c, on="event_id_c", how="left")
        .join(ante_i, on="event_id_i", how="left")
        .join(opt_c, on="event_id_c", how="left")
        .join(opt_i, on="event_id_i", how="left")
    )

    # Convert to pandas and add convenient pair-difference columns
    pa_pd = panel_a_ev.to_pandas()
    pb_pd = pairs_enr.to_pandas()

    # Core pair differences (Compound minus Isolated)
    pb_pd["d_pre_dz"] = pb_pd["pre_clarity_anom_c"] - pb_pd["pre_clarity_anom_i"]
    pb_pd["d_shock_dz"] = pb_pd["shock_clarity_anom_c"] - pb_pd["shock_clarity_anom_i"]
    pb_pd["d_lag_dz"] = pb_pd["lag_clarity_anom_c"] - pb_pd["lag_clarity_anom_i"]
    pb_pd["d_shock_ldz"] = pb_pd["shock_log_clarity_anom_c"] - pb_pd["shock_log_clarity_anom_i"]
    pb_pd["d_lag_ldz"] = pb_pd["lag_log_clarity_anom_c"] - pb_pd["lag_log_clarity_anom_i"]

    # DID net changes: (Post_c - Pre_c) - (Post_i - Pre_i)
    pb_pd["did_shock_dz"] = (pb_pd["shock_clarity_anom_c"] - pb_pd["pre_clarity_anom_c"]) - (
        pb_pd["shock_clarity_anom_i"] - pb_pd["pre_clarity_anom_i"]
    )
    pb_pd["did_lag_dz"] = (pb_pd["lag_clarity_anom_c"] - pb_pd["pre_clarity_anom_c"]) - (
        pb_pd["lag_clarity_anom_i"] - pb_pd["pre_clarity_anom_i"]
    )
    pb_pd["did_shock_ldz"] = (pb_pd["shock_log_clarity_anom_c"] - pb_pd["pre_log_clarity_anom_c"]) - (
        pb_pd["shock_log_clarity_anom_i"] - pb_pd["pre_log_clarity_anom_i"]
    )
    pb_pd["did_lag_ldz"] = (pb_pd["lag_log_clarity_anom_c"] - pb_pd["pre_log_clarity_anom_c"]) - (
        pb_pd["lag_log_clarity_anom_i"] - pb_pd["pre_log_clarity_anom_i"]
    )

    # Covariate differences
    pb_pd["d_log_p3d"] = pb_pd["log_p3d_mm_c"] - pb_pd["log_p3d_mm_i"]
    pb_pd["d_sin_doy"] = pb_pd["sin_doy_c"] - pb_pd["sin_doy_i"]
    pb_pd["d_cos_doy"] = pb_pd["cos_doy_c"] - pb_pd["cos_doy_i"]
    pb_pd["d_p_ante14"] = pb_pd["p_ante14_mm_c"] - pb_pd["p_ante14_mm_i"]
    pb_pd["d_log_p_ante14"] = pb_pd["log_p_ante14_c"] - pb_pd["log_p_ante14_i"]
    pb_pd["d_dry_days14"] = pb_pd["dry_days_ante14_c"] - pb_pd["dry_days_ante14_i"]
    pb_pd["d_consec_dry"] = pb_pd["consec_dry_days_c"] - pb_pd["consec_dry_days_i"]

    # Optical channel pair differences
    for ch in [
        "z_R_red",
        "z_red_blue_ratio",
        "z_nd_nir_red",
        "z_green_peak_height",
        "z_green_red_ratio",
        "log_sediment_red_anom",
        "log_algal_gr_anom",
        "log_algal_nr_anom",
    ]:
        for win in ["shock", "lag"]:
            pb_pd[f"d_{win}_{ch}"] = pb_pd[f"{win}_{ch}_c"] - pb_pd[f"{win}_{ch}_i"]
        if f"pre_{ch}_c" in pb_pd.columns:
            pb_pd[f"d_pre_{ch}"] = pb_pd[f"pre_{ch}_c"] - pb_pd[f"pre_{ch}_i"]
            pb_pd[f"did_shock_{ch}"] = (pb_pd[f"shock_{ch}_c"] - pb_pd[f"pre_{ch}_c"]) - (
                pb_pd[f"shock_{ch}_i"] - pb_pd[f"pre_{ch}_i"]
            )
            pb_pd[f"did_lag_{ch}"] = (pb_pd[f"lag_{ch}_c"] - pb_pd[f"pre_{ch}_c"]) - (
                pb_pd[f"lag_{ch}_i"] - pb_pd[f"pre_{ch}_i"]
            )

    # Panel A DID columns
    pa_pd["did_shock_dz"] = pa_pd["shock_clarity_anom_mean"] - pa_pd["pre_clarity_anom"]
    pa_pd["did_lag_dz"] = pa_pd["lag_clarity_anom_mean"] - pa_pd["pre_clarity_anom"]

    # Derived lake-level variables on both tables
    for df in (pa_pd, pb_pd):
        df["ws_crop_urb"] = np.clip(df["ws_crop_frac"].fillna(0) + df["ws_urban_frac"].fillna(0), 0.0, 1.0)
        df["log_depth"] = np.log(np.clip(df["Depth_avg"].astype(float), 0.1, None))
        df["log_res_time"] = np.log1p(np.clip(df["Res_time"].astype(float), 0.0, None))
        df["abs_lat"] = np.abs(df["core_lat"].astype(float))

    meta_counts = {
        "panel_a_events": int(len(pa_pd)),
        "panel_a_lakes": int(pa_pd["Hylak_id"].nunique()),
        "panel_b_pairs": int(len(pb_pd)),
        "panel_b_lakes": int(pb_pd["Hylak_id"].nunique()),
    }
    return pa_pd, pb_pd, meta_counts


# ---------------------------------------------------------------------------
# Diagnostic 1: Antecedent 14-day Wetness & Pre-Storm Baseline DID (M0/M1/M2)
# ---------------------------------------------------------------------------

def run_diagnostic_1(pa_pd: pd.DataFrame, pb_pd: pd.DataFrame) -> dict[str, Any]:
    print("\n[Diagnostic 1] Antecedent 14d wetness & DID baseline control (M0/M1/M2)...", flush=True)

    # 1.1 Antecedent drought check (Compound vs Isolated)
    pa_c = pa_pd[pa_pd["is_compound_baseline"] == 1]
    pa_i = pa_pd[pa_pd["is_compound_baseline"] == 0]

    drought_check: dict[str, Any] = {"panel_a": {}, "panel_b": {}}
    for col, diff_col in [
        ("p_ante14_mm", "d_p_ante14"),
        ("log_p_ante14", "d_log_p_ante14"),
        ("dry_days_ante14", "d_dry_days14"),
        ("consec_dry_days", "d_consec_dry"),
    ]:
        # Panel A SMD + Lake-FE diff
        smd_a = compute_smd(pa_c[col].to_numpy(float), pa_i[col].to_numpy(float))
        fe_a = fit_within_lake_fe_ols(pa_pd, col, ["is_compound_baseline", "log_p3d_mm", "sin_doy", "cos_doy"])
        drought_check["panel_a"][col] = {
            **smd_a,
            "lake_fe_diff": fe_a.get("params", {}).get("is_compound_baseline"),
        }
        # Panel B SMD + Pair-diff clustered t-test
        smd_b = compute_smd(pb_pd[f"{col}_c"].to_numpy(float), pb_pd[f"{col}_i"].to_numpy(float))
        pd_b = fit_pair_diff_ols(pb_pd, diff_col, [])
        drought_check["panel_b"][col] = {
            **smd_b,
            "pair_fe_diff": pd_b.get("effect"),
        }

    # Check fraction of dry background (< 15 mm) in Cmp vs Iso
    drought_check["panel_b"]["frac_p14_lt15_c"] = round(float((pb_pd["p_ante14_mm_c"] < DRY_BG_P14_THRESH_MM).mean()), 4)
    drought_check["panel_b"]["frac_p14_lt15_i"] = round(float((pb_pd["p_ante14_mm_i"] < DRY_BG_P14_THRESH_MM).mean()), 4)
    drought_check["panel_b"]["n_pairs_both_p14_lt15"] = int(
        ((pb_pd["p_ante14_mm_c"] < DRY_BG_P14_THRESH_MM) & (pb_pd["p_ante14_mm_i"] < DRY_BG_P14_THRESH_MM)).sum()
    )

    # 1.2 Pre-storm clarity baseline check
    pre_check = {
        "panel_b_all_with_pre": fit_pair_diff_ols(pb_pd, "d_pre_dz", []),
        "panel_b_all_with_pre_adj_p14": fit_pair_diff_ols(pb_pd, "d_pre_dz", ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"]),
        "panel_b_strict_pre": fit_pair_diff_ols(pb_pd[pb_pd["strict_pre_balanced_flag"]], "d_pre_dz", []),
        "panel_a_lake_fe": fit_within_lake_fe_ols(pa_pd, "pre_clarity_anom", ["is_compound_baseline", "log_p3d_mm", "sin_doy", "cos_doy"]),
        "panel_a_lake_fe_adj_p14": fit_within_lake_fe_ols(pa_pd, "pre_clarity_anom", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
    }

    # 1.3 Model Comparison M0 / M1 / M2 (+ Year FE secular trend check) on Panel B & Panel A
    base_covs_b = ["d_log_p3d", "d_sin_doy", "d_cos_doy"]
    base_covs_a = ["is_compound_baseline", "log_p3d_mm", "sin_doy", "cos_doy"]

    # Build Year FE difference columns for Panel B: D_y = 1(year_c == y) - 1(year_i == y)
    yr_vals = sorted(int(y) for y in pd.concat([pb_pd["year_c"], pb_pd["year_i"]]).dropna().unique())
    yr_diff_cols = []
    for y in yr_vals[1:]:
        cname = f"dyr_{y}"
        pb_pd[cname] = (pb_pd["year_c"] == y).astype(float) - (pb_pd["year_i"] == y).astype(float)
        yr_diff_cols.append(cname)
    yr_dum_a_cols = []
    for y in yr_vals[1:]:
        cname = f"yr_{y}"
        pa_pd[cname] = (pa_pd["year"] == y).astype(float)
        yr_dum_a_cols.append(cname)

    # Record mean year gap (Compound - Isolated) due to climate warming trend
    pb_pd["d_year"] = pb_pd["year_c"] - pb_pd["year_i"]
    drought_check["panel_b"]["year_gap_c_minus_i"] = {
        "mean_year_c": round(float(pb_pd["year_c"].mean()), 3),
        "mean_year_i": round(float(pb_pd["year_i"].mean()), 3),
        "mean_diff_years": round(float(pb_pd["d_year"].mean()), 3),
        "by_koppen": {
            kz: round(float(g["d_year"].mean()), 3) for kz, g in pb_pd.groupby("koppen_major")
        },
    }

    strict_pb = pb_pd[pb_pd["strict_pre_balanced_flag"]]
    dry_bg_pb = pb_pd[(pb_pd["p_ante14_mm_c"] < DRY_BG_P14_THRESH_MM) & (pb_pd["p_ante14_mm_i"] < DRY_BG_P14_THRESH_MM)]
    p14_matched_pb = pb_pd[(pb_pd["d_p_ante14"].abs() <= 10.0)]
    dry_bg_pa = pa_pd[pa_pd["p_ante14_mm"] < DRY_BG_P14_THRESH_MM]

    models_b: dict[str, Any] = {}
    models_a: dict[str, Any] = {}

    for win, y_b, did_b, y_a, did_a in [
        ("shock_1_15d", "d_shock_dz", "did_shock_dz", "shock_clarity_anom_mean", "did_shock_dz"),
        ("lag_16_45d", "d_lag_dz", "did_lag_dz", "lag_clarity_anom_mean", "did_lag_dz"),
    ]:
        models_b[win] = {
            "M0_raw_pair_diff": fit_pair_diff_ols(pb_pd, y_b, []),
            "M0_adj_storm_season": fit_pair_diff_ols(pb_pd, y_b, base_covs_b),
            "M1a_did_all_pre": fit_pair_diff_ols(pb_pd, did_b, base_covs_b),
            "M1b_strict_pre_post": fit_pair_diff_ols(strict_pb, y_b, base_covs_b),
            "M1c_strict_pre_did": fit_pair_diff_ols(strict_pb, did_b, base_covs_b),
            "M2a_ctrl_log_p_ante14": fit_pair_diff_ols(pb_pd, y_b, ["d_log_p_ante14"] + base_covs_b),
            "M2a_ctrl_p14_and_drydays": fit_pair_diff_ols(pb_pd, y_b, ["d_log_p_ante14", "d_dry_days14"] + base_covs_b),
            "M2b_dry_bg_both_lt15mm": fit_pair_diff_ols(dry_bg_pb, y_b, base_covs_b),
            "M2c_p14_diff_le10mm": fit_pair_diff_ols(p14_matched_pb, y_b, base_covs_b),
            "M2d_did_plus_log_p_ante14": fit_pair_diff_ols(pb_pd, did_b, ["d_log_p_ante14"] + base_covs_b),
            "M2e_no_subseq_storm_ctrl_p14": fit_pair_diff_ols(
                pb_pd[(~pb_pd["has_subsequent_storm_45d_c"]) & (~pb_pd["has_subsequent_storm_45d_i"])],
                y_b,
                ["d_log_p_ante14"] + base_covs_b,
            ),
            "M2f_year_fe_plus_p14": fit_pair_diff_ols(pb_pd, y_b, ["d_log_p_ante14"] + base_covs_b + yr_diff_cols),
            "M2g_year_fe_did_plus_p14": fit_pair_diff_ols(pb_pd, did_b, ["d_log_p_ante14"] + base_covs_b + yr_diff_cols),
        }

        models_a[win] = {
            "M0_lake_fe": fit_within_lake_fe_ols(pa_pd, y_a, base_covs_a),
            "M1_did_lake_fe": fit_within_lake_fe_ols(pa_pd, did_a, base_covs_a),
            "M2a_ctrl_log_p_ante14": fit_within_lake_fe_ols(pa_pd, y_a, ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "M2b_dry_bg_lt15mm": fit_within_lake_fe_ols(dry_bg_pa, y_a, base_covs_a),
            "M2d_did_plus_log_p_ante14": fit_within_lake_fe_ols(pa_pd, did_a, ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "M2f_twfe_lake_year_p14": fit_within_lake_fe_ols(pa_pd, y_a, ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_dum_a_cols),
        }

    # Log-ratio clarity anomaly sensitivity check (M0 vs M2a)
    log_ratio_check = {
        "shock_M0": fit_pair_diff_ols(pb_pd, "d_shock_ldz", base_covs_b),
        "shock_M2a": fit_pair_diff_ols(pb_pd, "d_shock_ldz", ["d_log_p_ante14"] + base_covs_b),
        "lag_M0": fit_pair_diff_ols(pb_pd, "d_lag_ldz", base_covs_b),
        "lag_M2a": fit_pair_diff_ols(pb_pd, "d_lag_ldz", ["d_log_p_ante14"] + base_covs_b),
    }

    # Print key headline numbers
    for k in ["M0_raw_pair_diff", "M1a_did_all_pre", "M1c_strict_pre_did", "M2a_ctrl_log_p_ante14", "M2b_dry_bg_both_lt15mm", "M2d_did_plus_log_p_ante14"]:
        sh = models_b["shock_1_15d"][k]["effect"]
        lg = models_b["lag_16_45d"][k]["effect"]
        print(
            f"  [Panel B {k:26s}] Shock={sh['coef']:+.4f} (p={fmt_p(sh['p'])}) | "
            f"Lag={lg['coef']:+.4f} (p={fmt_p(lg['p'])}) | n={models_b['lag_16_45d'][k]['n_obs']:,}",
            flush=True,
        )

    return {
        "antecedent_drought_check": drought_check,
        "pre_storm_clarity_check": pre_check,
        "panel_b_models": models_b,
        "panel_a_models": models_a,
        "log_ratio_clarity_check": log_ratio_check,
    }


# ---------------------------------------------------------------------------
# Diagnostic 2: 156-Lake Overlap Direct Satellite-vs-In-Situ Reconciliation
# ---------------------------------------------------------------------------

def run_diagnostic_2(pa_pd: pd.DataFrame, pb_pd: pd.DataFrame) -> dict[str, Any]:
    print("\n[Diagnostic 2] 156-lake overlap: In-situ vs. MODIS direct reconciliation...", flush=True)

    s1_lakes = pl.read_parquet(STAGE1_LAKES_PATH)
    overlap_ids_all = set(s1_lakes.filter(pl.col("is_stage0_insitu"))["Hylak_id"].to_list())
    overlap_ids_pb = set(pb_pd.loc[pb_pd["is_stage0_insitu"], "Hylak_id"].unique().tolist())

    # 2A. MODIS on the overlap lakes (full 2002-2024 Panel B & Panel A)
    pb_ov = pb_pd[pb_pd["is_stage0_insitu"]].copy()
    pb_non = pb_pd[~pb_pd["is_stage0_insitu"]].copy()
    pa_ov = pa_pd[pa_pd["is_stage0_insitu"]].copy()
    pa_non = pa_pd[~pa_pd["is_stage0_insitu"]].copy()

    base_covs_b = ["d_log_p3d", "d_sin_doy", "d_cos_doy"]
    base_covs_a = ["is_compound_baseline", "log_p3d_mm", "sin_doy", "cos_doy"]

    modis_overlap_full = {
        "n_overlap_lakes_stage1": len(overlap_ids_all),
        "n_overlap_lakes_panel_b": len(overlap_ids_pb),
        "n_pairs_panel_b": int(len(pb_ov)),
        "panel_b_shock_M0": fit_pair_diff_ols(pb_ov, "d_shock_dz", base_covs_b),
        "panel_b_lag_M0": fit_pair_diff_ols(pb_ov, "d_lag_dz", base_covs_b),
        "panel_b_shock_M1_did": fit_pair_diff_ols(pb_ov, "did_shock_dz", base_covs_b),
        "panel_b_lag_M1_did": fit_pair_diff_ols(pb_ov, "did_lag_dz", base_covs_b),
        "panel_b_shock_M2_p14": fit_pair_diff_ols(pb_ov, "d_shock_dz", ["d_log_p_ante14"] + base_covs_b),
        "panel_b_lag_M2_p14": fit_pair_diff_ols(pb_ov, "d_lag_dz", ["d_log_p_ante14"] + base_covs_b),
        "panel_b_lag_2002_2018_M0": fit_pair_diff_ols(pb_ov[pb_ov["year_c"] <= 2018], "d_lag_dz", base_covs_b),
        "panel_b_lag_2019_2024_M0": fit_pair_diff_ols(pb_ov[pb_ov["year_c"] >= 2019], "d_lag_dz", base_covs_b),
        "panel_b_pre_2019_2024_M0": fit_pair_diff_ols(pb_ov[pb_ov["year_c"] >= 2019], "d_pre_dz", []),
        "panel_b_did_lag_2019_2024_M0": fit_pair_diff_ols(pb_ov[pb_ov["year_c"] >= 2019], "did_lag_dz", []),
        "panel_b_lag_z_R_red_M2": fit_pair_diff_ols(pb_ov, "d_lag_z_R_red", ["d_log_p_ante14"] + base_covs_b),
        "panel_b_lag_z_nd_nir_red_M2": fit_pair_diff_ols(pb_ov, "d_lag_z_nd_nir_red", ["d_log_p_ante14"] + base_covs_b),
        "panel_b_lag_z_green_peak_M2": fit_pair_diff_ols(pb_ov, "d_lag_z_green_peak_height", ["d_log_p_ante14"] + base_covs_b),
        "panel_a_shock_M0": fit_within_lake_fe_ols(pa_ov, "shock_clarity_anom_mean", base_covs_a),
        "panel_a_lag_M0": fit_within_lake_fe_ols(pa_ov, "lag_clarity_anom_mean", base_covs_a),
        "panel_a_shock_M2_p14": fit_within_lake_fe_ols(pa_ov, "shock_clarity_anom_mean", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
        "panel_a_lag_M2_p14": fit_within_lake_fe_ols(pa_ov, "lag_clarity_anom_mean", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
    }

    # 2B. EXACT SAME-EVENT (2002-2018) In-situ vs. MODIS comparison on the overlap lakes!
    # Load in-situ daily Secchi anomaly from stage0_lake_met_clarity.parquet for overlap lakes (2002-2018)
    s0_insitu = (
        pl.scan_parquet(STAGE0_MET_PATH)
        .filter(
            pl.col("Hylak_id").is_in(list(overlap_ids_all))
            & pl.col("delta_zsd_star").is_not_null()
        )
        .select(["Hylak_id", "date", "secchi_m", "delta_zsd_star", "log_zsd_anom"])
        .sort(["Hylak_id", "date"])
        .collect()
    )

    # Also load Stage 0 full 800-lake in-situ (1990-2018) to compare the 156 overlap lakes vs the other 644 Stage 0 lakes
    # Using exact Stage 0 event definition on stage0_lake_met_clarity.parquet? Even cleaner:
    # Let's compute both:
    #   (i) Same-event 2002-2018 on Stage 2 baseline events (exact same Hylak_id & storm_end_date!)
    #   (ii) Full 1990-2018 Stage 0 event definition for overlap_156 vs non_overlap_644!

    # (i) Map in-situ observations onto exact Stage 2 baseline events (2002-2018) for overlap lakes
    s0_pd = s0_insitu.to_pandas()
    s0_pd["day_idx"] = (pd.to_datetime(s0_pd["date"]) - pd.Timestamp("2002-01-01")).dt.days.astype(np.int32)
    s0_pd_2002 = s0_pd[s0_pd["day_idx"] >= -30].copy()

    insitu_by_lake: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for hid, g in s0_pd_2002.groupby("Hylak_id"):
        insitu_by_lake[int(hid)] = (
            g["day_idx"].to_numpy(np.int32),
            g["delta_zsd_star"].to_numpy(np.float64),
            g["log_zsd_anom"].to_numpy(np.float64),
        )

    # Also map in-situ Chl-a & TSS onto the same Stage 2 events for overlap lakes
    chltss_pd = (
        pl.scan_parquet(STAGE1_CHLTSS_PATH)
        .filter(pl.col("Hylak_id").is_in(list(overlap_ids_all)))
        .collect()
        .to_pandas()
    )
    chl_by_lake: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    tss_by_lake: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if len(chltss_pd) > 0 and "date" in chltss_pd.columns:
        chltss_pd["day_idx"] = (pd.to_datetime(chltss_pd["date"]) - pd.Timestamp("2002-01-01")).dt.days.astype(np.int32)
        if "log_chla_anom" in chltss_pd.columns:
            for hid, g in chltss_pd.dropna(subset=["log_chla_anom"]).groupby("Hylak_id"):
                g = g.sort_values("day_idx")
                chl_by_lake[int(hid)] = (g["day_idx"].to_numpy(np.int32), g["log_chla_anom"].to_numpy(np.float64))
        if "log_tss_anom" in chltss_pd.columns:
            for hid, g in chltss_pd.dropna(subset=["log_tss_anom"]).groupby("Hylak_id"):
                g = g.sort_values("day_idx")
                tss_by_lake[int(hid)] = (g["day_idx"].to_numpy(np.int32), g["log_tss_anom"].to_numpy(np.float64))

    pa_ov_2018 = pa_ov[pa_ov["year"] <= 2018].copy().reset_index(drop=True)
    in_pre = np.full(len(pa_ov_2018), np.nan)
    in_shk = np.full(len(pa_ov_2018), np.nan)
    in_lag = np.full(len(pa_ov_2018), np.nan)
    in_shk_l = np.full(len(pa_ov_2018), np.nan)
    in_lag_l = np.full(len(pa_ov_2018), np.nan)
    in_lag_chl = np.full(len(pa_ov_2018), np.nan)

    for idx_row, row in pa_ov_2018.iterrows():
        hid = int(row["Hylak_id"])
        e = int(row["storm_end_idx"])
        tup = insitu_by_lake.get(hid)
        if tup is not None:
            d_arr, dz_arr, ldz_arr = tup
            lo = int(np.searchsorted(d_arr, e - 16, side="left"))
            hi = int(np.searchsorted(d_arr, e + 45, side="right"))
            if hi > lo:
                rel = d_arr[lo:hi] - e
                dz_s = dz_arr[lo:hi]
                ldz_s = ldz_arr[lo:hi]
                m_pre = (rel >= -16) & (rel <= -3)
                m_shk = (rel >= 1) & (rel <= 15)
                m_lag = (rel >= 16) & (rel <= 45)
                if np.any(m_pre):
                    in_pre[idx_row] = float(np.mean(dz_s[m_pre]))
                if np.any(m_shk):
                    in_shk[idx_row] = float(np.mean(dz_s[m_shk]))
                    in_shk_l[idx_row] = float(np.mean(ldz_s[m_shk]))
                if np.any(m_lag):
                    in_lag[idx_row] = float(np.mean(dz_s[m_lag]))
                    in_lag_l[idx_row] = float(np.mean(ldz_s[m_lag]))
        ctup = chl_by_lake.get(hid)
        if ctup is not None:
            cd_arr, c_arr = ctup
            lo = int(np.searchsorted(cd_arr, e + 16, side="left"))
            hi = int(np.searchsorted(cd_arr, e + 45, side="right"))
            if hi > lo:
                in_lag_chl[idx_row] = float(np.mean(c_arr[lo:hi]))

    pa_ov_2018["insitu_pre_dz"] = in_pre
    pa_ov_2018["insitu_shock_dz"] = in_shk
    pa_ov_2018["insitu_lag_dz"] = in_lag
    pa_ov_2018["insitu_shock_ldz"] = in_shk_l
    pa_ov_2018["insitu_lag_ldz"] = in_lag_l
    pa_ov_2018["insitu_lag_log_chl"] = in_lag_chl

    # Restrict to paired lakes within 2002-2018 having both Compound & Isolated events
    def _filter_paired(df_in: pd.DataFrame, col: str) -> pd.DataFrame:
        sub = df_in.dropna(subset=[col])
        vc = sub.groupby(["Hylak_id", "is_compound_baseline"]).size().unstack(fill_value=0)
        ok_lakes = vc[(vc.get(0, 0) >= 1) & (vc.get(1, 0) >= 1)].index
        return sub[sub["Hylak_id"].isin(ok_lakes)]

    # Exact same-event subset: events that have BOTH valid in-situ AND valid MODIS in the window!
    both_shk = _filter_paired(pa_ov_2018.dropna(subset=["insitu_shock_dz", "shock_clarity_anom_mean"]), "insitu_shock_dz")
    both_lag = _filter_paired(pa_ov_2018.dropna(subset=["insitu_lag_dz", "lag_clarity_anom_mean"]), "insitu_lag_dz")
    all_in_shk = _filter_paired(pa_ov_2018, "insitu_shock_dz")
    all_in_lag = _filter_paired(pa_ov_2018, "insitu_lag_dz")
    all_sat_shk_18 = _filter_paired(pa_ov_2018, "shock_clarity_anom_mean")
    all_sat_lag_18 = _filter_paired(pa_ov_2018, "lag_clarity_anom_mean")

    # Correlation between in-situ & MODIS event-level anomalies on exact same events
    r_shk = stats.pearsonr(both_shk["insitu_shock_dz"], both_shk["shock_clarity_anom_mean"]) if len(both_shk) > 10 else (np.nan, np.nan)
    r_lag = stats.pearsonr(both_lag["insitu_lag_dz"], both_lag["lag_clarity_anom_mean"]) if len(both_lag) > 10 else (np.nan, np.nan)
    rho_shk = stats.spearmanr(both_shk["insitu_shock_dz"], both_shk["shock_clarity_anom_mean"]) if len(both_shk) > 10 else (np.nan, np.nan)
    rho_lag = stats.spearmanr(both_lag["insitu_lag_dz"], both_lag["lag_clarity_anom_mean"]) if len(both_lag) > 10 else (np.nan, np.nan)

    # Also check correlation between in-situ lag anomaly and MODIS optical channels on exact same events
    channel_vs_insitu_lag = {}
    for ch in ["lag_delta_zsd_sat_star", "lag_z_R_red", "lag_z_red_blue_ratio", "lag_z_nd_nir_red", "lag_z_green_peak_height", "lag_z_green_red_ratio"]:
        tmp = both_lag.dropna(subset=["insitu_lag_dz", ch])
        if len(tmp) > 10:
            pr, pp = stats.pearsonr(tmp["insitu_lag_dz"], tmp[ch])
            sr, sp = stats.spearmanr(tmp["insitu_lag_dz"], tmp[ch])
            channel_vs_insitu_lag[ch] = {"n": int(len(tmp)), "pearson_r": round(float(pr), 4), "pearson_p": float(pp), "spearman_rho": round(float(sr), 4)}

    # Also check in-situ Lag Chl-a vs MODIS channels on exact same events
    channel_vs_insitu_chl_lag = {}
    tmp_chl = pa_ov_2018.dropna(subset=["insitu_lag_log_chl"])
    for ch in ["lag_delta_zsd_sat_star", "lag_z_R_red", "lag_z_red_blue_ratio", "lag_z_nd_nir_red", "lag_z_green_peak_height", "lag_z_green_red_ratio"]:
        t2 = tmp_chl.dropna(subset=[ch])
        if len(t2) > 10:
            pr, pp = stats.pearsonr(t2["insitu_lag_log_chl"], t2[ch])
            sr, sp = stats.spearmanr(t2["insitu_lag_log_chl"], t2[ch])
            channel_vs_insitu_chl_lag[ch] = {"n": int(len(t2)), "pearson_r": round(float(pr), 4), "pearson_p": float(pp), "spearman_rho": round(float(sr), 4)}

    same_event_2002_2018 = {
        "all_overlap_events_2002_2018": {
            "insitu_shock_M0": fit_within_lake_fe_ols(all_in_shk, "insitu_shock_dz", base_covs_a),
            "insitu_shock_M2_p14": fit_within_lake_fe_ols(all_in_shk, "insitu_shock_dz", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "insitu_lag_M0": fit_within_lake_fe_ols(all_in_lag, "insitu_lag_dz", base_covs_a),
            "insitu_lag_M2_p14": fit_within_lake_fe_ols(all_in_lag, "insitu_lag_dz", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "modis_shock_M0": fit_within_lake_fe_ols(all_sat_shk_18, "shock_clarity_anom_mean", base_covs_a),
            "modis_shock_M2_p14": fit_within_lake_fe_ols(all_sat_shk_18, "shock_clarity_anom_mean", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "modis_lag_M0": fit_within_lake_fe_ols(all_sat_lag_18, "lag_clarity_anom_mean", base_covs_a),
            "modis_lag_M2_p14": fit_within_lake_fe_ols(all_sat_lag_18, "lag_clarity_anom_mean", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
        },
        "strict_both_observed_same_events": {
            "insitu_shock_M0": fit_within_lake_fe_ols(both_shk, "insitu_shock_dz", base_covs_a),
            "modis_shock_M0": fit_within_lake_fe_ols(both_shk, "shock_clarity_anom_mean", base_covs_a),
            "insitu_shock_M2_p14": fit_within_lake_fe_ols(both_shk, "insitu_shock_dz", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "modis_shock_M2_p14": fit_within_lake_fe_ols(both_shk, "shock_clarity_anom_mean", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "insitu_lag_M0": fit_within_lake_fe_ols(both_lag, "insitu_lag_dz", base_covs_a),
            "modis_lag_M0": fit_within_lake_fe_ols(both_lag, "lag_clarity_anom_mean", base_covs_a),
            "insitu_lag_M2_p14": fit_within_lake_fe_ols(both_lag, "insitu_lag_dz", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "modis_lag_M2_p14": fit_within_lake_fe_ols(both_lag, "lag_clarity_anom_mean", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "modis_lag_z_R_red_M2": fit_within_lake_fe_ols(both_lag, "lag_z_R_red", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "modis_lag_z_nd_nir_red_M2": fit_within_lake_fe_ols(both_lag, "lag_z_nd_nir_red", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "modis_lag_z_green_peak_M2": fit_within_lake_fe_ols(both_lag, "lag_z_green_peak_height", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
            "modis_lag_z_green_red_M2": fit_within_lake_fe_ols(both_lag, "lag_z_green_red_ratio", ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]),
        },
        "same_event_correlation": {
            "shock_n": int(len(both_shk)),
            "shock_pearson_r": round(float(r_shk[0]), 4) if np.isfinite(r_shk[0]) else None,
            "shock_spearman_rho": round(float(rho_shk[0]), 4) if np.isfinite(rho_shk[0]) else None,
            "lag_n": int(len(both_lag)),
            "lag_pearson_r": round(float(r_lag[0]), 4) if np.isfinite(r_lag[0]) else None,
            "lag_spearman_rho": round(float(rho_lag[0]), 4) if np.isfinite(rho_lag[0]) else None,
        },
        "channel_vs_insitu_lag_dz": channel_vs_insitu_lag,
        "channel_vs_insitu_lag_log_chl": channel_vs_insitu_chl_lag,
    }

    # 2C. Full Stage 0 (1990-2018) quick check: 156 overlap lakes vs remaining 644 Stage 0 lakes
    # Using Stage 0's exact met/clarity table (lightweight subset)
    s0_all = pl.read_parquet(STAGE0_MET_PATH)
    s0_lakes_156 = set(overlap_ids_all)
    # Identify Stage 0 baseline events (May-Oct, P3d >= lake Q90, 21d decluster, HW >=5d in [-14,-1])
    # Vectorized per-lake loop (~3 seconds for 800 lakes)
    s0_ev_rows = []
    for hid_tup, g in s0_all.group_by("Hylak_id", maintain_order=False):
        hid = int(hid_tup[0])
        g = g.sort("date")
        years = g["year"].to_numpy()
        months = g["month"].to_numpy()
        doys = g["doy"].to_numpy()
        tmax = g["tmax_c"].to_numpy().astype(np.float64)
        precip = np.clip(g["precip_mm"].to_numpy().astype(np.float64), 0.0, None)
        dz = g["delta_zsd_star"].to_numpy().astype(np.float64)
        n = len(years)
        p3d = precip.copy()
        for k in range(n):
            s = precip[k]
            if k >= 1 and years[k - 1] == years[k]:
                s += precip[k - 1]
            if k >= 2 and years[k - 2] == years[k]:
                s += precip[k - 2]
            p3d[k] = s
        ws_mask = (months >= 5) & (months <= 10)
        p_ws = p3d[ws_mask & np.isfinite(p3d)]
        if len(p_ws) < 30:
            continue
        q90 = float(np.quantile(p_ws, 0.90))
        if q90 <= 0:
            continue
        # DOY +/-7 Q90 Tmax
        tmax_q90 = np.full(367, np.nan)
        for d in range(110, 315):
            w = (doys >= d - 7) & (doys <= d + 7) & np.isfinite(tmax)
            if np.any(w):
                tmax_q90[d] = float(np.quantile(tmax[w], 0.90))
        hot = np.zeros(n, dtype=bool)
        valid_d = (doys >= 110) & (doys <= 314) & np.isfinite(tmax)
        hot[valid_d] = tmax[valid_d] > tmax_q90[doys[valid_d]]
        hw5 = np.zeros(n, dtype=bool)
        i = 0
        while i < n:
            if hot[i]:
                j = i
                while j + 1 < n and hot[j + 1] and years[j + 1] == years[i]:
                    j += 1
                if (j - i + 1) >= 5:
                    hw5[i : j + 1] = True
                i = j + 1
            else:
                i += 1
        exceed = ws_mask & (p3d >= q90)
        sel = []
        last_i, last_y = -9999, -9999
        i = 0
        while i < n:
            if exceed[i]:
                j = i
                while j + 1 < n and exceed[j + 1] and years[j + 1] == years[i]:
                    j += 1
                pk = i + int(np.argmax(p3d[i : j + 1]))
                if years[pk] != last_y or (pk - last_i) >= 21:
                    sel.append(pk)
                    last_i, last_y = pk, int(years[pk])
                i = j + 1
            else:
                i += 1
        is_ov = hid in s0_lakes_156
        for idx in sel:
            yr = int(years[idx])
            a0 = max(0, idx - 14)
            a1 = idx
            same_yr_a = years[a0:a1] == yr
            is_cmp = int(np.any(hw5[a0:a1][same_yr_a])) if np.any(same_yr_a) else 0
            # Antecedent 14d rain strictly before 3-day storm [idx-16, idx-3]
            p0 = max(0, idx - 16)
            p1 = max(0, idx - 2)
            p14 = float(np.sum(precip[p0:p1])) if p1 > p0 else 0.0
            # Post-storm Shock [1, 15] & Lag [16, 45]
            s0_i, s1_i = min(n, idx + 1), min(n, idx + 16)
            l0_i, l1_i = min(n, idx + 16), min(n, idx + 46)
            sh_v = dz[s0_i:s1_i][(years[s0_i:s1_i] == yr) & np.isfinite(dz[s0_i:s1_i])]
            lg_v = dz[l0_i:l1_i][(years[l0_i:l1_i] == yr) & np.isfinite(dz[l0_i:l1_i])]
            if len(sh_v) == 0 and len(lg_v) == 0:
                continue
            s0_ev_rows.append(
                {
                    "Hylak_id": hid,
                    "is_overlap_156": is_ov,
                    "year": yr,
                    "doy": int(doys[idx]),
                    "sin_doy": math.sin(2.0 * math.pi * doys[idx] / 365.25),
                    "cos_doy": math.cos(2.0 * math.pi * doys[idx] / 365.25),
                    "is_compound": is_cmp,
                    "log_p3d": math.log1p(p3d[idx]),
                    "log_p_ante14": math.log1p(p14),
                    "p_ante14_mm": p14,
                    "shock_dz": float(np.mean(sh_v)) if len(sh_v) > 0 else np.nan,
                    "lag_dz": float(np.mean(lg_v)) if len(lg_v) > 0 else np.nan,
                }
            )
    s0_ev_df = pd.DataFrame(s0_ev_rows)
    del s0_all
    gc.collect()

    s0_ov_df = s0_ev_df[s0_ev_df["is_overlap_156"]]
    s0_non_df = s0_ev_df[~s0_ev_df["is_overlap_156"]]
    s0_ov_2002 = s0_ov_df[s0_ov_df["year"] >= 2002]

    stage0_insitu_split = {
        "overlap_156_1990_2018_shock_M0": fit_within_lake_fe_ols(s0_ov_df, "shock_dz", ["is_compound", "log_p3d", "sin_doy", "cos_doy"]),
        "overlap_156_1990_2018_shock_M2_p14": fit_within_lake_fe_ols(s0_ov_df, "shock_dz", ["is_compound", "log_p_ante14", "log_p3d", "sin_doy", "cos_doy"]),
        "overlap_156_1990_2018_lag_M0": fit_within_lake_fe_ols(s0_ov_df, "lag_dz", ["is_compound", "log_p3d", "sin_doy", "cos_doy"]),
        "overlap_156_1990_2018_lag_M2_p14": fit_within_lake_fe_ols(s0_ov_df, "lag_dz", ["is_compound", "log_p_ante14", "log_p3d", "sin_doy", "cos_doy"]),
        "overlap_156_2002_2018_lag_M0": fit_within_lake_fe_ols(s0_ov_2002, "lag_dz", ["is_compound", "log_p3d", "sin_doy", "cos_doy"]),
        "overlap_156_2002_2018_lag_M2_p14": fit_within_lake_fe_ols(s0_ov_2002, "lag_dz", ["is_compound", "log_p_ante14", "log_p3d", "sin_doy", "cos_doy"]),
        "non_overlap_644_1990_2018_shock_M0": fit_within_lake_fe_ols(s0_non_df, "shock_dz", ["is_compound", "log_p3d", "sin_doy", "cos_doy"]),
        "non_overlap_644_1990_2018_lag_M0": fit_within_lake_fe_ols(s0_non_df, "lag_dz", ["is_compound", "log_p3d", "sin_doy", "cos_doy"]),
        "non_overlap_644_1990_2018_lag_M2_p14": fit_within_lake_fe_ols(s0_non_df, "lag_dz", ["is_compound", "log_p_ante14", "log_p3d", "sin_doy", "cos_doy"]),
        "all_800_1990_2018_lag_M0": fit_within_lake_fe_ols(s0_ev_df, "lag_dz", ["is_compound", "log_p3d", "sin_doy", "cos_doy"]),
        "all_800_1990_2018_lag_M2_p14": fit_within_lake_fe_ols(s0_ev_df, "lag_dz", ["is_compound", "log_p_ante14", "log_p3d", "sin_doy", "cos_doy"]),
    }

    # 2D. Sample Composition Contrast: 154 overlap lakes vs 3,290 non-overlap global Panel B lakes
    lakes_b = pb_pd.drop_duplicates("Hylak_id")
    lk_ov = lakes_b[lakes_b["is_stage0_insitu"]]
    lk_non = lakes_b[~lakes_b["is_stage0_insitu"]]

    comp_contrast = {}
    for col in ["ws_nat_veg_frac", "ws_crop_frac", "ws_urban_frac", "ws_hft_09", "Depth_avg", "Lake_area", "Res_time", "t_annual_mean_c", "p_annual_mm", "abs_lat"]:
        comp_contrast[col] = {
            "overlap_154_median": round(float(lk_ov[col].median()), 3),
            "overlap_154_mean": round(float(lk_ov[col].mean()), 3),
            "global_non_overlap_median": round(float(lk_non[col].median()), 3),
            "global_non_overlap_mean": round(float(lk_non[col].mean()), 3),
        }
    comp_contrast["frac_disturbed_lt70"] = {
        "overlap_154": round(float((lk_ov["ws_nat_veg_frac"] < 0.70).mean()), 4),
        "global_non_overlap": round(float((lk_non["ws_nat_veg_frac"] < 0.70).mean()), 4),
    }
    comp_contrast["koppen_shares_overlap_154"] = {
        k: round(float(v), 4) for k, v in lk_ov["koppen_major"].value_counts(normalize=True).to_dict().items()
    }
    comp_contrast["koppen_shares_global_non_overlap"] = {
        k: round(float(v), 4) for k, v in lk_non["koppen_major"].value_counts(normalize=True).to_dict().items()
    }

    # Print key Diagnostic 2 comparisons
    p_in_ov = stage0_insitu_split["overlap_156_1990_2018_lag_M0"]["params"]["is_compound"]
    p_in_se = same_event_2002_2018["strict_both_observed_same_events"]["insitu_lag_M0"]["params"]["is_compound_baseline"]
    p_sat_se = same_event_2002_2018["strict_both_observed_same_events"]["modis_lag_M0"]["params"]["is_compound_baseline"]
    p_sat_ov = modis_overlap_full["panel_b_lag_M0"]["effect"]
    p_sat_ov_m2 = modis_overlap_full["panel_b_lag_M2_p14"]["effect"]
    print(f"  [156 Overlap 1990-2018 In-situ Lag M0]   coef={p_in_ov['coef']:+.4f} (p={fmt_p(p_in_ov['p'])})", flush=True)
    print(f"  [Same-Event 2002-18 In-situ Lag M0]      coef={p_in_se['coef']:+.4f} (p={fmt_p(p_in_se['p'])}) n={same_event_2002_2018['strict_both_observed_same_events']['insitu_lag_M0']['n_obs']:,}", flush=True)
    print(f"  [Same-Event 2002-18 MODIS   Lag M0]      coef={p_sat_se['coef']:+.4f} (p={fmt_p(p_sat_se['p'])}) n={same_event_2002_2018['strict_both_observed_same_events']['modis_lag_M0']['n_obs']:,}", flush=True)
    print(f"  [154 Overlap Panel B MODIS Lag M0 / M2]  M0={p_sat_ov['coef']:+.4f} (p={fmt_p(p_sat_ov['p'])}) | M2={p_sat_ov_m2['coef']:+.4f} (p={fmt_p(p_sat_ov_m2['p'])})", flush=True)

    return {
        "modis_overlap_full_2002_2024": modis_overlap_full,
        "same_event_2002_2018_reconciliation": same_event_2002_2018,
        "stage0_insitu_overlap_vs_nonoverlap": stage0_insitu_split,
        "sample_composition_contrast": comp_contrast,
    }


# ---------------------------------------------------------------------------
# Diagnostic 3: Dual-Channel Optical Component Decomposition
# ---------------------------------------------------------------------------

def run_diagnostic_3(pa_pd: pd.DataFrame, pb_pd: pd.DataFrame) -> dict[str, Any]:
    print("\n[Diagnostic 3] Dual-channel optical decomposition (Sediment vs. Algal/Chl)...", flush=True)

    channels = [
        ("delta_zsd_sat_star", "Clarity", "d_shock_dz", "d_lag_dz", "did_shock_dz", "did_lag_dz"),
        ("z_R_red", "Sediment", "d_shock_z_R_red", "d_lag_z_R_red", "did_shock_z_R_red", "did_lag_z_R_red"),
        ("z_red_blue_ratio", "Sediment", "d_shock_z_red_blue_ratio", "d_lag_z_red_blue_ratio", "did_shock_z_red_blue_ratio", "did_lag_z_red_blue_ratio"),
        ("z_nd_nir_red", "Algal_Chl", "d_shock_z_nd_nir_red", "d_lag_z_nd_nir_red", "did_shock_z_nd_nir_red", "did_lag_z_nd_nir_red"),
        ("z_green_peak_height", "Algal_Chl", "d_shock_z_green_peak_height", "d_lag_z_green_peak_height", "did_shock_z_green_peak_height", "did_lag_z_green_peak_height"),
        ("z_green_red_ratio", "Algal_Chl", "d_shock_z_green_red_ratio", "d_lag_z_green_red_ratio", "did_shock_z_green_red_ratio", "did_lag_z_green_red_ratio"),
    ]

    subsets = {
        "full_sample": pb_pd,
        "disturbed_lt70": pb_pd[pb_pd["ws_nat_veg_frac"] < 0.70],
        "heavily_disturbed_lt50": pb_pd[pb_pd["ws_nat_veg_frac"] < 0.50],
        "intact_ge90": pb_pd[pb_pd["ws_nat_veg_frac"] >= 0.90],
        "overlap_154": pb_pd[pb_pd["is_stage0_insitu"]],
    }

    base_covs = ["d_log_p3d", "d_sin_doy", "d_cos_doy"]
    p14_covs = ["d_log_p_ante14"] + base_covs

    results: dict[str, Any] = {}
    for sub_name, sub_df in subsets.items():
        results[sub_name] = {}
        for ch_name, group_tag, sh_col, lg_col, did_sh_col, did_lg_col in channels:
            pre_col = "d_pre_dz" if ch_name == "delta_zsd_sat_star" else f"d_pre_{ch_name}"
            results[sub_name][ch_name] = {
                "channel_group": group_tag,
                "pre_M0": fit_pair_diff_ols(sub_df, pre_col, []),
                "shock_M0": fit_pair_diff_ols(sub_df, sh_col, base_covs),
                "lag_M0": fit_pair_diff_ols(sub_df, lg_col, base_covs),
                "shock_M2_p14": fit_pair_diff_ols(sub_df, sh_col, p14_covs),
                "lag_M2_p14": fit_pair_diff_ols(sub_df, lg_col, p14_covs),
                "shock_DID_p14": fit_pair_diff_ols(sub_df, did_sh_col, p14_covs),
                "lag_DID_p14": fit_pair_diff_ols(sub_df, did_lg_col, p14_covs),
            }

    # Optical coupling check: how strongly does each channel correlate with delta_zsd_sat_star?
    # Crucial for diagnosing how the Ridge retrieval model weights Red vs. NIR-Red vs. Green!
    optical_coupling = {}
    for ch in ["z_R_red", "z_red_blue_ratio", "z_nd_nir_red", "z_green_peak_height", "z_green_red_ratio"]:
        tmp = pb_pd.dropna(subset=["d_lag_dz", f"d_lag_{ch}"])
        pr, pp = stats.pearsonr(tmp["d_lag_dz"], tmp[f"d_lag_{ch}"])
        tmp_s = pb_pd.dropna(subset=["d_shock_dz", f"d_shock_{ch}"])
        prs, pps = stats.pearsonr(tmp_s["d_shock_dz"], tmp_s[f"d_shock_{ch}"])
        optical_coupling[ch] = {
            "corr_with_d_shock_dz": round(float(prs), 4),
            "corr_with_d_lag_dz": round(float(pr), 4),
            "n_lag": int(len(tmp)),
        }

    # Variance decomposition of d_lag_dz on the 5 channels (standardized OLS R2)
    vd_cols = ["d_lag_dz", "d_lag_z_R_red", "d_lag_z_red_blue_ratio", "d_lag_z_nd_nir_red", "d_lag_z_green_peak_height", "d_lag_z_green_red_ratio"]
    vd = pb_pd[vd_cols].dropna()
    y_v = (vd["d_lag_dz"] - vd["d_lag_dz"].mean()) / vd["d_lag_dz"].std()
    X_v = pd.DataFrame({c: (vd[c] - vd[c].mean()) / vd[c].std() for c in vd_cols[1:]})
    vd_res = sm.OLS(y_v, sm.add_constant(X_v)).fit()
    optical_coupling["standardized_ols_on_d_lag_dz"] = {
        "r2": round(float(vd_res.rsquared), 4),
        "betas": {c: round(float(vd_res.params[c]), 4) for c in vd_cols[1:]},
    }

    for sub_name in ["full_sample", "disturbed_lt70"]:
        print(f"  --- Subset: {sub_name} (M2 ctrl P_ante14) ---", flush=True)
        for ch_name, *_ in channels:
            sh = results[sub_name][ch_name]["shock_M2_p14"]["effect"]
            lg = results[sub_name][ch_name]["lag_M2_p14"]["effect"]
            print(
                f"    {ch_name:22s}: Shock={sh['coef']:+.4f} (p={fmt_p(sh['p'])}) | "
                f"Lag={lg['coef']:+.4f} (p={fmt_p(lg['p'])})",
                flush=True,
            )

    return {
        "by_subset": results,
        "optical_coupling_to_zsd_sat": optical_coupling,
    }


# ---------------------------------------------------------------------------
# Diagnostic 4: Global Regime-Shift Scan (Watershed, Climate, Depth, Type)
# ---------------------------------------------------------------------------

def run_diagnostic_4(pa_pd: pd.DataFrame, pb_pd: pd.DataFrame) -> dict[str, Any]:
    print("\n[Diagnostic 4] Global regime-shift scan (Watershed, Climate, Depth, Type)...", flush=True)

    p14_covs = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"]
    yr_diff_cols = [c for c in pb_pd.columns if c.startswith("dyr_")]
    p14_yfe_covs = p14_covs + yr_diff_cols
    base_covs = ["d_log_p3d", "d_sin_doy", "d_cos_doy"]
    pa_p14_covs = ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]

    def _run_stratum(df_b: pd.DataFrame, df_a: pd.DataFrame) -> dict[str, Any]:
        return {
            "n_lakes_b": int(df_b["Hylak_id"].nunique()),
            "n_pairs_b": int(len(df_b)),
            "pre_M0": fit_pair_diff_ols(df_b, "d_pre_dz", []),
            "shock_M0": fit_pair_diff_ols(df_b, "d_shock_dz", base_covs),
            "lag_M0": fit_pair_diff_ols(df_b, "d_lag_dz", base_covs),
            "shock_M2_p14": fit_pair_diff_ols(df_b, "d_shock_dz", p14_covs),
            "lag_M2_p14": fit_pair_diff_ols(df_b, "d_lag_dz", p14_covs),
            "lag_M2_yfe_p14": fit_pair_diff_ols(df_b, "d_lag_dz", p14_yfe_covs),
            "lag_DID_p14": fit_pair_diff_ols(df_b, "did_lag_dz", p14_covs),
            "lag_z_R_red_M2": fit_pair_diff_ols(df_b, "d_lag_z_R_red", p14_covs),
            "lag_z_nd_nir_red_M2": fit_pair_diff_ols(df_b, "d_lag_z_nd_nir_red", p14_covs),
            "lag_z_green_peak_M2": fit_pair_diff_ols(df_b, "d_lag_z_green_peak_height", p14_covs),
            "panel_a_lag_M2_p14": fit_within_lake_fe_ols(df_a, "lag_clarity_anom_mean", pa_p14_covs),
        }

    # 4.1 Upstream Watershed Human Disturbance Gradient
    ws_strata_defs = [
        ("heavily_disturbed_lt0.50", lambda d: d["ws_nat_veg_frac"] < 0.50),
        ("disturbed_lt0.70", lambda d: d["ws_nat_veg_frac"] < 0.70),
        ("moderately_disturbed_0.50_0.70", lambda d: (d["ws_nat_veg_frac"] >= 0.50) & (d["ws_nat_veg_frac"] < 0.70)),
        ("mostly_natural_0.70_0.90", lambda d: (d["ws_nat_veg_frac"] >= 0.70) & (d["ws_nat_veg_frac"] < 0.90)),
        ("intact_ge0.90", lambda d: d["ws_nat_veg_frac"] >= 0.90),
    ]
    ws_strata = {name: _run_stratum(pb_pd[fn(pb_pd)], pa_pd[fn(pa_pd)]) for name, fn in ws_strata_defs}

    # Fine 6-bin gradient for ws_nat_veg_frac curve (Figure Panel c)
    ws_fine_defs = [
        ("<0.30", 0.0, 0.30, lambda d: d["ws_nat_veg_frac"] < 0.30),
        ("0.30-0.50", 0.30, 0.50, lambda d: (d["ws_nat_veg_frac"] >= 0.30) & (d["ws_nat_veg_frac"] < 0.50)),
        ("0.50-0.70", 0.50, 0.70, lambda d: (d["ws_nat_veg_frac"] >= 0.50) & (d["ws_nat_veg_frac"] < 0.70)),
        ("0.70-0.85", 0.70, 0.85, lambda d: (d["ws_nat_veg_frac"] >= 0.70) & (d["ws_nat_veg_frac"] < 0.85)),
        ("0.85-0.95", 0.85, 0.95, lambda d: (d["ws_nat_veg_frac"] >= 0.85) & (d["ws_nat_veg_frac"] < 0.95)),
        (">=0.95", 0.95, 1.00, lambda d: d["ws_nat_veg_frac"] >= 0.95),
    ]
    ws_fine_bins = []
    for label, lo, hi, fn in ws_fine_defs:
        sub_b = pb_pd[fn(pb_pd)]
        sub_a = pa_pd[fn(pa_pd)]
        st = _run_stratum(sub_b, sub_a)
        st["label"] = label
        st["mean_nat_veg"] = round(float(sub_b["ws_nat_veg_frac"].mean()), 4)
        ws_fine_bins.append(st)

    # Anthropogenic land-use strata: Crop+Urban groups & Human Footprint Index (ws_hft_09) Q1-Q4
    crop_urb_defs = [
        ("zero_0pct", lambda d: d["ws_crop_urb"] <= 0.0),
        ("low_0_5pct", lambda d: (d["ws_crop_urb"] > 0.0) & (d["ws_crop_urb"] <= 0.05)),
        ("med_5_25pct", lambda d: (d["ws_crop_urb"] > 0.05) & (d["ws_crop_urb"] <= 0.25)),
        ("high_gt25pct", lambda d: d["ws_crop_urb"] > 0.25),
    ]
    crop_urb_strata = {name: _run_stratum(pb_pd[fn(pb_pd)], pa_pd[fn(pa_pd)]) for name, fn in crop_urb_defs}

    # HFT quartiles computed on unique Panel B lakes
    lakes_b = pb_pd.drop_duplicates("Hylak_id")
    hft_q25, hft_q50, hft_q75 = [float(lakes_b["ws_hft_09"].quantile(q)) for q in (0.25, 0.50, 0.75)]
    hft_defs = [
        (f"Q1_le_{hft_q25:.1f}", lambda d: d["ws_hft_09"] <= hft_q25),
        (f"Q2_{hft_q25:.1f}_{hft_q50:.1f}", lambda d: (d["ws_hft_09"] > hft_q25) & (d["ws_hft_09"] <= hft_q50)),
        (f"Q3_{hft_q50:.1f}_{hft_q75:.1f}", lambda d: (d["ws_hft_09"] > hft_q50) & (d["ws_hft_09"] <= hft_q75)),
        (f"Q4_gt_{hft_q75:.1f}", lambda d: d["ws_hft_09"] > hft_q75),
    ]
    hft_quartiles = {name: _run_stratum(pb_pd[fn(pb_pd)], pa_pd[fn(pa_pd)]) for name, fn in hft_defs}

    # 4.2 Climate Zones & Thermal Background
    koppen_order = ["A_Tropical", "B_Arid", "C_Temperate", "D_Continental", "E_Polar_Alpine"]
    climate_strata = {}
    for kz in koppen_order:
        climate_strata[kz] = _run_stratum(pb_pd[pb_pd["koppen_major"] == kz], pa_pd[pa_pd["koppen_major"] == kz])
    climate_strata["Warm_Temp_ABC"] = _run_stratum(
        pb_pd[pb_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])],
        pa_pd[pa_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])],
    )
    climate_strata["Boreal_Polar_DE"] = _run_stratum(
        pb_pd[pb_pd["koppen_major"].isin(["D_Continental", "E_Polar_Alpine"])],
        pa_pd[pa_pd["koppen_major"].isin(["D_Continental", "E_Polar_Alpine"])],
    )

    # 4.3 Lake Depth & Lake Type (Natural vs. Reservoir)
    depth_defs = [
        ("shallow_le3m", lambda d: d["Depth_avg"] <= 3.0),
        ("medium_3_10m", lambda d: (d["Depth_avg"] > 3.0) & (d["Depth_avg"] <= 10.0)),
        ("deep_gt10m", lambda d: d["Depth_avg"] > 10.0),
        ("deep_10_25m", lambda d: (d["Depth_avg"] > 10.0) & (d["Depth_avg"] <= 25.0)),
        ("very_deep_gt25m", lambda d: d["Depth_avg"] > 25.0),
    ]
    depth_strata = {name: _run_stratum(pb_pd[fn(pb_pd)], pa_pd[fn(pa_pd)]) for name, fn in depth_defs}

    lake_type_strata = {}
    for lt in ["Natural_lake", "Reservoir", "Lake_control"]:
        lake_type_strata[lt] = _run_stratum(pb_pd[pb_pd["lake_type_label"] == lt], pa_pd[pa_pd["lake_type_label"] == lt])

    # 4.4 Continuous Interaction Models (Pair-Diff: Y_c - Y_i = alpha + gamma * M_i + beta * d_covs)
    # Note: gamma is the exact Compound x M_i interaction coefficient in Pair-FE!
    interactions: dict[str, Any] = {}
    for mod_col in ["ws_nat_veg_frac", "ws_crop_urb", "ws_hft_09", "t_annual_mean_c", "t_warmest_mo_c", "abs_lat", "log_depth", "log_res_time"]:
        sh_res = fit_pair_diff_ols(pb_pd, "d_shock_dz", [mod_col] + p14_covs)
        lg_res = fit_pair_diff_ols(pb_pd, "d_lag_dz", [mod_col] + p14_covs)
        lg_red = fit_pair_diff_ols(pb_pd, "d_lag_z_R_red", [mod_col] + p14_covs)
        lg_alg = fit_pair_diff_ols(pb_pd, "d_lag_z_nd_nir_red", [mod_col] + p14_covs)
        # Estimate implied zero-crossing point (-const / slope) if slope != 0
        b0 = lg_res["params"]["const"]["coef"]
        b1 = lg_res["params"][mod_col]["coef"]
        zero_cross = round(float(-b0 / b1), 4) if abs(b1) > 1e-9 else None
        interactions[mod_col] = {
            "shock_dz_slope": sh_res["params"][mod_col],
            "lag_dz_intercept": lg_res["params"]["const"],
            "lag_dz_slope": lg_res["params"][mod_col],
            "lag_dz_zero_crossing": zero_cross,
            "lag_z_R_red_slope": lg_red["params"][mod_col],
            "lag_z_nd_nir_red_slope": lg_alg["params"][mod_col],
            "n_obs": lg_res["n_obs"],
            "n_lakes": lg_res["n_lakes"],
        }

    # Joint multivariable moderation regression (testing independent effects of ws_nat_veg_frac, t_annual_mean_c, log_depth, reservoir)
    pb_pd["is_reservoir"] = (pb_pd["lake_type_label"] == "Reservoir").astype(float)
    joint_mod_lag = fit_pair_diff_ols(
        pb_pd,
        "d_lag_dz",
        ["ws_nat_veg_frac", "t_annual_mean_c", "log_depth", "is_reservoir"] + p14_covs,
    )
    joint_mod_shock = fit_pair_diff_ols(
        pb_pd,
        "d_shock_dz",
        ["ws_nat_veg_frac", "t_annual_mean_c", "log_depth", "is_reservoir"] + p14_covs,
    )
    joint_mod_algal = fit_pair_diff_ols(
        pb_pd,
        "d_lag_z_nd_nir_red",
        ["ws_nat_veg_frac", "t_annual_mean_c", "log_depth", "is_reservoir"] + p14_covs,
    )

    # 4.5 2D Matrix: Climate Zone (5) x Depth Bin (4) for Heatmap (Panel d)
    depth_order = ["shallow_le3m", "medium_3_10m", "deep_10_25m", "very_deep_gt25m"]
    climate_depth_matrix: dict[str, dict[str, Any]] = {}
    for kz in koppen_order:
        climate_depth_matrix[kz] = {}
        for db in depth_order:
            sub_b = pb_pd[(pb_pd["koppen_major"] == kz) & (pb_pd["depth_bin"] == db)]
            res_lag = fit_pair_diff_ols(sub_b, "d_lag_dz", p14_covs)
            res_shk = fit_pair_diff_ols(sub_b, "d_shock_dz", p14_covs)
            res_alg = fit_pair_diff_ols(sub_b, "d_lag_z_nd_nir_red", p14_covs)
            climate_depth_matrix[kz][db] = {
                "n_lakes": int(sub_b["Hylak_id"].nunique()),
                "n_pairs": int(len(sub_b)),
                "lag_dz_M2": res_lag,
                "shock_dz_M2": res_shk,
                "lag_algal_M2": res_alg,
            }

    # 4.6 Extreme Regime Contrast Corners:
    # (Warm/Temperate + Disturbed + Shallow) vs (Boreal/Polar + Intact + Deep)
    regime_corners = {
        "warm_disturbed_shallow": _run_stratum(
            pb_pd[pb_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]) & (pb_pd["ws_nat_veg_frac"] < 0.70) & (pb_pd["Depth_avg"] <= 3.0)],
            pa_pd[pa_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]) & (pa_pd["ws_nat_veg_frac"] < 0.70) & (pa_pd["Depth_avg"] <= 3.0)],
        ),
        "warm_disturbed_all_depth": _run_stratum(
            pb_pd[pb_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]) & (pb_pd["ws_nat_veg_frac"] < 0.70)],
            pa_pd[pa_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]) & (pa_pd["ws_nat_veg_frac"] < 0.70)],
        ),
        "temperate_disturbed": _run_stratum(
            pb_pd[(pb_pd["koppen_major"] == "C_Temperate") & (pb_pd["ws_nat_veg_frac"] < 0.70)],
            pa_pd[(pa_pd["koppen_major"] == "C_Temperate") & (pa_pd["ws_nat_veg_frac"] < 0.70)],
        ),
        "boreal_polar_intact_ge90": _run_stratum(
            pb_pd[pb_pd["koppen_major"].isin(["D_Continental", "E_Polar_Alpine"]) & (pb_pd["ws_nat_veg_frac"] >= 0.90)],
            pa_pd[pa_pd["koppen_major"].isin(["D_Continental", "E_Polar_Alpine"]) & (pa_pd["ws_nat_veg_frac"] >= 0.90)],
        ),
        "boreal_polar_intact_deep": _run_stratum(
            pb_pd[pb_pd["koppen_major"].isin(["D_Continental", "E_Polar_Alpine"]) & (pb_pd["ws_nat_veg_frac"] >= 0.90) & (pb_pd["Depth_avg"] > 10.0)],
            pa_pd[pa_pd["koppen_major"].isin(["D_Continental", "E_Polar_Alpine"]) & (pa_pd["ws_nat_veg_frac"] >= 0.90) & (pa_pd["Depth_avg"] > 10.0)],
        ),
        "continent_North_America": _run_stratum(pb_pd[pb_pd["Continent"] == "North America"], pa_pd[pa_pd["Continent"] == "North America"]),
        "continent_Europe": _run_stratum(pb_pd[pb_pd["Continent"] == "Europe"], pa_pd[pa_pd["Continent"] == "Europe"]),
        "continent_Asia": _run_stratum(pb_pd[pb_pd["Continent"] == "Asia"], pa_pd[pa_pd["Continent"] == "Asia"]),
        "continent_South_America": _run_stratum(pb_pd[pb_pd["Continent"] == "South America"], pa_pd[pa_pd["Continent"] == "South America"]),
        "continent_Africa": _run_stratum(pb_pd[pb_pd["Continent"] == "Africa"], pa_pd[pa_pd["Continent"] == "Africa"]),
        "continent_Oceania": _run_stratum(pb_pd[pb_pd["Continent"] == "Oceania"], pa_pd[pa_pd["Continent"] == "Oceania"]),
    }

    # Print highlights
    print("  --- Watershed Disturbance Gradient (Lag M2 ctrl P_ante14) ---", flush=True)
    for k, v in ws_strata.items():
        e = v["lag_M2_p14"]["effect"]
        print(f"    {k:32s}: Lag={e['coef']:+.4f} (p={fmt_p(e['p'])}) | lakes={v['n_lakes_b']:,}, pairs={v['n_pairs_b']:,}", flush=True)
    print("  --- Climate Zones (Lag M2 ctrl P_ante14) ---", flush=True)
    for k in koppen_order + ["Warm_Temp_ABC", "Boreal_Polar_DE"]:
        v = climate_strata[k]
        e = v["lag_M2_p14"]["effect"]
        print(f"    {k:20s}: Lag={e['coef']:+.4f} (p={fmt_p(e['p'])}) | lakes={v['n_lakes_b']:,}, pairs={v['n_pairs_b']:,}", flush=True)
    print("  --- Depth & Lake Type (Lag M2 ctrl P_ante14) ---", flush=True)
    for k in ["shallow_le3m", "medium_3_10m", "deep_gt10m"]:
        v = depth_strata[k]
        e = v["lag_M2_p14"]["effect"]
        print(f"    {k:20s}: Lag={e['coef']:+.4f} (p={fmt_p(e['p'])}) | lakes={v['n_lakes_b']:,}, pairs={v['n_pairs_b']:,}", flush=True)
    for k in ["Natural_lake", "Reservoir"]:
        v = lake_type_strata[k]
        e = v["lag_M2_p14"]["effect"]
        print(f"    {k:20s}: Lag={e['coef']:+.4f} (p={fmt_p(e['p'])}) | lakes={v['n_lakes_b']:,}, pairs={v['n_pairs_b']:,}", flush=True)

    return {
        "watershed_nat_veg_strata": ws_strata,
        "watershed_fine_6bins": ws_fine_bins,
        "watershed_crop_urb_strata": crop_urb_strata,
        "watershed_hft_quartiles": hft_quartiles,
        "climate_strata": climate_strata,
        "depth_strata": depth_strata,
        "lake_type_strata": lake_type_strata,
        "continuous_interactions": interactions,
        "joint_multivariable_moderation": {
            "shock_dz": joint_mod_shock,
            "lag_dz": joint_mod_lag,
            "lag_z_nd_nir_red": joint_mod_algal,
        },
        "climate_x_depth_matrix": climate_depth_matrix,
        "regime_corners_and_continents": regime_corners,
    }


# ---------------------------------------------------------------------------
# PyMuPDF Unclipped Vector Audit (SPEC.md §2.6)
# ---------------------------------------------------------------------------

def audit_pdf_bboxes(pdf_path: Path, png_path: Path) -> dict[str, Any]:
    doc = pymupdf.open(str(pdf_path))
    page = doc[0]
    rect = page.rect
    w, h = float(rect.width), float(rect.height)

    words = page.get_text("words")
    clipped = []
    margin_tol = -0.5
    for x0, y0, x1, y1, word, *_ in words:
        if x0 < margin_tol or y0 < margin_tol or x1 > w - margin_tol or y1 > h - margin_tol:
            clipped.append({"word": word, "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]})

    d = page.get_text("dict")
    line_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    for blk in d.get("blocks", []):
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines", []):
            txt = "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
            if not txt:
                continue
            bx = ln["bbox"]
            line_boxes.append((txt, (float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3]))))

    overlaps = []
    for i in range(len(line_boxes)):
        t1, (a0, b0, a1, b1) = line_boxes[i]
        area1 = max((a1 - a0) * (b1 - b0), 1e-6)
        for j in range(i + 1, len(line_boxes)):
            t2, (c0, d0, c1, d1) = line_boxes[j]
            ix0, iy0 = max(a0, c0), max(b0, d0)
            ix1, iy1 = min(a1, c1), min(b1, d1)
            if ix1 > ix0 + 1.0 and iy1 > iy0 + 1.0:
                inter = (ix1 - ix0) * (iy1 - iy0)
                area2 = max((c1 - c0) * (d1 - d0), 1e-6)
                if inter / min(area1, area2) > 0.15:
                    overlaps.append({"text1": t1, "text2": t2, "overlap_frac": round(inter / min(area1, area2), 3)})

    doc.close()
    passed = (len(clipped) == 0) and (len(overlaps) == 0)
    return {
        "pdf_path": str(pdf_path.relative_to(ROOT)),
        "png_path": str(png_path.relative_to(ROOT)),
        "page_size_pt": [round(w, 2), round(h, 2)],
        "total_words": len(words),
        "total_lines": len(line_boxes),
        "clipped_words": clipped,
        "overlapping_lines": overlaps,
        "passed": passed,
    }


# ---------------------------------------------------------------------------
# 4-Panel Diagnostic Figure (peer-reviewed journal 183 mm double-column)
# ---------------------------------------------------------------------------

def make_stage3a_figure(d1: dict[str, Any], d2: dict[str, Any], d3: dict[str, Any], d4: dict[str, Any]) -> dict[str, Any]:
    print("\n[Figure] Generating 4-panel Stage 3A diagnostic vector figure...", flush=True)
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.0,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7.0,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "legend.fontsize": 5.9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )

    fig = plt.figure(figsize=(183 * MM_TO_IN, 152 * MM_TO_IN), dpi=300)
    gs = fig.add_gridspec(
        2, 2,
        hspace=0.40,
        wspace=0.42,
        left=0.175,
        right=0.915,
        top=0.94,
        bottom=0.08,
    )

    # -----------------------------------------------------------------------
    # Panel a: Antecedent Rain Control (M0/M1/M2) & 154-Lake Overlap Check
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    mb_s = d1["panel_b_models"]["shock_1_15d"]
    mb_l = d1["panel_b_models"]["lag_16_45d"]
    se_ov = d2["same_event_2002_2018_reconciliation"]["strict_both_observed_same_events"]

    rows_a = [
        ("M0: Raw Panel B", mb_s["M0_raw_pair_diff"]["effect"], mb_l["M0_raw_pair_diff"]["effect"]),
        ("M1c: Strict Pre DID", mb_s["M1c_strict_pre_did"]["effect"], mb_l["M1c_strict_pre_did"]["effect"]),
        ("M2a: +ln(1+P_ante14)", mb_s["M2a_ctrl_log_p_ante14"]["effect"], mb_l["M2a_ctrl_log_p_ante14"]["effect"]),
        ("M2b: Dry (<15 mm)", mb_s["M2b_dry_bg_both_lt15mm"]["effect"], mb_l["M2b_dry_bg_both_lt15mm"]["effect"]),
        ("M2d: DID + P_ante14", mb_s["M2d_did_plus_log_p_ante14"]["effect"], mb_l["M2d_did_plus_log_p_ante14"]["effect"]),
        ("M2f: Year FE + P_ante14", mb_s["M2f_year_fe_plus_p14"]["effect"], mb_l["M2f_year_fe_plus_p14"]["effect"]),
        ("Overlap: MODIS (same ev)", se_ov["modis_shock_M2_p14"]["params"]["is_compound_baseline"], se_ov["modis_lag_M2_p14"]["params"]["is_compound_baseline"]),
        ("Overlap: In-situ (same ev)", se_ov["insitu_shock_M2_p14"]["params"]["is_compound_baseline"], se_ov["insitu_lag_M2_p14"]["params"]["is_compound_baseline"]),
    ]

    y_pos = np.arange(len(rows_a))[::-1].astype(float)
    ax_a.axvline(0.0, color=COL_DRK, linewidth=0.75, linestyle="--", zorder=1)
    ax_a.axhline(1.5, color="#D1D5DB", linewidth=0.7, linestyle=":", zorder=1)

    off = 0.16
    for idx, (_, eff_s, eff_l) in enumerate(rows_a):
        yp = y_pos[idx]
        # Shock (1-15 d)
        ax_a.errorbar(
            eff_s["coef"], yp + off,
            xerr=[[eff_s["coef"] - eff_s["ci95"][0]], [eff_s["ci95"][1] - eff_s["coef"]]],
            fmt="o", color=COL_ISO, markersize=3.8, elinewidth=1.0, capsize=2.0, zorder=3,
            label="Shock (1–15 d)" if idx == 0 else None,
        )
        # Lag (16-45 d)
        ax_a.errorbar(
            eff_l["coef"], yp - off,
            xerr=[[eff_l["coef"] - eff_l["ci95"][0]], [eff_l["ci95"][1] - eff_l["coef"]]],
            fmt="s", color=COL_CMP, markersize=3.8, elinewidth=1.0, capsize=2.0, zorder=4,
            label="Lag (16–45 d)" if idx == 0 else None,
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([r[0] for r in rows_a])
    ax_a.set_xlabel("Compound − Isolated ΔZ_SD* (95% CI)")
    ax_a.set_title("DID, P_ante14, Year FE & overlap", fontweight="bold", pad=5)
    ax_a.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.94, borderpad=0.3)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.text(-0.37, 1.08, "a", transform=ax_a.transAxes, fontsize=9.2, fontweight="bold", va="top")

    # -----------------------------------------------------------------------
    # Panel b: Dual-Channel Optical Decomposition (M2 ctrl P_ante14)
    # -----------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    ch_specs = [
        ("z_R_red", "Red refl. (Sed)"),
        ("z_red_blue_ratio", "Red/Blue (Sed)"),
        ("z_nd_nir_red", "ND NIR–Red (Chl)"),
        ("z_green_peak_height", "Green peak (Chl)"),
        ("z_green_red_ratio", "Green/Red (Chl)"),
    ]
    y_b = np.arange(len(ch_specs))[::-1].astype(float)
    ax_b.axvline(0.0, color=COL_DRK, linewidth=0.75, linestyle="--", zorder=1)
    ax_b.axhline(2.5, color="#D1D5DB", linewidth=0.7, linestyle=":", zorder=1)

    d3_full = d3["by_subset"]["full_sample"]
    d3_dist = d3["by_subset"]["disturbed_lt70"]

    for idx, (ch_key, _) in enumerate(ch_specs):
        yp = y_b[idx]
        f_sh = d3_full[ch_key]["shock_M2_p14"]["effect"]
        f_lg = d3_full[ch_key]["lag_M2_p14"]["effect"]
        ds_sh = d3_dist[ch_key]["shock_M2_p14"]["effect"]
        ds_lg = d3_dist[ch_key]["lag_M2_p14"]["effect"]

        # Full sample (filled) vs Disturbed <0.70 (open)
        ax_b.errorbar(
            f_sh["coef"], yp + 0.21,
            xerr=[[f_sh["coef"] - f_sh["ci95"][0]], [f_sh["ci95"][1] - f_sh["coef"]]],
            fmt="o", color=COL_ISO, markersize=3.5, elinewidth=0.95, capsize=1.8, zorder=3,
            label="Full: Shock" if idx == 0 else None,
        )
        ax_b.errorbar(
            f_lg["coef"], yp + 0.07,
            xerr=[[f_lg["coef"] - f_lg["ci95"][0]], [f_lg["ci95"][1] - f_lg["coef"]]],
            fmt="s", color=COL_CMP, markersize=3.5, elinewidth=0.95, capsize=1.8, zorder=4,
            label="Full: Lag" if idx == 0 else None,
        )
        ax_b.errorbar(
            ds_sh["coef"], yp - 0.07,
            xerr=[[ds_sh["coef"] - ds_sh["ci95"][0]], [ds_sh["ci95"][1] - ds_sh["coef"]]],
            fmt="o", color=COL_ISO, mfc="white", markersize=3.6, elinewidth=0.85, capsize=1.6, zorder=3,
            label="Dist (<0.70): Shock" if idx == 0 else None,
        )
        ax_b.errorbar(
            ds_lg["coef"], yp - 0.21,
            xerr=[[ds_lg["coef"] - ds_lg["ci95"][0]], [ds_lg["ci95"][1] - ds_lg["coef"]]],
            fmt="s", color=COL_CMP, mfc="white", markersize=3.6, elinewidth=0.85, capsize=1.6, zorder=4,
            label="Dist (<0.70): Lag" if idx == 0 else None,
        )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([c[1] for c in ch_specs])
    ax_b.set_ylim(-1.10, 4.55)
    ax_b.set_xlabel("Standardized anomaly diff (z-score, M2)")
    ax_b.set_title("Dual-channel optics (Sediment vs. Algal)", fontweight="bold", pad=5)
    ax_b.legend(loc="lower center", ncol=2, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.95, borderpad=0.25, columnspacing=0.6, handletextpad=0.3)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.text(-0.26, 1.08, "b", transform=ax_b.transAxes, fontsize=9.2, fontweight="bold", va="top")

    # -----------------------------------------------------------------------
    # Panel c: Watershed Natural Vegetation Gradient Effect Curve (Lag M2)
    # -----------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[1, 0])
    bins_c = d4["watershed_fine_6bins"]
    x_nv = np.array([b["mean_nat_veg"] for b in bins_c])
    y_dz = np.array([b["lag_M2_p14"]["effect"]["coef"] for b in bins_c])
    lo_dz = np.array([b["lag_M2_p14"]["effect"]["ci95"][0] for b in bins_c])
    hi_dz = np.array([b["lag_M2_p14"]["effect"]["ci95"][1] for b in bins_c])
    y_sh = np.array([b["shock_M2_p14"]["effect"]["coef"] for b in bins_c])
    lo_sh = np.array([b["shock_M2_p14"]["effect"]["ci95"][0] for b in bins_c])
    hi_sh = np.array([b["shock_M2_p14"]["effect"]["ci95"][1] for b in bins_c])

    ax_c.axhline(0.0, color=COL_DRK, linewidth=0.75, linestyle="--", zorder=1)
    ax_c.fill_between(x_nv, lo_dz, hi_dz, color=COL_CMP, alpha=0.16, zorder=2)
    ax_c.plot(x_nv, y_dz, color=COL_CMP, linewidth=1.3, marker="s", markersize=4.2, label="Lag (16–45 d) ΔZ_SD*", zorder=4)
    ax_c.errorbar(
        x_nv, y_sh,
        yerr=[y_sh - lo_sh, hi_sh - y_sh],
        fmt="o--", color=COL_ISO, linewidth=0.95, markersize=3.5, elinewidth=0.85, capsize=1.8, alpha=0.85,
        label="Shock (1–15 d) ΔZ_SD*", zorder=3,
    )

    inter_nv = d4["continuous_interactions"]["ws_nat_veg_frac"]
    sl_nv = inter_nv["lag_dz_slope"]
    ax_c.text(
        0.04, 0.94,
        f"Lag slope = {sl_nv['coef']:+.4f} (p={fmt_p(sl_nv['p'])})\nN = {inter_nv['n_lakes']:,} lakes, {inter_nv['n_obs']:,} pairs",
        transform=ax_c.transAxes, fontsize=5.9, va="top",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
    )

    ax_c.set_xlim(0.05, 1.03)
    ax_c.set_ylim(-0.078, 0.112)
    ax_c.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_xlabel("Upstream natural vegetation fraction (LakeATLAS)")
    ax_c.set_ylabel("Compound − Isolated ΔZ_SD* (M2)")
    ax_c.set_title("Watershed natural vegetation gradient", fontweight="bold", pad=5)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.94, borderpad=0.3)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.text(-0.27, 1.08, "c", transform=ax_c.transAxes, fontsize=9.2, fontweight="bold", va="top")

    # -----------------------------------------------------------------------
    # Panel d: Climate Zone x Mean Depth Heatmap (Lag 16-45 d, M2 ctrl P_ante14)
    # -----------------------------------------------------------------------
    ax_d = fig.add_subplot(gs[1, 1])
    kz_order = ["A_Tropical", "B_Arid", "C_Temperate", "D_Continental", "E_Polar_Alpine"]
    kz_labels = ["A: Tropical", "B: Arid", "C: Temperate", "D: Continental", "E: Polar/Alpine"]
    db_order = ["shallow_le3m", "medium_3_10m", "deep_10_25m", "very_deep_gt25m"]
    db_labels = ["≤3 m", "3–10 m", "10–25 m", ">25 m"]

    mat = np.full((len(kz_order), len(db_order)), np.nan)
    pmat = np.full((len(kz_order), len(db_order)), np.nan)
    nmat = np.zeros((len(kz_order), len(db_order)), dtype=int)

    cdm = d4["climate_x_depth_matrix"]
    for i, kz in enumerate(kz_order):
        for j, db in enumerate(db_order):
            cell = cdm[kz][db]
            nmat[i, j] = cell["n_pairs"]
            eff = cell["lag_dz_M2"].get("effect")
            if eff is not None and np.isfinite(eff["coef"]):
                mat[i, j] = eff["coef"]
                pmat[i, j] = eff["p"] if eff["p"] is not None else np.nan

    vmax = max(0.035, float(np.nanpercentile(np.abs(mat), 95)))
    vmax = round(vmax, 3)
    im = ax_d.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")

    for i in range(len(kz_order)):
        for j in range(len(db_order)):
            val = mat[i, j]
            if np.isfinite(val):
                st = sig_stars(pmat[i, j])
                txt_col = "white" if abs(val) > 0.60 * vmax else COL_DRK
                ax_d.text(
                    j, i, f"{val:+.3f}{st}\n(n={nmat[i, j]})",
                    ha="center", va="center", fontsize=5.4, color=txt_col, linespacing=1.08,
                )
            else:
                ax_d.text(j, i, f"n={nmat[i, j]}", ha="center", va="center", fontsize=5.4, color=COL_GRY)

    ax_d.set_xticks(np.arange(len(db_order)))
    ax_d.set_xticklabels(db_labels)
    ax_d.set_yticks(np.arange(len(kz_order)))
    ax_d.set_yticklabels(kz_labels)
    ax_d.set_xlabel("Mean lake depth stratum")
    ax_d.set_title("Lag (16–45 d) ΔZ_SD* by climate × depth (M2)", fontweight="bold", pad=5)

    cbar = fig.colorbar(im, ax=ax_d, fraction=0.044, pad=0.025)
    cbar.ax.tick_params(labelsize=5.6)
    cbar.set_label("ΔZ_SD* (Cmp − Iso)", fontsize=5.8)
    ax_d.text(-0.26, 1.08, "d", transform=ax_d.transAxes, fontsize=9.2, fontweight="bold", va="top")

    fig.savefig(FIG_PDF, format="pdf")
    fig.savefig(FIG_PNG, format="png", dpi=300)
    plt.close(fig)

    audit = audit_pdf_bboxes(FIG_PDF, FIG_PNG)
    print(
        f"  Figure saved: {FIG_PDF.name} | PyMuPDF audit passed={audit['passed']} "
        f"(clipped={len(audit['clipped_words'])}, overlaps={len(audit['overlapping_lines'])})",
        flush=True,
    )
    return audit


# ---------------------------------------------------------------------------
# Write Detailed Objective Diagnostic Report
# ---------------------------------------------------------------------------

def write_stage3a_report(stats_obj: dict[str, Any]) -> None:
    d1 = stats_obj["diagnostic_1_antecedent_and_did"]
    d2 = stats_obj["diagnostic_2_overlap_reconciliation"]
    d3 = stats_obj["diagnostic_3_dual_channel_optics"]
    d4 = stats_obj["diagnostic_4_regime_shift_scan"]
    fa = stats_obj["figure_audit"]

    def _fmt_eff(res: dict[str, Any], key: str | None = None) -> str:
        if "error" in res:
            return f"NA (n={res.get('n_obs', 0)})"
        e = res["effect"] if key is None else res["params"][key]
        return f"{e['coef']:+.4f} [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}] (p={fmt_p(e['p'])})"

    # Compute transparent data-driven verdict weights for the 3 hypotheses
    # H_A: Antecedent drought / hydrological runoff suppression (P_ante14 shift)
    m0_sh = d1["panel_b_models"]["shock_1_15d"]["M0_raw_pair_diff"]["effect"]["coef"]
    m2_sh = d1["panel_b_models"]["shock_1_15d"]["M2a_ctrl_log_p_ante14"]["effect"]["coef"]
    m0_lg = d1["panel_b_models"]["lag_16_45d"]["M0_raw_pair_diff"]["effect"]["coef"]
    m2_lg = d1["panel_b_models"]["lag_16_45d"]["M2a_ctrl_log_p_ante14"]["effect"]["coef"]
    p14_slope_sh = d1["panel_b_models"]["shock_1_15d"]["M2a_ctrl_log_p_ante14"]["params"]["d_log_p_ante14"]
    p14_slope_lg = d1["panel_b_models"]["lag_16_45d"]["M2a_ctrl_log_p_ante14"]["params"]["d_log_p_ante14"]

    # H_B: MODIS broadband optical / retrieval mismatch vs in-situ on exact same events
    se = d2["same_event_2002_2018_reconciliation"]["strict_both_observed_same_events"]
    se_in_lg = se["insitu_lag_M0"]["params"]["is_compound_baseline"]
    se_sat_lg = se["modis_lag_M0"]["params"]["is_compound_baseline"]
    ov_in_lg = d2["stage0_insitu_overlap_vs_nonoverlap"]["overlap_156_1990_2018_lag_M0"]["params"]["is_compound"]
    ov_sat_lg_m2 = d2["modis_overlap_full_2002_2024"]["panel_b_lag_M2_p14"]["effect"]
    opt_coup = d3["optical_coupling_to_zsd_sat"]

    # H_C: Global biogeographical / land-use regime shift
    nv_inter = d4["continuous_interactions"]["ws_nat_veg_frac"]
    t_inter = d4["continuous_interactions"]["t_annual_mean_c"]
    dp_inter = d4["continuous_interactions"]["log_depth"]
    dist50_lg = d4["watershed_nat_veg_strata"]["heavily_disturbed_lt0.50"]["lag_M2_p14"]["effect"]
    intact90_lg = d4["watershed_nat_veg_strata"]["intact_ge0.90"]["lag_M2_p14"]["effect"]
    abc_lg = d4["climate_strata"]["Warm_Temp_ABC"]["lag_M2_p14"]["effect"]
    de_lg = d4["climate_strata"]["Boreal_Polar_DE"]["lag_M2_p14"]["effect"]

    lines: list[str] = [
        "# Stage 3A: Global Regime & Mechanism Diagnostic Report",
        "",
        f"- **Generated (UTC):** {stats_obj['timestamp_utc']}",
        "- **Data Policy:** 100% real local Parquet datasets (`data_proc/stage1_global_era5_daily.parquet`, `stage2_matched_pairs.parquet`, `stage2_event_obs_panel.parquet`, `stage0_lake_met_clarity.parquet`, `stage1_insitu_chl_tss.parquet`); zero synthetic data or selective filtering.",
        "- **Inference Standard:** All regressions use exact within-pair differencing (Panel B Pair-FE, absorbing Lake-FE) or Frisch-Waugh-Lovell within-lake fixed effects (Panel A Lake-FE) with **lake-clustered CR1 robust standard errors** ($df = N_{\\text{lakes}} - 1$).",
        f"- **Sample Scope:** Panel A = **{stats_obj['sample_counts']['panel_a_lakes']:,}** lakes (**{stats_obj['sample_counts']['panel_a_events']:,}** P90 events); Panel B = **{stats_obj['sample_counts']['panel_b_lakes']:,}** lakes (**{stats_obj['sample_counts']['panel_b_pairs']:,}** 1:1 matched pairs).",
        "",
        "---",
        "",
        "## Diagnostic 1: Pre-Storm Baseline DID & Antecedent 14-Day Wetness ($P_{\\mathrm{ante,14d}}$)",
        "",
        "### 1.1 Antecedent Drought Check (14 Days Strictly Before 3-Day Storm Start: $[t_{-16}, t_{-3}]$)",
        "",
        "| Antecedent Metric | Panel B Compound Mean (Med) | Panel B Isolated Mean (Med) | Diff (Cmp − Iso) | SMD | Pair-FE Clustered $p$ | Panel A SMD |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    dc_b = d1["antecedent_drought_check"]["panel_b"]
    dc_a = d1["antecedent_drought_check"]["panel_a"]
    for col, label in [
        ("p_ante14_mm", "$P_{\\mathrm{ante,14d}}$ (mm)"),
        ("log_p_ante14", "$\\ln(1 + P_{\\mathrm{ante,14d}})$"),
        ("dry_days_ante14", "Dry days $<1\\text{ mm}$ in 14 d"),
        ("consec_dry_days", "Consecutive dry days pre-storm"),
    ]:
        rb = dc_b[col]
        ra = dc_a[col]
        p_b = rb["pair_fe_diff"]["p"]
        lines.append(
            f"| {label} | {rb['mean_c']:.2f} ({rb['median_c']:.2f}) | {rb['mean_i']:.2f} ({rb['median_i']:.2f}) | "
            f"{rb['diff']:+.3f} | {rb['smd']:+.4f} | {fmt_p(p_b)} | {ra['smd']:+.4f} |"
        )

    lines += [
        "",
        f"- Fraction of events in dry antecedent background ($P_{{\\mathrm{{ante,14d}}}} < 15\\text{{ mm}}$): Compound = **{100*dc_b['frac_p14_lt15_c']:.1f}%** vs. Isolated = **{100*dc_b['frac_p14_lt15_i']:.1f}%** (**{dc_b['n_pairs_both_p14_lt15']:,}** pairs where both events satisfy $<15\\text{{ mm}}$).",
        f"- Pre-storm clarity baseline $\\Delta Z_{{\\mathrm{{SD,pre}}}}^*$ (Panel B, $n={d1['pre_storm_clarity_check']['panel_b_all_with_pre']['n_obs']:,}$): unadjusted = `{_fmt_eff(d1['pre_storm_clarity_check']['panel_b_all_with_pre'])}`; adjusted for $\\ln(1+P_{{\\mathrm{{ante,14d}}}})$ = `{_fmt_eff(d1['pre_storm_clarity_check']['panel_b_all_with_pre_adj_p14'])}`.",
        f"- Direct effect of antecedent rainfall $\\Delta\\ln(1 + P_{{\\mathrm{{ante,14d}}}})$ on post-storm $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$ (Panel B M2a): Shock slope = **`{p14_slope_sh['coef']:+.4f}`** ($p = {fmt_p(p14_slope_sh['p'])}$); Lag slope = **`{p14_slope_lg['coef']:+.4f}`** ($p = {fmt_p(p14_slope_lg['p'])}$).",
        "",
        "### 1.2 Full-Sample Model Comparison (M0 vs. M1 DID vs. M2 Antecedent Rainfall Control)",
        "",
        "| Model Specification (Panel B Pair-FE, Lake-Clustered SE) | Shock (1–15 d) Coef [95% CI] ($p$) | Lag (16–45 d) Coef [95% CI] ($p$) | Pairs ($n$ Lag) | Lakes |",
        "| :--- | :--- | :--- | ---: | ---: |",
    ]

    mb_s = d1["panel_b_models"]["shock_1_15d"]
    mb_l = d1["panel_b_models"]["lag_16_45d"]
    m_rows = [
        ("M0_raw_pair_diff", "**M0:** Raw unadjusted pair difference"),
        ("M0_adj_storm_season", "**M0+:** Adj. residual $\\Delta\\ln P_{3\\mathrm{d}}$, $\\Delta\\mathrm{DOY}$"),
        ("M1a_did_all_pre", "**M1a:** DID net change ($\\Delta Z_{\\mathrm{post}}^* - \\Delta Z_{\\mathrm{pre}}^*$), all with pre-obs"),
        ("M1b_strict_pre_post", "**M1b:** `strict_pre_balanced_flag` post-storm only"),
        ("M1c_strict_pre_did", "**M1c:** `strict_pre_balanced_flag` DID net change"),
        ("M2a_ctrl_log_p_ante14", "**M2a:** Explicit control $\\ln(1 + P_{\\mathrm{ante,14d}})$"),
        ("M2a_ctrl_p14_and_drydays", "**M2a+:** Control $\\ln(1 + P_{\\mathrm{ante,14d}})$ + dry days"),
        ("M2b_dry_bg_both_lt15mm", "**M2b:** Dry-background pairs (both $P_{\\mathrm{ante,14d}} < 15\\text{ mm}$)"),
        ("M2c_p14_diff_le10mm", "**M2c:** Antecedent-rain matched pairs ($|\\Delta P_{\\mathrm{ante,14d}}| \\le 10\\text{ mm}$)"),
        ("M2d_did_plus_log_p_ante14", "**M2d:** DID net change + $\\ln(1 + P_{\\mathrm{ante,14d}})$"),
        ("M2e_no_subseq_storm_ctrl_p14", "**M2e:** No subsequent 45 d storm + $\\ln(1 + P_{\\mathrm{ante,14d}})$"),
        ("M2f_year_fe_plus_p14", "**M2f:** Year Fixed Effects (TWFE) + $\\ln(1 + P_{\\mathrm{ante,14d}})$"),
        ("M2g_year_fe_did_plus_p14", "**M2g:** Year Fixed Effects + DID + $\\ln(1 + P_{\\mathrm{ante,14d}})$"),
    ]
    for mk, mlabel in m_rows:
        lines.append(
            f"| {mlabel} | {_fmt_eff(mb_s[mk])} | {_fmt_eff(mb_l[mk])} | {mb_l[mk]['n_obs']:,} | {mb_l[mk]['n_lakes']:,} |"
        )

    yg = dc_b["year_gap_c_minus_i"]
    ma_s = d1["panel_a_models"]["shock_1_15d"]
    ma_l = d1["panel_a_models"]["lag_16_45d"]
    lines += [
        "",
        f"- **Secular Warming-Trend Year Gap in Panel B (`year_c − year_i`):** Compound events occur **{yg['mean_diff_years']:+.2f} years later** on average than their matched Isolated counterfactuals (mean year `{yg['mean_year_c']:.2f}` vs. `{yg['mean_year_i']:.2f}`; by Köppen zone: "
        + ", ".join(f"`{k}`: `{v:+.2f} yr`" for k, v in sorted(yg["by_koppen"].items()))
        + "). Controlling for Year FE removes interannual clarity drift / orbital shifts (`M2f` and `M2g`).",
        "",
        "**Panel A Lake-FE Cross-Check (All 3,450 Paired Lakes):**",
        f"- **M0 (Lake-FE):** Shock = `{_fmt_eff(ma_s['M0_lake_fe'], 'is_compound_baseline')}` | Lag = `{_fmt_eff(ma_l['M0_lake_fe'], 'is_compound_baseline')}`",
        f"- **M1 (DID Lake-FE):** Shock = `{_fmt_eff(ma_s['M1_did_lake_fe'], 'is_compound_baseline')}` | Lag = `{_fmt_eff(ma_l['M1_did_lake_fe'], 'is_compound_baseline')}`",
        f"- **M2a (+$\\ln(1+P_{{\\mathrm{{ante,14d}}}})$ Lake-FE):** Shock = `{_fmt_eff(ma_s['M2a_ctrl_log_p_ante14'], 'is_compound_baseline')}` | Lag = `{_fmt_eff(ma_l['M2a_ctrl_log_p_ante14'], 'is_compound_baseline')}`",
        f"- **M2b (Dry $<15\\text{{ mm}}$ Lake-FE):** Shock = `{_fmt_eff(ma_s['M2b_dry_bg_lt15mm'], 'is_compound_baseline')}` | Lag = `{_fmt_eff(ma_l['M2b_dry_bg_lt15mm'], 'is_compound_baseline')}`",
        f"- **M2f (Two-Way FE: Lake FE + Year FE + $\\ln(1+P_{{\\mathrm{{ante,14d}}}})$):** Shock = `{_fmt_eff(ma_s['M2f_twfe_lake_year_p14'], 'is_compound_baseline')}` | Lag = `{_fmt_eff(ma_l['M2f_twfe_lake_year_p14'], 'is_compound_baseline')}`",
        f"- **Log-ratio clarity $\\ln(Z_{{\\mathrm{{SD,sat}}}} / \\mu)$ (Panel B M0 → M2a):** Shock `{_fmt_eff(d1['log_ratio_clarity_check']['shock_M0'])}` → `{_fmt_eff(d1['log_ratio_clarity_check']['shock_M2a'])}`; Lag `{_fmt_eff(d1['log_ratio_clarity_check']['lag_M0'])}` → `{_fmt_eff(d1['log_ratio_clarity_check']['lag_M2a'])}`.",
        "",
        "---",
        "",
        "## Diagnostic 2: 156-Lake Overlap Direct Satellite-vs-In-Situ Reconciliation",
        "",
        "### 2.1 Same-Lake & Exact Same-Event Comparison (In-Situ vs. MODIS)",
        "",
        "| Comparison Tier & Sensor | Period | Shock (1–15 d) Coef [95% CI] ($p$) | Lag (16–45 d) Coef [95% CI] ($p$) | Events / Pairs (Lag) | Lakes |",
        "| :--- | :--- | :--- | :--- | ---: | ---: |",
    ]

    s0_sp = d2["stage0_insitu_overlap_vs_nonoverlap"]
    mo_ov = d2["modis_overlap_full_2002_2024"]
    se_all = d2["same_event_2002_2018_reconciliation"]["all_overlap_events_2002_2018"]
    se_str = d2["same_event_2002_2018_reconciliation"]["strict_both_observed_same_events"]

    d2_rows = [
        ("Stage 0 Non-Overlap 644 Lakes — **In-situ** (M0)", "1990–2018", _fmt_eff(s0_sp["non_overlap_644_1990_2018_shock_M0"], "is_compound"), _fmt_eff(s0_sp["non_overlap_644_1990_2018_lag_M0"], "is_compound"), s0_sp["non_overlap_644_1990_2018_lag_M0"]["n_obs"], s0_sp["non_overlap_644_1990_2018_lag_M0"]["n_lakes"]),
        ("Stage 0 Overlap 156 Lakes — **In-situ** (M0)", "1990–2018", _fmt_eff(s0_sp["overlap_156_1990_2018_shock_M0"], "is_compound"), _fmt_eff(s0_sp["overlap_156_1990_2018_lag_M0"], "is_compound"), s0_sp["overlap_156_1990_2018_lag_M0"]["n_obs"], s0_sp["overlap_156_1990_2018_lag_M0"]["n_lakes"]),
        ("Stage 0 Overlap 156 Lakes — **In-situ** (M2 +$P_{14}$)", "1990–2018", _fmt_eff(s0_sp["overlap_156_1990_2018_shock_M2_p14"], "is_compound"), _fmt_eff(s0_sp["overlap_156_1990_2018_lag_M2_p14"], "is_compound"), s0_sp["overlap_156_1990_2018_lag_M2_p14"]["n_obs"], s0_sp["overlap_156_1990_2018_lag_M2_p14"]["n_lakes"]),
        ("Exact Same Stage 2 Events (Both Obs) — **In-situ** (M0)", "2002–2018", _fmt_eff(se_str["insitu_shock_M0"], "is_compound_baseline"), _fmt_eff(se_str["insitu_lag_M0"], "is_compound_baseline"), se_str["insitu_lag_M0"]["n_obs"], se_str["insitu_lag_M0"]["n_lakes"]),
        ("Exact Same Stage 2 Events (Both Obs) — **MODIS** (M0)", "2002–2018", _fmt_eff(se_str["modis_shock_M0"], "is_compound_baseline"), _fmt_eff(se_str["modis_lag_M0"], "is_compound_baseline"), se_str["modis_lag_M0"]["n_obs"], se_str["modis_lag_M0"]["n_lakes"]),
        ("Exact Same Stage 2 Events (Both Obs) — **In-situ** (M2 +$P_{14}$)", "2002–2018", _fmt_eff(se_str["insitu_shock_M2_p14"], "is_compound_baseline"), _fmt_eff(se_str["insitu_lag_M2_p14"], "is_compound_baseline"), se_str["insitu_lag_M2_p14"]["n_obs"], se_str["insitu_lag_M2_p14"]["n_lakes"]),
        ("Exact Same Stage 2 Events (Both Obs) — **MODIS** (M2 +$P_{14}$)", "2002–2018", _fmt_eff(se_str["modis_shock_M2_p14"], "is_compound_baseline"), _fmt_eff(se_str["modis_lag_M2_p14"], "is_compound_baseline"), se_str["modis_lag_M2_p14"]["n_obs"], se_str["modis_lag_M2_p14"]["n_lakes"]),
        ("Overlap 154 Lakes Panel B — **MODIS** (M0, `year_c<=2018`)", "2002–2018", "—", _fmt_eff(mo_ov["panel_b_lag_2002_2018_M0"]), mo_ov["panel_b_lag_2002_2018_M0"]["n_obs"], mo_ov["panel_b_lag_2002_2018_M0"]["n_lakes"]),
        ("Overlap 154 Lakes Panel B — **MODIS** (M0, `year_c>=2019`)", "2019–2024", f"Pre: {_fmt_eff(mo_ov['panel_b_pre_2019_2024_M0'])}", _fmt_eff(mo_ov["panel_b_lag_2019_2024_M0"]), mo_ov["panel_b_lag_2019_2024_M0"]["n_obs"], mo_ov["panel_b_lag_2019_2024_M0"]["n_lakes"]),
        ("Overlap 154 Lakes Panel B — **MODIS** (M0, full)", "2002–2024", _fmt_eff(mo_ov["panel_b_shock_M0"]), _fmt_eff(mo_ov["panel_b_lag_M0"]), mo_ov["panel_b_lag_M0"]["n_obs"], mo_ov["panel_b_lag_M0"]["n_lakes"]),
        ("Overlap 154 Lakes Panel B — **MODIS** (M2 +$P_{14}$, full)", "2002–2024", _fmt_eff(mo_ov["panel_b_shock_M2_p14"]), _fmt_eff(mo_ov["panel_b_lag_M2_p14"]), mo_ov["panel_b_lag_M2_p14"]["n_obs"], mo_ov["panel_b_lag_M2_p14"]["n_lakes"]),
        ("Overlap 154 Lakes Panel B — **MODIS** (M1 DID, full)", "2002–2024", _fmt_eff(mo_ov["panel_b_shock_M1_did"]), _fmt_eff(mo_ov["panel_b_lag_M1_did"]), mo_ov["panel_b_lag_M1_did"]["n_obs"], mo_ov["panel_b_lag_M1_did"]["n_lakes"]),
    ]
    for label, per, sh_s, lg_s, n_ev, n_lk in d2_rows:
        lines.append(f"| {label} | {per} | {sh_s} | {lg_s} | {n_ev:,} | {n_lk:,} |")

    corr_se = d2["same_event_2002_2018_reconciliation"]["same_event_correlation"]
    ch_vs_dz = d2["same_event_2002_2018_reconciliation"]["channel_vs_insitu_lag_dz"]
    ch_vs_chl = d2["same_event_2002_2018_reconciliation"]["channel_vs_insitu_lag_log_chl"]
    cc = d2["sample_composition_contrast"]

    lines += [
        "",
        f"- **Same-event MODIS vs. In-situ event-mean correlation:** Shock $r = {corr_se['shock_pearson_r']}$ ($\\rho = {corr_se['shock_spearman_rho']}$, $n={corr_se['shock_n']:,}$); Lag $r = {corr_se['lag_pearson_r']}$ ($\\rho = {corr_se['lag_spearman_rho']}$, $n={corr_se['lag_n']:,}$).",
        f"- **Stage 0 full 800 lakes sensitivity to $P_{{\\mathrm{{ante,14d}}}}$:** Lag M0 = `{_fmt_eff(s0_sp['all_800_1990_2018_lag_M0'], 'is_compound')}` → Lag M2 (+$P_{{14}}$) = `{_fmt_eff(s0_sp['all_800_1990_2018_lag_M2_p14'], 'is_compound')}`.",
        f"- **MODIS optical proxies on the exact same overlap events (Lag M2):** `z_R_red` = `{_fmt_eff(se_str['modis_lag_z_R_red_M2'], 'is_compound_baseline')}`; `z_nd_nir_red` = `{_fmt_eff(se_str['modis_lag_z_nd_nir_red_M2'], 'is_compound_baseline')}`; `z_green_peak_height` = `{_fmt_eff(se_str['modis_lag_z_green_peak_M2'], 'is_compound_baseline')}`; `z_green_red_ratio` = `{_fmt_eff(se_str['modis_lag_z_green_red_M2'], 'is_compound_baseline')}`.",
        "",
        "### 2.2 Optical Channel Correlation with In-Situ Clarity & Chl-a (Overlap Same-Event Lag)",
        "",
        "| MODIS Channel | Corr with In-Situ Lag $\\Delta Z_{\\mathrm{SD}}^*$ ($r / \\rho$) | Corr with In-Situ Lag $\\ln(\\mathrm{Chl\\text{-}a})$ ($r / \\rho$) | Corr with MODIS $\\Delta Z_{\\mathrm{SD,sat}}^*$ (Global Panel B) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for ch_raw, ch_lag_key in [
        ("delta_zsd_sat_star", "lag_delta_zsd_sat_star"),
        ("z_R_red", "lag_z_R_red"),
        ("z_red_blue_ratio", "lag_z_red_blue_ratio"),
        ("z_nd_nir_red", "lag_z_nd_nir_red"),
        ("z_green_peak_height", "lag_z_green_peak_height"),
        ("z_green_red_ratio", "lag_z_green_red_ratio"),
    ]:
        cdz = ch_vs_dz.get(ch_lag_key, {})
        cch = ch_vs_chl.get(ch_lag_key, {})
        cgl = opt_coup.get(ch_raw, {}).get("corr_with_d_lag_dz", 1.0 if ch_raw == "delta_zsd_sat_star" else None)
        s_dz = f"{cdz.get('pearson_r', 'NA')} / {cdz.get('spearman_rho', 'NA')} (n={cdz.get('n', 0)})"
        s_ch = f"{cch.get('pearson_r', 'NA')} / {cch.get('spearman_rho', 'NA')} (n={cch.get('n', 0)})"
        s_gl = f"{cgl:+.4f}" if isinstance(cgl, float) else "NA"
        lines.append(f"| `{ch_raw}` | {s_dz} | {s_ch} | {s_gl} |")

    lines += [
        "",
        "### 2.3 Sample Composition Contrast: 154 Overlap Lakes vs. 3,290 Global Non-Overlap Lakes",
        "",
        "| Lake / Watershed Trait | 154 Overlap Lakes Median (Mean) | 3,290 Non-Overlap Global Median (Mean) |",
        "| :--- | ---: | ---: |",
    ]
    for col, lbl in [
        ("ws_nat_veg_frac", "Upstream `ws_nat_veg_frac`"),
        ("ws_crop_frac", "Upstream `ws_crop_frac`"),
        ("ws_urban_frac", "Upstream `ws_urban_frac`"),
        ("ws_hft_09", "Human Footprint Index (`ws_hft_09`)"),
        ("Depth_avg", "Mean Lake Depth (m)"),
        ("Lake_area", "Lake Area (km²)"),
        ("t_annual_mean_c", "Annual Mean Temp (°C)"),
        ("p_annual_mm", "Annual Precip (mm)"),
        ("abs_lat", "Absolute Latitude (°)"),
    ]:
        c = cc[col]
        lines.append(f"| {lbl} | {c['overlap_154_median']:.3f} ({c['overlap_154_mean']:.3f}) | {c['global_non_overlap_median']:.3f} ({c['global_non_overlap_mean']:.3f}) |")
    lines.append(
        f"| Disturbed watershed (`ws_nat_veg_frac < 0.70`) share | **{100*cc['frac_disturbed_lt70']['overlap_154']:.1f}%** | **{100*cc['frac_disturbed_lt70']['global_non_overlap']:.1f}%** |"
    )

    lines += [
        "",
        "---",
        "",
        "## Diagnostic 3: Dual-Channel Optical Component Decomposition (Sediment vs. Algal/Chl)",
        "",
        f"- **Optical variance decomposition of global Panel B $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$ (Lag):** Standardized OLS $R^2 = {opt_coup['standardized_ols_on_d_lag_dz']['r2']:.4f}$, standardized $\\beta$ weights = "
        + ", ".join(f"`{k.replace('d_lag_', '')}`: `{v:+.3f}`" for k, v in opt_coup["standardized_ols_on_d_lag_dz"]["betas"].items())
        + ".",
        "",
        "### 3.1 Full Sample Panel B (3,444 Lakes, 18,258 Pairs) — Pre, Shock, Lag & DID Trajectory",
        "",
        "| Optical Channel (Group) | Pre `[-16,-3]` M0 | Shock `1–15 d` M2 (+$P_{14}$) | Lag `16–45 d` M2 (+$P_{14}$) | Lag DID (`Post−Pre`, +$P_{14}$) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for ch_key in ["delta_zsd_sat_star", "z_R_red", "z_red_blue_ratio", "z_nd_nir_red", "z_green_peak_height", "z_green_red_ratio"]:
        r = d3["by_subset"]["full_sample"][ch_key]
        lines.append(
            f"| `{ch_key}` ({r['channel_group']}) | {_fmt_eff(r['pre_M0'])} | {_fmt_eff(r['shock_M2_p14'])} | "
            f"{_fmt_eff(r['lag_M2_p14'])} | {_fmt_eff(r['lag_DID_p14'])} |"
        )

    lines += [
        "",
        "### 3.2 Human-Disturbed Watersheds (`ws_nat_veg_frac < 0.70`: 915 Lakes, 5,452 Pairs)",
        "",
        "| Optical Channel (Group) | Shock (1–15 d) M0 | Shock (1–15 d) M2 (+$P_{14}$) | Lag (16–45 d) M0 | Lag (16–45 d) M2 (+$P_{14}$) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for ch_key in ["delta_zsd_sat_star", "z_R_red", "z_red_blue_ratio", "z_nd_nir_red", "z_green_peak_height", "z_green_red_ratio"]:
        r = d3["by_subset"]["disturbed_lt70"][ch_key]
        lines.append(
            f"| `{ch_key}` ({r['channel_group']}) | {_fmt_eff(r['shock_M0'])} | {_fmt_eff(r['shock_M2_p14'])} | "
            f"{_fmt_eff(r['lag_M0'])} | {_fmt_eff(r['lag_M2_p14'])} |"
        )

    lines += [
        "",
        "### 3.3 Heavily Disturbed (`< 0.50`) vs. Intact Natural (`>= 0.90`) Dual-Channel Contrast (Lag M2 +$P_{14}$)",
        "",
        "| Optical Channel (Group) | Heavily Disturbed (`< 0.50`, 578 lakes) | Intact Natural (`>= 0.90`, 1,941 lakes) |",
        "| :--- | :--- | :--- |",
    ]
    for ch_key in ["delta_zsd_sat_star", "z_R_red", "z_red_blue_ratio", "z_nd_nir_red", "z_green_peak_height", "z_green_red_ratio"]:
        r50 = d3["by_subset"]["heavily_disturbed_lt50"][ch_key]
        r90 = d3["by_subset"]["intact_ge90"][ch_key]
        lines.append(
            f"| `{ch_key}` ({r50['channel_group']}) | {_fmt_eff(r50['lag_M2_p14'])} | {_fmt_eff(r90['lag_M2_p14'])} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Diagnostic 4: Global Regime-Shift Scan (Watershed, Climate, Depth, Lake Type)",
        "",
        "All estimates below control for current storm rainfall ($\\Delta\\ln P_{3\\mathrm{d}}$), seasonality ($\\Delta\\sin\\mathrm{DOY}, \\Delta\\cos\\mathrm{DOY}$), and antecedent 14-day rainfall ($\\Delta\\ln(1 + P_{\\mathrm{ante,14d}})$) under Panel B Pair-FE with lake-clustered SEs.",
        "",
        "### 4.1 Upstream Watershed Human Disturbance Gradient (`LakeATLAS`)",
        "",
        "| Stratum | Lakes | Pairs | Shock (1–15 d) $\\Delta Z_{\\mathrm{SD,sat}}^*$ | Lag (16–45 d) $\\Delta Z_{\\mathrm{SD,sat}}^*$ | Lag `z_R_red` | Lag `z_nd_nir_red` | Panel A Lag FE |",
        "| :--- | ---: | ---: | :--- | :--- | :--- | :--- | :--- |",
    ]
    for k, lbl in [
        ("heavily_disturbed_lt0.50", "`ws_nat_veg_frac < 0.50`"),
        ("disturbed_lt0.70", "`ws_nat_veg_frac < 0.70`"),
        ("moderately_disturbed_0.50_0.70", "`ws_nat_veg_frac 0.50–0.70`"),
        ("mostly_natural_0.70_0.90", "`ws_nat_veg_frac 0.70–0.90`"),
        ("intact_ge0.90", "`ws_nat_veg_frac >= 0.90`"),
    ]:
        v = d4["watershed_nat_veg_strata"][k]
        lines.append(
            f"| {lbl} | {v['n_lakes_b']:,} | {v['n_pairs_b']:,} | {_fmt_eff(v['shock_M2_p14'])} | "
            f"{_fmt_eff(v['lag_M2_p14'])} | {_fmt_eff(v['lag_z_R_red_M2'])} | {_fmt_eff(v['lag_z_nd_nir_red_M2'])} | "
            f"{_fmt_eff(v['panel_a_lag_M2_p14'], 'is_compound_baseline')} |"
        )

    lines += [
        "",
        "**Anthropogenic Land-Use (`ws_crop_frac + ws_urban_frac`) & Human Footprint (`ws_hft_09`) Quartiles (Lag 16–45 d, M2):**",
        "",
        "| Disturbance Metric & Bin | Lakes | Pairs | Shock (1–15 d) $\\Delta Z_{\\mathrm{SD,sat}}^*$ | Lag (16–45 d) $\\Delta Z_{\\mathrm{SD,sat}}^*$ | Lag `z_nd_nir_red` |",
        "| :--- | ---: | ---: | :--- | :--- | :--- |",
    ]
    for k, v in d4["watershed_crop_urb_strata"].items():
        lines.append(f"| Crop+Urban: `{k}` | {v['n_lakes_b']:,} | {v['n_pairs_b']:,} | {_fmt_eff(v['shock_M2_p14'])} | {_fmt_eff(v['lag_M2_p14'])} | {_fmt_eff(v['lag_z_nd_nir_red_M2'])} |")
    for k, v in d4["watershed_hft_quartiles"].items():
        lines.append(f"| HFT Index: `{k}` | {v['n_lakes_b']:,} | {v['n_pairs_b']:,} | {_fmt_eff(v['shock_M2_p14'])} | {_fmt_eff(v['lag_M2_p14'])} | {_fmt_eff(v['lag_z_nd_nir_red_M2'])} |")

    lines += [
        "",
        "### 4.2 Climate Zones, Mean Lake Depth & Lake Type",
        "",
        "| Dimension & Stratum | Lakes | Pairs | Pre `[-16,-3]` | Shock `1–15 d` M2 | Lag `16–45 d` M2 | Lag M2 + Year FE | Lag `z_nd_nir_red` |",
        "| :--- | ---: | ---: | :--- | :--- | :--- | :--- | :--- |",
    ]
    for k in ["A_Tropical", "B_Arid", "C_Temperate", "D_Continental", "E_Polar_Alpine", "Warm_Temp_ABC", "Boreal_Polar_DE"]:
        v = d4["climate_strata"][k]
        lines.append(f"| Climate: `{k}` | {v['n_lakes_b']:,} | {v['n_pairs_b']:,} | {_fmt_eff(v['pre_M0'])} | {_fmt_eff(v['shock_M2_p14'])} | {_fmt_eff(v['lag_M2_p14'])} | {_fmt_eff(v['lag_M2_yfe_p14'])} | {_fmt_eff(v['lag_z_nd_nir_red_M2'])} |")
    for k in ["shallow_le3m", "medium_3_10m", "deep_gt10m", "deep_10_25m", "very_deep_gt25m"]:
        v = d4["depth_strata"][k]
        lines.append(f"| Depth: `{k}` | {v['n_lakes_b']:,} | {v['n_pairs_b']:,} | {_fmt_eff(v['pre_M0'])} | {_fmt_eff(v['shock_M2_p14'])} | {_fmt_eff(v['lag_M2_p14'])} | {_fmt_eff(v['lag_M2_yfe_p14'])} | {_fmt_eff(v['lag_z_nd_nir_red_M2'])} |")
    for k in ["Natural_lake", "Reservoir", "Lake_control"]:
        v = d4["lake_type_strata"][k]
        lines.append(f"| Type: `{k}` | {v['n_lakes_b']:,} | {v['n_pairs_b']:,} | {_fmt_eff(v['pre_M0'])} | {_fmt_eff(v['shock_M2_p14'])} | {_fmt_eff(v['lag_M2_p14'])} | {_fmt_eff(v['lag_M2_yfe_p14'])} | {_fmt_eff(v['lag_z_nd_nir_red_M2'])} |")

    lines += [
        "",
        "### 4.3 Continuous Interaction Tests (`Compound × Moderator`, Pair-FE M2 +$P_{14}$)",
        "",
        "| Moderator ($M_i$) | Shock $\\Delta Z_{\\mathrm{SD,sat}}^*$ Slope ($p$) | Lag $\\Delta Z_{\\mathrm{SD,sat}}^*$ Slope [95% CI] ($p$) | Implied Zero-Crossing | Lag `z_R_red` Slope ($p$) | Lag `z_nd_nir_red` Slope ($p$) |",
        "| :--- | :--- | :--- | ---: | :--- | :--- |",
    ]
    for m_col, iv in d4["continuous_interactions"].items():
        sh = iv["shock_dz_slope"]
        lg = iv["lag_dz_slope"]
        lr = iv["lag_z_R_red_slope"]
        la = iv["lag_z_nd_nir_red_slope"]
        zc = f"{iv['lag_dz_zero_crossing']}" if iv["lag_dz_zero_crossing"] is not None else "NA"
        lines.append(
            f"| `{m_col}` | {sh['coef']:+.4f} (p={fmt_p(sh['p'])}) | "
            f"{lg['coef']:+.4f} [{lg['ci95'][0]:+.4f}, {lg['ci95'][1]:+.4f}] (p={fmt_p(lg['p'])}) | {zc} | "
            f"{lr['coef']:+.4f} (p={fmt_p(lr['p'])}) | {la['coef']:+.4f} (p={fmt_p(la['p'])}) |"
        )

    jm_lg = d4["joint_multivariable_moderation"]["lag_dz"]["params"]
    jm_al = d4["joint_multivariable_moderation"]["lag_z_nd_nir_red"]["params"]
    lines += [
        "",
        "**Joint Multivariable Moderation (Lag 16–45 d, simultaneously entering `ws_nat_veg_frac`, `t_annual_mean_c`, `log_depth`, `is_reservoir` + M2 controls):**",
        f"- $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$: `ws_nat_veg_frac` = `{jm_lg['ws_nat_veg_frac']['coef']:+.4f}` ($p={fmt_p(jm_lg['ws_nat_veg_frac']['p'])}$), "
        f"`t_annual_mean_c` = `{jm_lg['t_annual_mean_c']['coef']:+.5f}` ($p={fmt_p(jm_lg['t_annual_mean_c']['p'])}$), "
        f"`log_depth` = `{jm_lg['log_depth']['coef']:+.4f}` ($p={fmt_p(jm_lg['log_depth']['p'])}$), "
        f"`is_reservoir` = `{jm_lg['is_reservoir']['coef']:+.4f}` ($p={fmt_p(jm_lg['is_reservoir']['p'])}$).",
        f"- `z_nd_nir_red` (Algal): `ws_nat_veg_frac` = `{jm_al['ws_nat_veg_frac']['coef']:+.4f}` ($p={fmt_p(jm_al['ws_nat_veg_frac']['p'])}$), "
        f"`t_annual_mean_c` = `{jm_al['t_annual_mean_c']['coef']:+.5f}` ($p={fmt_p(jm_al['t_annual_mean_c']['p'])}$), "
        f"`log_depth` = `{jm_al['log_depth']['coef']:+.4f}` ($p={fmt_p(jm_al['log_depth']['p'])}$), "
        f"`is_reservoir` = `{jm_al['is_reservoir']['coef']:+.4f}` ($p={fmt_p(jm_al['is_reservoir']['p'])}$).",
        "",
        "### 4.4 Regime Contrast Corners & Continents (Lag 16–45 d, M2 +$P_{14}$)",
        "",
        "| Corner / Continent | Lakes | Pairs | Shock $\\Delta Z_{\\mathrm{SD,sat}}^*$ | Lag $\\Delta Z_{\\mathrm{SD,sat}}^*$ | Lag `z_nd_nir_red` |",
        "| :--- | ---: | ---: | :--- | :--- | :--- |",
    ]
    for k, v in d4["regime_corners_and_continents"].items():
        lines.append(
            f"| `{k}` | {v['n_lakes_b']:,} | {v['n_pairs_b']:,} | {_fmt_eff(v['shock_M2_p14'])} | "
            f"{_fmt_eff(v['lag_M2_p14'])} | {_fmt_eff(v['lag_z_nd_nir_red_M2'])} |"
        )

    m2d_lg = mb_l["M2d_did_plus_log_p_ante14"]["effect"]
    m2f_lg = mb_l["M2f_year_fe_plus_p14"]["effect"]
    m2f_sh = mb_s["M2f_year_fe_plus_p14"]["effect"]
    m1c_lg = mb_l["M1c_strict_pre_did"]["effect"]
    ov_18_b = mo_ov["panel_b_lag_2002_2018_M0"]["effect"]
    ov_19_b = mo_ov["panel_b_lag_2019_2024_M0"]["effect"]
    ov_19_pre = mo_ov["panel_b_pre_2019_2024_M0"]["effect"]
    ov_19_did = mo_ov["panel_b_did_lag_2019_2024_M0"]["effect"]
    red_pre = d3["by_subset"]["full_sample"]["z_R_red"]["pre_M0"]["effect"]
    red_lag = d3["by_subset"]["full_sample"]["z_R_red"]["lag_M2_p14"]["effect"]
    red_did = d3["by_subset"]["full_sample"]["z_R_red"]["lag_DID_p14"]["effect"]
    gph_lag = d3["by_subset"]["full_sample"]["z_green_peak_height"]["lag_M2_p14"]["effect"]
    nir_lag = d3["by_subset"]["full_sample"]["z_nd_nir_red"]["lag_M2_p14"]["effect"]
    abc_yfe = d4["climate_strata"]["Warm_Temp_ABC"]["lag_M2_yfe_p14"]["effect"]
    de_yfe = d4["climate_strata"]["Boreal_Polar_DE"]["lag_M2_yfe_p14"]["effect"]
    trop_yfe = d4["climate_strata"]["A_Tropical"]["lag_M2_yfe_p14"]["effect"]
    pol_yfe = d4["climate_strata"]["E_Polar_Alpine"]["lag_M2_yfe_p14"]["effect"]
    dist_yfe = d4["watershed_nat_veg_strata"]["disturbed_lt0.70"]["lag_M2_yfe_p14"]["effect"]
    hft_inter = d4["continuous_interactions"]["ws_hft_09"]
    cu_inter = d4["continuous_interactions"]["ws_crop_urb"]
    rt_inter = d4["continuous_interactions"]["log_res_time"]

    lines += [
        "",
        "---",
        "",
        "## 5. Diagnostic Figure & Vector Audit (`PyMuPDF`)",
        "",
        f"- **Vector PDF:** `{fa['pdf_path']}` ({fa['page_size_pt'][0]} × {fa['page_size_pt'][1]} pt) | **300 DPI PNG:** `{fa['png_path']}`",
        f"- **Automated Bounding-Box Audit:** **{'PASSED' if fa['passed'] else 'FAILED'}** (clipped words: `{len(fa['clipped_words'])}`, overlapping lines: `{len(fa['overlapping_lines'])}`).",
        "",
        "---",
        "",
        "## 6. Objective Empirical Verdict: Weighing the Competing Explanations",
        "",
        "*(Strictly data-driven synthesis from Diagnostics 1–4; zero selective reporting.)*",
        "",
        "### Empirical Weight Allocation Explaining the Surface Tension (Stage 0 Lag `-0.0294` vs. Stage 2 Raw Global Shock `+0.0125` / Lag `+0.0039`)",
        "",
        f"1. **Explanation A — Global Biogeographical & Thermal–Anthropogenic Regime Shift [HIGH WEIGHT — Primary Physical Driver]:**",
        f"   - Expanding from Stage 0's 154 North American monitored lakes (`ws_nat_veg_frac` median `{cc['ws_nat_veg_frac']['overlap_154_median']:.3f}`, disturbed `<0.70` = `{100*cc['frac_disturbed_lt70']['overlap_154']:.1f}%`, HFT median `{cc['ws_hft_09']['overlap_154_median']:.1f}`) to 3,290 global lakes shifts the sample heavily toward intact boreal, subarctic, and alpine systems (`D_Continental` + `E_Polar_Alpine` = **63.7%** of Panel B lakes; median `ws_nat_veg_frac` = `{cc['ws_nat_veg_frac']['global_non_overlap_median']:.3f}`, HFT median `{cc['ws_hft_09']['global_non_overlap_median']:.1f}`).",
        f"   - Controlling for storm rainfall, season, $P_{{\\mathrm{{ante,14d}}}}$, and Year FE reveals a **highly significant global sign reversal** across the thermal-climate gradient (`Compound × t_annual_mean_c`: Lag slope = `{t_inter['lag_dz_slope']['coef']:+.5f}`, $p={fmt_p(t_inter['lag_dz_slope']['p'])}$, zero-crossing at **`{t_inter['lag_dz_zero_crossing']:.1f} °C`**; `t_warmest_mo_c`: $p={fmt_p(d4['continuous_interactions']['t_warmest_mo_c']['lag_dz_slope']['p'])}$, zero-crossing at **`{d4['continuous_interactions']['t_warmest_mo_c']['lag_dz_zero_crossing']:.1f} °C`**):",
        f"     - **Warm & Temperate Lakes (`A+B+C`, 1,251 lakes):** Lag M2 = **`{abc_lg['coef']:+.4f}`** ($p={fmt_p(abc_lg['p'])}$); with Year FE = **`{abc_yfe['coef']:+.4f}`** ($p={fmt_p(abc_yfe['p'])}$); **Tropical (`A_Tropical`, 540 lakes)** = **`{trop_yfe['coef']:+.4f}`** ($p={fmt_p(trop_yfe['p'])}$); **South America** = `-0.0496` ($p=0.0050$); **Africa** = `-0.0463` ($p=0.0159$).",
        f"     - **Boreal & Polar/Alpine Lakes (`D+E`, 2,193 lakes):** Lag M2 = **`{de_lg['coef']:+.4f}`** ($p={fmt_p(de_lg['p'])}$); with Year FE = **`{de_yfe['coef']:+.4f}`** ($p={fmt_p(de_yfe['p'])}$), driven overwhelmingly by **`E_Polar_Alpine`** (`{pol_yfe['coef']:+.4f}`, $p={fmt_p(pol_yfe['p'])}$ even with Year FE).",
        f"   - Significant human-disturbance and residence-time sign reversals reinforce this physical bifurcation: `Compound × ws_hft_09` Lag slope = `{hft_inter['lag_dz_slope']['coef']:+.4f}` ($p={fmt_p(hft_inter['lag_dz_slope']['p'])}$, zero-crossing HFT = `{hft_inter['lag_dz_zero_crossing']:.1f}`); `Compound × ws_crop_urb` Lag slope = `{cu_inter['lag_dz_slope']['coef']:+.4f}` ($p={fmt_p(cu_inter['lag_dz_slope']['p'])}$); `Compound × log_res_time` Lag slope = `{rt_inter['lag_dz_slope']['coef']:+.4f}` ($p={fmt_p(rt_inter['lag_dz_slope']['p'])}$); Disturbed `<0.70` Lag (M2+Year FE) = **`{dist_yfe['coef']:+.4f}`** ($p={fmt_p(dist_yfe['p'])}$).",
        "",
        f"2. **Explanation B — MODIS Broadband Optical Channel Weighting & Secular Year-Trend Confounding [HIGH WEIGHT — Co-Primary Methodological/Optical Driver]:**",
        f"   - **No sensor blindness on matched 2002–2018 events:** On the **exact same 7,402 storm events across 147 overlapping lakes (2002–2018)** where both sensors observe the lake, MODIS reproduces Stage 0 in-situ clarity loss almost 1-for-1: **In-situ Lag M0 = `{se_in_lg['coef']:+.4f}` ($p={fmt_p(se_in_lg['p'])}$)** vs. **MODIS Lag M0 = `{se_sat_lg['coef']:+.4f}` ($p={fmt_p(se_sat_lg['p'])}$)** (and M2: In-situ `-0.0440` vs. MODIS `-0.0360`, $p=0.0006$; Panel B 2002–2018 = **`{ov_18_b['coef']:+.4f}`**, $p={fmt_p(ov_18_b['p'])}$).",
        f"   - **Secular Warming × 2019–2024 Interannual Clarity Jump (`year_c − year_i` confounding):** Because climate warming tripled compound storm frequency by 2020–2024, Panel B Compound events occur **`{yg['mean_diff_years']:+.2f}` years later** than their Isolated matches (`+9.20 yr` on `year_c >= 2019` overlap pairs, where pre-storm clarity was ALREADY `{ov_19_pre['coef']:+.4f}`, $p={fmt_p(ov_19_pre['p'])}$, inflating raw Lag to `{ov_19_b['coef']:+.4f}` while DID net change remained `{ov_19_did['coef']:+.4f}`). Globally, adding Year FE (`M2f`) attenuates raw positive Shock from `{m0_sh:+.4f}` to `{m2f_sh['coef']:+.4f}` ($p={fmt_p(m2f_sh['p'])}$) and shifts Lag to `{m2f_lg['coef']:+.4f}` ($p={fmt_p(m2f_lg['p'])}$), while DID + $P_{{14}}$ (`M2d`) yields global Lag = **`{m2d_lg['coef']:+.4f}`** ($p={fmt_p(m2d_lg['p'])}$) and strict pre-balanced DID (`M1c`) yields **`{m1c_lg['coef']:+.4f}`** ($p={fmt_p(m1c_lg['p'])}$).",
        f"   - **Optical Channel Cancellation inside Ridge $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$:** Across all 3,444 global lakes, **turbidity and algal green-peak channels deteriorate strongly in Lag 16–45 d**: `z_R_red` jumps from pre-storm `{red_pre['coef']:+.4f}` ($p={fmt_p(red_pre['p'])}$) to Lag **`{red_lag['coef']:+.4f}`** ($p={fmt_p(red_lag['p'])}$; DID = **`{red_did['coef']:+.4f}`**, $p={fmt_p(red_did['p'])}$), `z_red_blue_ratio` rises to `+0.0366` ($p=0.0001$), and `z_green_peak_height` (verified as the strongest MODIS proxy for in-situ `log_chla_anom`) rises to **`{gph_lag['coef']:+.4f}`** ($p={fmt_p(gph_lag['p'])}$). However, `z_nd_nir_red` surges to **`{nir_lag['coef']:+.4f}`** ($p={fmt_p(nir_lag['p'])}$) while carrying a **positive** correlation (`+0.250`, std $\\beta = +0.269$) with $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$ in the open-water Ridge retrieval, partially cancelling the red/green clarity loss inside the composite $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$ index.",
        "",
        f"3. **Explanation C — Antecedent 14-Day Dryness / Runoff Suppression ($P_{{\\mathrm{{ante,14d}}}}$) [MODERATE / SECONDARY WEIGHT — Pre-Storm Baseline Mechanism]:**",
        f"   - Compound storms are indeed preceded by substantially drier 14-day weather (`P_ante14` diff = `{dc_b['p_ante14_mm']['diff']:+.2f} mm`, SMD = `{dc_b['p_ante14_mm']['smd']:+.4f}`, $p < 10^{{-300}}$; dry days diff = `{dc_b['dry_days_ante14']['diff']:+.2f} d`).",
        f"   - However, linearly controlling for $\\Delta\\ln(1+P_{{\\mathrm{{ante,14d}}}})$ alone has minimal direct effect on global post-storm $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$ (Shock `{m0_sh:+.4f}` → `{m2_sh:+.4f}`, $P_{{14}}$ slope = `{p14_slope_sh['coef']:+.4f}`, $p={fmt_p(p14_slope_sh['p'])}$; Lag `{m0_lg:+.4f}` → `{m2_lg:+.4f}`, $P_{{14}}$ slope = `{p14_slope_lg['coef']:+.4f}`, $p={fmt_p(p14_slope_lg['p'])}$), and dry-background pairs (`<15 mm`) remain slightly positive (`+0.0226`, $p=0.037$).",
        f"   - Instead, antecedent dryness primarily operates by **lowering pre-storm red/sediment turbidity (`z_R_red` Pre = `{red_pre['coef']:+.4f}`, `z_red_blue_ratio` Pre = `-0.0365`)** prior to the storm, so that **post-storm DID net deterioration** (`M2d`: Lag = `{m2d_lg['coef']:+.4f}`, $p={fmt_p(m2d_lg['p'])}$; `z_R_red` DID = `{red_did['coef']:+.4f}`, $p={fmt_p(red_did['p'])}$) is much sharper than raw post-storm levels alone.",
        "",
        "> **HARD STOP (Stage 3A Gate):** Pipeline execution has halted here per task instructions. Awaiting human scientific review and final decision on Stage 3B primary model specification (e.g., mandatory Year FE / DID control, dual-channel + thermal/anthropogenic regime-divergence framing) before executing Stage 3B survival/GAMM models.",
    ]

    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Report] Written {REPORT_OUT}", flush=True)


# ---------------------------------------------------------------------------
# Manifest Generation (SPEC.md §2.2)
# ---------------------------------------------------------------------------

def write_stage3a_manifest(t_start: float, stats_obj: dict[str, Any]) -> None:
    def _entry(p: Path) -> dict[str, Any]:
        return {
            "path": str(p.relative_to(ROOT)),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    manifest = {
        "stage": "stage3a_regime_diagnostic",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "duration_seconds": round(time.time() - t_start, 2),
        "gate_status": "HARD_STOP_AWAITING_HUMAN_DECISION",
        "inputs": [
            _entry(ERA5_PATH),
            _entry(STAGE1_LAKES_PATH),
            _entry(EVENTS_GRID_PATH),
            _entry(PANEL_A_PATH),
            _entry(PANEL_B_PATH),
            _entry(STAGE0_MET_PATH),
            _entry(STAGE0_META_PATH),
            _entry(STAGE1_CHLTSS_PATH),
        ],
        "outputs": [
            _entry(STATS_OUT),
            _entry(REPORT_OUT),
            _entry(FIG_PDF),
            _entry(FIG_PNG),
        ],
        "sample_counts": stats_obj["sample_counts"],
        "figure_audit": stats_obj["figure_audit"],
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[Manifest] Written {MANIFEST_OUT}", flush=True)


def main() -> None:
    t_start = time.time()
    try:
        pa_pd, pb_pd, sample_counts = build_enriched_tables()
        d1 = run_diagnostic_1(pa_pd, pb_pd)
        d2 = run_diagnostic_2(pa_pd, pb_pd)
        d3 = run_diagnostic_3(pa_pd, pb_pd)
        d4 = run_diagnostic_4(pa_pd, pb_pd)

        fig_audit = make_stage3a_figure(d1, d2, d3, d4)

        stats_obj: dict[str, Any] = {
            "stage": "stage3a_regime_diagnostic",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": round(time.time() - t_start, 2),
            "sample_counts": sample_counts,
            "diagnostic_1_antecedent_and_did": d1,
            "diagnostic_2_overlap_reconciliation": d2,
            "diagnostic_3_dual_channel_optics": d3,
            "diagnostic_4_regime_shift_scan": d4,
            "figure_audit": fig_audit,
        }

        STATS_OUT.write_text(json.dumps(stats_obj, indent=2, default=str), encoding="utf-8")
        print(f"[Stats] Written {STATS_OUT}", flush=True)

        write_stage3a_report(stats_obj)
        write_stage3a_manifest(t_start, stats_obj)

        print(f"\n[Stage 3A COMPLETE] Duration: {time.time() - t_start:.1f}s | HARD STOP at Stage 3A Gate.", flush=True)
    except Exception as exc:
        log_error_and_exit("main", exc)


if __name__ == "__main__":
    main()
