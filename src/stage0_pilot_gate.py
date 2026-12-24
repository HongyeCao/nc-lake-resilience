#!/usr/bin/env python3
"""
Stage 0 Steps 4 & 5: Within-Lake Counterfactual Event Identification,
Dual-Calibration Recovery Lag Testing (Longitudinal FE/MixedLM + Interval-Censored Survival),
H2/H3 Buffer Gradient Exploration, Diagnostic Report, and PyMuPDF-Audited Vector Figure.

Strictly adheres to SPEC.md (Zero-Mock-Data, Fail-Fast, publication-grade Aesthetics, PyMuPDF audit).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pymupdf
import statsmodels.api as sm
import statsmodels.formula.api as smf
from lifelines import KaplanMeierFitter, LogNormalAFTFitter, WeibullAFTFitter
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA_PROC = ROOT / "data_proc"
MANIFESTS_DIR = ROOT / "manifests"
OUTPUTS_DIR = ROOT / "outputs"
FIG_DIR = OUTPUTS_DIR / "figures"
ERROR_LOG = MANIFESTS_DIR / "error_log.json"
MANIFEST_PATH = MANIFESTS_DIR / "stage0_manifest.json"

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

LAKES_META_PATH = DATA_PROC / "stage0_lakes_metadata.parquet"
PANEL_PATH = DATA_PROC / "stage0_lake_met_clarity.parquet"
STATS_OUT = OUTPUTS_DIR / "stage0_stats.json"
REPORT_OUT = OUTPUTS_DIR / "stage0_diagnostic_report.md"
FIG_PDF = FIG_DIR / "stage0_pilot_recovery_curve.pdf"
FIG_PNG = FIG_DIR / "stage0_pilot_recovery_curve.png"

# Event identification constants
MIN_EVENT_GAP_DAYS = 21
HW_LOOKBACK_DAYS = 14
POST_MAX_DAY = 45
SHOCK_END_DAY = 15
RECOVERY_THRESHOLD = -0.10  # Delta Z_SD^* >= -0.10 considered recovered to pre-storm seasonal baseline

# Colorblind-safe publication-grade palette from SPEC.md §2.6
COL_ISO = "#4E79A7"   # Muted slate blue (Isolated rainstorm)
COL_CMP = "#C85A53"   # Warm terracotta (Compound heatwave-rainstorm)
COL_BUF = "#59A14F"   # Sage green (Watershed natural buffer)
COL_GRY = "#6B7280"


def log_error_and_exit(context: str, exc: BaseException) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "stage0_pilot_gate",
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
    print(f"[FATAL] {context}: {exc}", file=sys.stderr)
    sys.exit(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_climatology_and_flags(panel_df: pl.DataFrame) -> dict[int, dict[str, np.ndarray]]:
    """
    Precompute per-lake numpy arrays for ultra-fast, exact event & heatwave detection:
      - 3-day cumulative precipitation P3d within each year (no cross-year bleeding)
      - DOY +-7 day moving window 90th percentile Tmax threshold across 1990-2019
      - Exceedance indicator & consecutive hot-day run lengths
    """
    print("[INFO] Precomputing per-lake climatology (DOY +-7d Tmax P90 & warm-season P3d quantiles)...")
    panel_df = panel_df.sort(["Hylak_id", "date"])

    # Partition by Hylak_id
    lake_dict: dict[int, dict[str, np.ndarray]] = {}
    for sub in panel_df.partition_by("Hylak_id", maintain_order=True):
        hid = int(sub["Hylak_id"][0])
        dates = sub["date"].to_numpy()
        years = sub["year"].to_numpy()
        months = sub["month"].to_numpy()
        doys = sub["doy"].to_numpy()
        tmax = sub["tmax_c"].to_numpy().astype(np.float64)
        precip = sub["precip_mm"].to_numpy().astype(np.float64)
        secchi = sub["secchi_m"].to_numpy().astype(np.float64)
        dz = sub["delta_zsd_star"].to_numpy().astype(np.float64)
        log_dz = sub["log_zsd_anom"].to_numpy().astype(np.float64)

        n = len(dates)
        # 3-day cumulative precipitation P3d (reset across year boundaries since Apr 1 - Nov 30 are discontinuous across years)
        p3d = np.full(n, np.nan, dtype=np.float64)
        for i in range(n):
            if i >= 2 and years[i] == years[i - 2]:
                p3d[i] = precip[i] + precip[i - 1] + precip[i - 2]
            elif i >= 1 and years[i] == years[i - 1]:
                p3d[i] = precip[i] + precip[i - 1]
            else:
                p3d[i] = precip[i]

        # Warm-season (May-Oct) P3d 90th and 95th percentile thresholds
        warm_mask = (months >= 5) & (months <= 10) & np.isfinite(p3d)
        p3d_q90 = float(np.quantile(p3d[warm_mask], 0.90))
        p3d_q95 = float(np.quantile(p3d[warm_mask], 0.95))

        # Calendar-day +-7d moving window Tmax 90th percentile across all 30 years
        unique_doys = np.unique(doys)
        doy_min, doy_max = int(unique_doys.min()), int(unique_doys.max())
        tmax_q90_by_doy = np.full(367, np.nan, dtype=np.float64)
        for d in range(doy_min, doy_max + 1):
            win = (doys >= d - 7) & (doys <= d + 7) & np.isfinite(tmax)
            if np.any(win):
                tmax_q90_by_doy[d] = float(np.quantile(tmax[win], 0.90))

        hot = tmax > tmax_q90_by_doy[doys]

        # Compute consecutive hot-day run length ending at each day (reset across year boundaries)
        hot_run = np.zeros(n, dtype=np.int16)
        for i in range(n):
            if hot[i]:
                if i > 0 and years[i] == years[i - 1]:
                    hot_run[i] = hot_run[i - 1] + 1
                else:
                    hot_run[i] = 1

        # Compute heatwave day flags for min duration 3 and 5:
        # Mark every day belonging to a hot run of length >= L
        hw_flags = {}
        for L in (3, 5):
            flag = np.zeros(n, dtype=bool)
            i = 0
            while i < n:
                if hot[i]:
                    j = i
                    while j + 1 < n and hot[j + 1] and years[j + 1] == years[i]:
                        j += 1
                    if (j - i + 1) >= L:
                        flag[i : j + 1] = True
                    i = j + 1
                else:
                    i += 1
            hw_flags[L] = flag

        lake_dict[hid] = {
            "dates": dates,
            "years": years,
            "months": months,
            "doys": doys,
            "tmax": tmax,
            "precip": precip,
            "p3d": p3d,
            "p3d_q90": p3d_q90,
            "p3d_q95": p3d_q95,
            "hw3": hw_flags[3],
            "hw5": hw_flags[5],
            "hot_run": hot_run,
            "secchi": secchi,
            "dz": dz,
            "log_dz": log_dz,
        }
    return lake_dict


def identify_events_and_observations(
    lake_dict: dict[int, dict[str, np.ndarray]],
    lakes_meta: pd.DataFrame,
    rain_q: float = 0.90,
    hw_min_days: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Identify declustered warm-season extreme rainstorm events (>= 21d separation),
    classify Compound vs Isolated (antecedent 14d heatwave window), and extract:
      1. event_df: 1 row per event with pre-storm & post-storm summary metrics + survival intervals
      2. obs_df: longitudinal in-situ clarity observations in [-14, +45] days around each event
    """
    meta_map = lakes_meta.set_index("Hylak_id").to_dict(orient="index")
    q_key = "p3d_q90" if abs(rain_q - 0.90) < 1e-6 else "p3d_q95"
    hw_key = "hw5" if hw_min_days == 5 else "hw3"

    event_rows: list[dict[str, Any]] = []
    obs_rows: list[dict[str, Any]] = []
    event_id_counter = 0

    for hid, d in lake_dict.items():
        thresh = d[q_key]
        if not np.isfinite(thresh) or thresh <= 0:
            continue

        p3d = d["p3d"]
        years = d["years"]
        months = d["months"]
        doys = d["doys"]
        dates = d["dates"]
        hw_flag = d[hw_key]
        tmax = d["tmax"]
        dz = d["dz"]
        log_dz = d["log_dz"]
        secchi = d["secchi"]
        n = len(dates)

        # Warm-season storm exceedance mask (May-Oct)
        exceed = (months >= 5) & (months <= 10) & (p3d >= thresh)

        # Chronological declustering: find contiguous exceedance episodes, pick episode peak day,
        # then enforce >= MIN_EVENT_GAP_DAYS (21 days) separation before the next storm peak.
        selected_indices: list[int] = []
        last_idx = -9999
        last_yr = -9999
        i = 0
        while i < n:
            if exceed[i]:
                j = i
                while j + 1 < n and exceed[j + 1] and years[j + 1] == years[i]:
                    j += 1
                # Peak 3-day rainfall index within this storm episode
                peak_idx = i + int(np.argmax(p3d[i : j + 1]))
                # Check 21-day separation from previous selected event in same year
                if years[peak_idx] != last_yr or (peak_idx - last_idx) >= MIN_EVENT_GAP_DAYS:
                    selected_indices.append(peak_idx)
                    last_idx = peak_idx
                    last_yr = int(years[peak_idx])
                i = j + 1
            else:
                i += 1

        lmeta = meta_map[hid]
        for idx in selected_indices:
            yr = int(years[idx])
            # Antecedent 14-day window [idx - 14, idx - 1] within same year
            ant_start = max(0, idx - HW_LOOKBACK_DAYS)
            while ant_start < idx and years[ant_start] != yr:
                ant_start += 1
            ant_hw_days = int(np.sum(hw_flag[ant_start:idx]))
            is_compound = 1 if ant_hw_days >= 1 else 0
            ant_max_tmax = float(np.nanmax(tmax[ant_start:idx])) if ant_start < idx else np.nan

            # Collect pre-storm [-14, -1] and post-storm [1, 45] in-situ observations
            pre_start = max(0, idx - 14)
            post_end = min(n - 1, idx + POST_MAX_DAY)

            pre_vals: list[float] = []
            post_t: list[int] = []
            post_dz: list[float] = []
            post_log_dz: list[float] = []
            post_secchi: list[float] = []

            for k in range(pre_start, post_end + 1):
                if years[k] != yr:
                    continue
                if not np.isfinite(dz[k]):
                    continue
                # Restrict clarity observations strictly to warm season (May-Oct) to avoid ice/turnover
                if months[k] < 5 or months[k] > 10:
                    continue
                lag = k - idx
                if -14 <= lag <= -1:
                    pre_vals.append(float(dz[k]))
                elif 1 <= lag <= POST_MAX_DAY:
                    post_t.append(int(lag))
                    post_dz.append(float(dz[k]))
                    post_log_dz.append(float(log_dz[k]))
                    post_secchi.append(float(secchi[k]))

            # Only retain events that have at least 1 post-storm in-situ clarity observation in [1, 45]
            if not post_t:
                continue

            event_id_counter += 1
            eid = event_id_counter
            pre_dz_mean = float(np.mean(pre_vals)) if pre_vals else np.nan

            # Check if a subsequent extreme storm happened within [1, 45] (for transparency/diagnostics)
            subseq_end = min(n, idx + POST_MAX_DAY + 1)
            subseq_storm = int(
                np.any((years[idx + MIN_EVENT_GAP_DAYS : subseq_end] == yr) & exceed[idx + MIN_EVENT_GAP_DAYS : subseq_end])
            ) if idx + MIN_EVENT_GAP_DAYS < subseq_end else 0

            # Interval-censored survival encoding for Calibration B (recovery to dz >= RECOVERY_THRESHOLD)
            # B2 (all tracked events with >= 2 obs in [1, 45]):
            #   - If first obs >= thresh: left-censored in (0, t_1]
            #   - If depressed at first obs and recovers at t_j: interval-censored in (t_{j-1}, t_j]
            #   - If never recovers by last obs t_k: right-censored in (t_k, inf)
            # B1 (shocked events with >= 2 obs where min obs in [1, 15] < thresh, tracking recovery AFTER shock):
            n_post_obs = len(post_t)
            b2_lower, b2_upper, b2_status = np.nan, np.nan, "insufficient"
            if n_post_obs >= 2:
                if post_dz[0] >= RECOVERY_THRESHOLD:
                    b2_lower, b2_upper, b2_status = 1e-3, float(post_t[0]), "left"
                else:
                    rec_idx = next((m for m in range(1, n_post_obs) if post_dz[m] >= RECOVERY_THRESHOLD), None)
                    if rec_idx is not None:
                        b2_lower, b2_upper, b2_status = float(post_t[rec_idx - 1]), float(post_t[rec_idx]), "interval"
                    else:
                        b2_lower, b2_upper, b2_status = float(post_t[-1]), np.inf, "right"

            # B1: events observed depressed (< -0.10) during shock window [1, 15] with at least 1 subsequent obs
            b1_lower, b1_upper, b1_status = np.nan, np.nan, "not_shocked"
            shock_depressed_indices = [m for m in range(n_post_obs) if post_t[m] <= SHOCK_END_DAY and post_dz[m] < RECOVERY_THRESHOLD]
            if shock_depressed_indices:
                first_dep = shock_depressed_indices[0]
                if first_dep < n_post_obs - 1:  # at least one follow-up obs after shock
                    # Find first recovery AFTER the deepest/first depressed shock observation
                    rec_idx = next((m for m in range(first_dep + 1, n_post_obs) if post_dz[m] >= RECOVERY_THRESHOLD), None)
                    if rec_idx is not None:
                        b1_lower = float(post_t[rec_idx - 1])
                        b1_upper = float(post_t[rec_idx])
                        b1_status = "interval"
                    else:
                        b1_lower = float(post_t[-1])
                        b1_upper = np.inf
                        b1_status = "right"

            shock_obs = [post_dz[m] for m in range(n_post_obs) if post_t[m] <= SHOCK_END_DAY]
            lag_obs = [post_dz[m] for m in range(n_post_obs) if post_t[m] > SHOCK_END_DAY]

            event_rows.append(
                {
                    "event_id": eid,
                    "Hylak_id": hid,
                    "event_date": str(dates[idx]),
                    "year": yr,
                    "month": int(months[idx]),
                    "doy": int(doys[idx]),
                    "compound": is_compound,
                    "ant_hw_days": ant_hw_days,
                    "ant_max_tmax": ant_max_tmax,
                    "p3d_mm": float(p3d[idx]),
                    "p3d_ratio": float(p3d[idx] / thresh),
                    "pre_dz_mean": pre_dz_mean,
                    "n_post_obs": n_post_obs,
                    "shock_dz_mean": float(np.mean(shock_obs)) if shock_obs else np.nan,
                    "lag_dz_mean": float(np.mean(lag_obs)) if lag_obs else np.nan,
                    "subseq_storm": subseq_storm,
                    "b1_lower": b1_lower,
                    "b1_upper": b1_upper,
                    "b1_status": b1_status,
                    "b2_lower": b2_lower,
                    "b2_upper": b2_upper,
                    "b2_status": b2_status,
                    "Depth_avg": float(lmeta["Depth_avg"]),
                    "Res_time": float(lmeta["Res_time"]),
                    "Lake_area": float(lmeta["Lake_area"]),
                    "nat_veg_frac": float(lmeta["nat_veg_frac"]) if pd.notna(lmeta["nat_veg_frac"]) else np.nan,
                }
            )

            # Store longitudinal rows (post-storm 1..45 plus pre-storm -14..-1 for baseline diagnostic)
            for k in range(pre_start, post_end + 1):
                if years[k] != yr or not np.isfinite(dz[k]) or months[k] < 5 or months[k] > 10:
                    continue
                lag = k - idx
                if lag == 0:
                    continue
                obs_rows.append(
                    {
                        "event_id": eid,
                        "Hylak_id": hid,
                        "year": yr,
                        "month": int(months[idx]),
                        "doy": int(doys[idx]),
                        "compound": is_compound,
                        "p3d_mm": float(p3d[idx]),
                        "p3d_ratio": float(p3d[idx] / thresh),
                        "lag_day": int(lag),
                        "delta_zsd_star": float(dz[k]),
                        "log_zsd_anom": float(log_dz[k]),
                        "secchi_m": float(secchi[k]),
                        "pre_dz_mean": pre_dz_mean,
                        "subseq_storm": subseq_storm,
                        "Depth_avg": float(lmeta["Depth_avg"]),
                        "Res_time": float(lmeta["Res_time"]),
                        "nat_veg_frac": float(lmeta["nat_veg_frac"]) if pd.notna(lmeta["nat_veg_frac"]) else np.nan,
                    }
                )

    events_df = pd.DataFrame(event_rows)
    obs_df = pd.DataFrame(obs_rows)
    if events_df.empty:
        raise RuntimeError(f"No events found for rain_q={rain_q}, hw_min_days={hw_min_days}")

    # Enforce strict within-lake self-control: retain only lakes with >=1 Compound AND >=1 Isolated event
    lake_counts = events_df.groupby(["Hylak_id", "compound"]).size().unstack(fill_value=0)
    paired_lakes = lake_counts[(lake_counts.get(0, 0) >= 1) & (lake_counts.get(1, 0) >= 1)].index
    events_paired = events_df[events_df["Hylak_id"].isin(paired_lakes)].copy()
    obs_paired = obs_df[obs_df["Hylak_id"].isin(paired_lakes)].copy()
    return events_paired, obs_paired


def fit_within_lake_fe_ols(df: pd.DataFrame, y_col: str, x_cols: list[str], cluster_col: str = "Hylak_id") -> dict[str, Any]:
    """
    Within-lake fixed-effects linear regression via exact Frisch-Waugh-Lovell (lake demeaning)
    with lake-clustered heteroskedasticity-robust standard errors (CR1).
    Exact match to OLS with lake dummies, using <50 MB RAM instead of an 800-column design matrix.
    """
    sub = df[[y_col, cluster_col] + x_cols].dropna().copy()
    n = len(sub)
    n_clusters = int(sub[cluster_col].nunique())
    if n < 30 or n_clusters < 10:
        return {"n_obs": n, "n_lakes": n_clusters, "error": "insufficient_sample"}

    # Demean y and all X within each lake (absorbs lake fixed effects)
    y_dm = sub[y_col] - sub.groupby(cluster_col)[y_col].transform("mean")
    X_dm = pd.DataFrame(index=sub.index)
    for col in x_cols:
        X_dm[col] = sub[col] - sub.groupby(cluster_col)[col].transform("mean")

    # Drop any collinear / zero-variance columns
    keep = [c for c in X_dm.columns if X_dm[c].std() > 1e-10]
    X_dm = X_dm[keep]

    model = sm.OLS(y_dm, X_dm)
    # Cluster-robust SEs with small-sample degrees-of-freedom adjustment for absorbed lake FEs
    res = model.fit(cov_type="cluster", cov_kwds={"groups": sub[cluster_col].to_numpy()})

    # Adjust SEs by sqrt((n - k) / (n - n_clusters - k)) for exact absorbed-FE DoF
    k = len(keep)
    dof_scale = math.sqrt(max(1.0, (n - k) / max(1, n - n_clusters - k)))

    out: dict[str, Any] = {"n_obs": n, "n_lakes": n_clusters, "params": {}}
    for col in keep:
        b = float(res.params[col])
        se = float(res.bse[col]) * dof_scale
        t_stat = b / se if se > 0 else np.nan
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=max(1, n_clusters - 1))) if np.isfinite(t_stat) else np.nan
        ci_lo = b - stats.t.ppf(0.975, df=max(1, n_clusters - 1)) * se
        ci_hi = b + stats.t.ppf(0.975, df=max(1, n_clusters - 1)) * se
        out["params"][col] = {
            "coef": b,
            "se": se,
            "ci95": [float(ci_lo), float(ci_hi)],
            "t": float(t_stat),
            "p": p_val,
        }
    return out


def prepare_month_dummies(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = df.copy()
    m_cols = []
    for m in sorted(df["month"].unique())[1:]:
        cname = f"m_{int(m)}"
        df[cname] = (df["month"] == m).astype(float)
        m_cols.append(cname)
    return df, m_cols


def run_within_lake_matched_pairs(events_df: pd.DataFrame, obs_df: pd.DataFrame) -> dict[str, Any]:
    """
    Strict within-lake 1-to-1 nearest-neighbor matching (same lake, |P3d diff| <= 15%, |DOY diff| <= 30d)
    as a covariate-balanced counterfactual check.
    """
    matched_eids_cmp = []
    matched_eids_iso = []
    pair_p3d_diffs = []
    pair_doy_diffs = []

    for hid, grp in events_df.groupby("Hylak_id"):
        cmps = grp[grp["compound"] == 1]
        isos = grp[grp["compound"] == 0]
        if cmps.empty or isos.empty:
            continue
        iso_used = set()
        for _, crow in cmps.iterrows():
            cand = isos[~isos["event_id"].isin(iso_used)].copy()
            if cand.empty:
                break
            cand["p_rel_diff"] = (cand["p3d_mm"] - crow["p3d_mm"]).abs() / crow["p3d_mm"]
            cand["doy_diff"] = (cand["doy"] - crow["doy"]).abs()
            cand = cand[(cand["p_rel_diff"] <= 0.15) & (cand["doy_diff"] <= 30)]
            if cand.empty:
                continue
            cand["score"] = cand["p_rel_diff"] + cand["doy_diff"] / 100.0
            best = cand.sort_values("score").iloc[0]
            iso_used.add(int(best["event_id"]))
            matched_eids_cmp.append(int(crow["event_id"]))
            matched_eids_iso.append(int(best["event_id"]))
            pair_p3d_diffs.append(float((crow["p3d_mm"] - best["p3d_mm"]) / best["p3d_mm"]))
            pair_doy_diffs.append(float(crow["doy"] - best["doy"]))

    keep_eids = set(matched_eids_cmp) | set(matched_eids_iso)
    m_obs = obs_df[obs_df["event_id"].isin(keep_eids)].copy()
    m_obs_post = m_obs[m_obs["lag_day"] >= 1].copy()
    m_obs_post, m_cols = prepare_month_dummies(m_obs_post)

    shock_res = fit_within_lake_fe_ols(m_obs_post[m_obs_post["lag_day"] <= SHOCK_END_DAY], "delta_zsd_star", ["compound", "p3d_mm"] + m_cols)
    lag_res = fit_within_lake_fe_ols(m_obs_post[m_obs_post["lag_day"] > SHOCK_END_DAY], "delta_zsd_star", ["compound", "p3d_mm"] + m_cols)

    return {
        "n_matched_pairs": len(matched_eids_cmp),
        "mean_rel_p3d_diff_pct": float(100.0 * np.mean(pair_p3d_diffs)) if pair_p3d_diffs else np.nan,
        "mean_doy_diff_days": float(np.mean(pair_doy_diffs)) if pair_doy_diffs else np.nan,
        "shock_1_15d": shock_res.get("params", {}).get("compound", {}),
        "lag_16_45d": lag_res.get("params", {}).get("compound", {}),
    }


def run_calibration_b_survival(events_df: pd.DataFrame) -> dict[str, Any]:
    """
    Calibration B: Interval-censored survival analysis using lifelines.
      - B1: Shocked & tracked events (depressed < -0.10 in days 1-15 with >=1 follow-up obs)
      - B2: All tracked events with >= 2 post-storm observations in [1, 45]
    Fits nonparametric Turnbull (KM interval-censored) median recovery times and
    Weibull + LogNormal AFT interval-censored regressions controlling for rainfall & month.
    """
    out: dict[str, Any] = {}

    for label, lcol, ucol, scol, valid_statuses in [
        ("B1_shocked_events", "b1_lower", "b1_upper", "b1_status", {"interval", "right"}),
        ("B2_all_tracked_events", "b2_lower", "b2_upper", "b2_status", {"left", "interval", "right"}),
    ]:
        sub = events_df[events_df[scol].isin(valid_statuses)].copy()
        # Restrict to lakes having at least 1 compound and 1 isolated event in this subset?
        # Keep full paired-lake events and report lake count; also control for Depth_avg, p3d_mm, month
        n_total = len(sub)
        n_cmp = int((sub["compound"] == 1).sum())
        n_iso = int((sub["compound"] == 0).sum())
        if n_cmp < 20 or n_iso < 20:
            out[label] = {"n_total": n_total, "n_compound": n_cmp, "n_isolated": n_iso, "error": "insufficient_sample"}
            continue

        # Nonparametric Turnbull / KM interval-censored median recovery times
        medians = {}
        surv_curves = {}
        for grp_val, grp_name in [(0, "isolated"), (1, "compound")]:
            g = sub[sub["compound"] == grp_val]
            kmf = KaplanMeierFitter()
            kmf.fit_interval_censoring(g[lcol].to_numpy(), g[ucol].to_numpy())
            med_obj = kmf.median_survival_time_
            if isinstance(med_obj, pd.DataFrame):
                vals_m = med_obj.iloc[0].to_numpy(dtype=float)
                med = float(np.nanmean(vals_m)) if np.all(np.isfinite(vals_m)) else np.inf
            elif isinstance(med_obj, pd.Series):
                vals_m = med_obj.to_numpy(dtype=float)
                med = float(np.nanmean(vals_m)) if np.all(np.isfinite(vals_m)) else np.inf
            else:
                med = float(med_obj)
            medians[grp_name] = med if np.isfinite(med) else None
            # Sample survival function on integer days 1..45 for plotting/diagnostics
            sf = kmf.survival_function_
            sf_mid = sf.mean(axis=1)
            grid = np.arange(1, 46, dtype=float)
            vals = [float(sf_mid.loc[sf_mid.index <= t].iloc[-1]) if np.any(sf_mid.index <= t) else 1.0 for t in grid]
            surv_curves[grp_name] = {"days": grid.tolist(), "surv_prob": vals}

        # Parametric AFT interval-censored models (Weibull & LogNormal)
        aft_df = sub[[lcol, ucol, "compound", "p3d_mm", "Depth_avg", "month"]].dropna().copy()
        aft_df["log_p3d"] = np.log1p(aft_df["p3d_mm"])
        aft_df["log_depth"] = np.log1p(aft_df["Depth_avg"])
        aft_df["sin_mo"] = np.sin(2.0 * np.pi * aft_df["month"] / 12.0)
        aft_df["cos_mo"] = np.cos(2.0 * np.pi * aft_df["month"] / 12.0)
        covs = ["compound", "log_p3d", "log_depth", "sin_mo", "cos_mo"]

        aft_results = {}
        for mname, fitter_cls in [("weibull_aft", WeibullAFTFitter), ("lognormal_aft", LogNormalAFTFitter)]:
            try:
                fitter = fitter_cls(penalizer=0.01)
                fitter.fit_interval_censoring(aft_df[[lcol, ucol] + covs], lower_bound_col=lcol, upper_bound_col=ucol)
                summ = fitter.summary
                # Main location parameter ('lambda_' for Weibull, 'mu_' for LogNormal)
                loc_param = "lambda_" if mname == "weibull_aft" else "mu_"
                row = summ.loc[(loc_param, "compound")]
                # Predict median recovery time for compound=0 vs compound=1 at mean covariates
                base_cov = aft_df[covs].mean().to_frame().T
                c0 = base_cov.copy(); c0["compound"] = 0.0
                c1 = base_cov.copy(); c1["compound"] = 1.0
                med0 = float(fitter.predict_median(c0).iloc[0])
                med1 = float(fitter.predict_median(c1).iloc[0])
                aft_results[mname] = {
                    "coef_log_tr": float(row["coef"]),
                    "time_ratio": float(row["exp(coef)"]),
                    "time_ratio_ci95": [float(row["exp(coef) lower 95%"]), float(row["exp(coef) upper 95%"])],
                    "p": float(row["p"]),
                    "pred_median_isolated_days": med0,
                    "pred_median_compound_days": med1,
                    "pred_median_diff_days": med1 - med0,
                    "aic": float(fitter.AIC_),
                }
            except Exception as exc:
                aft_results[mname] = {"error": str(exc)}

        out[label] = {
            "n_total": n_total,
            "n_compound": n_cmp,
            "n_isolated": n_iso,
            "n_lakes": int(sub["Hylak_id"].nunique()),
            "status_counts": sub[scol].value_counts().to_dict(),
            "turnbull_median_days": medians,
            "aft_models": aft_results,
            "surv_curves": surv_curves,
        }
    return out


def run_specification(
    lake_dict: dict[int, dict[str, np.ndarray]],
    lakes_meta: pd.DataFrame,
    rain_q: float,
    hw_min_days: int,
    full_diagnostics: bool = False,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Run full Calibration A, B (and optionally C + binned curves) for one (rain_q, hw_min_days) spec."""
    events_df, obs_df = identify_events_and_observations(lake_dict, lakes_meta, rain_q=rain_q, hw_min_days=hw_min_days)

    n_lakes = int(events_df["Hylak_id"].nunique())
    n_cmp_ev = int((events_df["compound"] == 1).sum())
    n_iso_ev = int((events_df["compound"] == 0).sum())
    obs_post = obs_df[obs_df["lag_day"] >= 1].copy()
    obs_pre = obs_df[obs_df["lag_day"] < 0].copy()

    # Covariate balance between Compound and Isolated events (within paired lakes)
    ev_cmp = events_df[events_df["compound"] == 1]
    ev_iso = events_df[events_df["compound"] == 0]
    p3d_diff_pct = float(100.0 * (ev_cmp["p3d_mm"].mean() - ev_iso["p3d_mm"].mean()) / ev_iso["p3d_mm"].mean())
    doy_diff = float(ev_cmp["doy"].mean() - ev_iso["doy"].mean())

    # Calibration A: Longitudinal Lake-FE regressions with lake-clustered SEs
    obs_post_m, m_cols = prepare_month_dummies(obs_post)
    obs_pre_m, pre_m_cols = prepare_month_dummies(obs_pre)

    # Pre-storm diagnostic [-14, -1]
    pre_fe = fit_within_lake_fe_ols(obs_pre_m, "delta_zsd_star", ["compound", "p3d_mm"] + pre_m_cols)

    # Shock period [1, 15]
    shock_df = obs_post_m[obs_post_m["lag_day"] <= SHOCK_END_DAY]
    shock_fe = fit_within_lake_fe_ols(shock_df, "delta_zsd_star", ["compound", "p3d_mm"] + m_cols)
    shock_fe_log = fit_within_lake_fe_ols(shock_df, "log_zsd_anom", ["compound", "p3d_mm"] + m_cols)

    # Lagged recovery period [16, 45]
    lag_df = obs_post_m[obs_post_m["lag_day"] > SHOCK_END_DAY]
    lag_fe = fit_within_lake_fe_ols(lag_df, "delta_zsd_star", ["compound", "p3d_mm"] + m_cols)
    lag_fe_log = fit_within_lake_fe_ols(lag_df, "log_zsd_anom", ["compound", "p3d_mm"] + m_cols)

    # Full recovery slope model [1, 45]: Compound + t + Compound*t + P3d + Month + Lake FE
    obs_post_m["comp_x_t"] = obs_post_m["compound"] * obs_post_m["lag_day"]
    slope_fe = fit_within_lake_fe_ols(
        obs_post_m, "delta_zsd_star", ["compound", "lag_day", "comp_x_t", "p3d_mm"] + m_cols
    )

    # Net post-minus-pre clarity change diagnostic (for events with pre-storm obs)
    net_df = obs_post_m.dropna(subset=["pre_dz_mean"]).copy()
    net_df["net_dz"] = net_df["delta_zsd_star"] - net_df["pre_dz_mean"]
    net_shock_fe = fit_within_lake_fe_ols(net_df[net_df["lag_day"] <= SHOCK_END_DAY], "net_dz", ["compound", "p3d_mm"] + m_cols)
    net_lag_fe = fit_within_lake_fe_ols(net_df[net_df["lag_day"] > SHOCK_END_DAY], "net_dz", ["compound", "p3d_mm"] + m_cols)

    # Calibration B: Interval-censored survival
    cal_b = run_calibration_b_survival(events_df)

    spec_res: dict[str, Any] = {
        "rain_q": rain_q,
        "hw_min_days": hw_min_days,
        "sample": {
            "paired_lakes": n_lakes,
            "compound_events": n_cmp_ev,
            "isolated_events": n_iso_ev,
            "post_clarity_obs": int(len(obs_post)),
            "shock_1_15_obs": int(len(shock_df)),
            "lag_16_45_obs": int(len(lag_df)),
            "pre_14_1_obs": int(len(obs_pre)),
        },
        "covariate_balance": {
            "compound_mean_p3d_mm": float(ev_cmp["p3d_mm"].mean()),
            "isolated_mean_p3d_mm": float(ev_iso["p3d_mm"].mean()),
            "p3d_diff_pct": p3d_diff_pct,
            "compound_mean_doy": float(ev_cmp["doy"].mean()),
            "isolated_mean_doy": float(ev_iso["doy"].mean()),
            "doy_diff_days": doy_diff,
            "compound_mean_ant_tmax_c": float(ev_cmp["ant_max_tmax"].mean()),
            "isolated_mean_ant_tmax_c": float(ev_iso["ant_max_tmax"].mean()),
        },
        "calibration_a_fe": {
            "pre_storm_m14_m1": pre_fe.get("params", {}).get("compound", {}),
            "shock_1_15d": shock_fe.get("params", {}).get("compound", {}),
            "lag_16_45d": lag_fe.get("params", {}).get("compound", {}),
            "shock_1_15d_log": shock_fe_log.get("params", {}).get("compound", {}),
            "lag_16_45d_log": lag_fe_log.get("params", {}).get("compound", {}),
            "slope_model": {
                "compound_intercept": slope_fe.get("params", {}).get("compound", {}),
                "time_slope_per_day": slope_fe.get("params", {}).get("lag_day", {}),
                "compound_x_time_slope": slope_fe.get("params", {}).get("comp_x_t", {}),
            },
            "net_post_minus_pre": {
                "n_obs_with_pre": int(len(net_df)),
                "shock_1_15d": net_shock_fe.get("params", {}).get("compound", {}),
                "lag_16_45d": net_lag_fe.get("params", {}).get("compound", {}),
            },
        },
        "calibration_b_survival": cal_b,
    }

    if full_diagnostics:
        # MixedLM verification (random lake intercept) on shock and lag windows
        mixed_res = {}
        for wname, wdf in [("shock_1_15d", shock_df), ("lag_16_45d", lag_df)]:
            try:
                md = smf.mixedlm("delta_zsd_star ~ compound + p3d_mm + C(month)", wdf, groups=wdf["Hylak_id"])
                mfit = md.fit(reml=True, method="lbfgs")
                b = float(mfit.params["compound"])
                se = float(mfit.bse["compound"])
                p = float(mfit.pvalues["compound"])
                mixed_res[wname] = {"coef": b, "se": se, "ci95": [b - 1.96 * se, b + 1.96 * se], "p": p}
            except Exception as exc:
                mixed_res[wname] = {"error": str(exc)}
        spec_res["calibration_a_mixedlm"] = mixed_res

        # Strict within-lake 1-to-1 matched pairs check
        spec_res["matched_pairs_1to1"] = run_within_lake_matched_pairs(events_df, obs_df)

        # Clean post-storm subset without subsequent overlapping storm
        clean_post = obs_post_m[obs_post_m["subseq_storm"] == 0]
        spec_res["no_subseq_storm_sensitivity"] = {
            "n_obs": int(len(clean_post)),
            "shock_1_15d": fit_within_lake_fe_ols(
                clean_post[clean_post["lag_day"] <= SHOCK_END_DAY], "delta_zsd_star", ["compound", "p3d_mm"] + m_cols
            ).get("params", {}).get("compound", {}),
            "lag_16_45d": fit_within_lake_fe_ols(
                clean_post[clean_post["lag_day"] > SHOCK_END_DAY], "delta_zsd_star", ["compound", "p3d_mm"] + m_cols
            ).get("params", {}).get("compound", {}),
        }

        # Binned recovery curve (pre-storm [-14, -1] + 5-day bins across [1, 45])
        # Compute lake-demeaned residualized means adjusting for month & lake FE for visual clarity
        bins = [(-14, -1, -7.5, "Pre"), (1, 5, 3.0, "1-5"), (6, 10, 8.0, "6-10"), (11, 15, 13.0, "11-15"),
                (16, 20, 18.0, "16-20"), (21, 25, 23.0, "21-25"), (26, 30, 28.0, "26-30"),
                (31, 35, 33.0, "31-35"), (36, 40, 38.0, "36-40"), (41, 45, 43.0, "41-45")]
        # Demean by lake overall in obs_df so between-lake level shifts cancel out cleanly
        obs_curve = obs_df.copy()
        obs_curve["dz_adj"] = obs_curve["delta_zsd_star"] - obs_curve.groupby("Hylak_id")["delta_zsd_star"].transform("mean")

        binned_curve = []
        for lo, hi, mid, lbl in bins:
            sub_b = obs_curve[(obs_curve["lag_day"] >= lo) & (obs_curve["lag_day"] <= hi)]
            rec = {"bin": lbl, "mid_day": mid, "lo": lo, "hi": hi}
            for cval, cname in [(0, "isolated"), (1, "compound")]:
                g = sub_b[sub_b["compound"] == cval]
                # Cluster-robust SE by lake for bin mean
                lake_means = g.groupby("Hylak_id")["dz_adj"].agg(["mean", "count"])
                # Weighted mean = overall sample mean; cluster SE via delta method on lake sums
                mu = float(g["dz_adj"].mean()) if len(g) else np.nan
                if len(lake_means) >= 2:
                    # Cluster-robust variance of sample mean
                    n_tot = len(g)
                    w_res = g.assign(r=g["dz_adj"] - mu).groupby("Hylak_id")["r"].sum().to_numpy()
                    g_cnt = len(w_res)
                    se = float(math.sqrt((g_cnt / (g_cnt - 1)) * np.sum(w_res ** 2)) / n_tot)
                else:
                    se = np.nan
                rec[cname] = {"mean": mu, "se": se, "ci95": [mu - 1.96 * se, mu + 1.96 * se], "n_obs": int(len(g)), "n_lakes": int(len(lake_means))}
            # Bin-level FE difference (Compound - Isolated)
            sub_b_m, b_m_cols = prepare_month_dummies(sub_b)
            fe_b = fit_within_lake_fe_ols(sub_b_m, "delta_zsd_star", ["compound", "p3d_mm"] + b_m_cols)
            rec["fe_diff"] = fe_b.get("params", {}).get("compound", {})
            binned_curve.append(rec)
        spec_res["binned_recovery_curve"] = binned_curve

        # Calibration C: Preliminary Buffer Gradients (H2 Depth & Residence Time; H3 Natural Vegetation)
        cal_c: dict[str, Any] = {}
        depth_med = float(events_df.drop_duplicates("Hylak_id")["Depth_avg"].median())
        res_med = float(events_df.drop_duplicates("Hylak_id")["Res_time"].replace(-1, np.nan).median())
        nv_med = float(events_df.drop_duplicates("Hylak_id")["nat_veg_frac"].median())
        nv_q33 = float(events_df.drop_duplicates("Hylak_id")["nat_veg_frac"].quantile(1 / 3))
        nv_q67 = float(events_df.drop_duplicates("Hylak_id")["nat_veg_frac"].quantile(2 / 3))

        # H2: Shallow vs Deep (split at median Depth_avg, plus <=3m vs >6m contrast)
        h2_strata = {}
        for sname, mask in [
            (f"shallow_le_{depth_med:.1f}m", obs_post_m["Depth_avg"] <= depth_med),
            (f"deep_gt_{depth_med:.1f}m", obs_post_m["Depth_avg"] > depth_med),
            ("very_shallow_le_3m", obs_post_m["Depth_avg"] <= 3.0),
            ("deep_gt_6m", obs_post_m["Depth_avg"] > 6.0),
        ]:
            sdf = obs_post_m[mask]
            h2_strata[sname] = {
                "n_lakes": int(sdf["Hylak_id"].nunique()),
                "shock_1_15d": fit_within_lake_fe_ols(
                    sdf[sdf["lag_day"] <= SHOCK_END_DAY], "delta_zsd_star", ["compound", "p3d_mm"] + m_cols
                ).get("params", {}).get("compound", {}),
                "lag_16_45d": fit_within_lake_fe_ols(
                    sdf[sdf["lag_day"] > SHOCK_END_DAY], "delta_zsd_star", ["compound", "p3d_mm"] + m_cols
                ).get("params", {}).get("compound", {}),
            }

        # Formal continuous interaction: compound * log(Depth_avg)
        int_df = obs_post_m.copy()
        int_df["log_depth_c"] = np.log(int_df["Depth_avg"].clip(lower=0.1)) - np.log(depth_med)
        int_df["cmp_x_log_depth"] = int_df["compound"] * int_df["log_depth_c"]
        h2_int_shock = fit_within_lake_fe_ols(
            int_df[int_df["lag_day"] <= SHOCK_END_DAY], "delta_zsd_star", ["compound", "cmp_x_log_depth", "p3d_mm"] + m_cols
        )
        h2_int_lag = fit_within_lake_fe_ols(
            int_df[int_df["lag_day"] > SHOCK_END_DAY], "delta_zsd_star", ["compound", "cmp_x_log_depth", "p3d_mm"] + m_cols
        )
        cal_c["H2_depth"] = {
            "median_depth_m": depth_med,
            "median_res_time_d": res_med,
            "strata": h2_strata,
            "interaction_cmp_x_log_depth": {
                "shock_1_15d": h2_int_shock.get("params", {}).get("cmp_x_log_depth", {}),
                "lag_16_45d": h2_int_lag.get("params", {}).get("cmp_x_log_depth", {}),
            },
        }

        # H3: Watershed Natural Vegetation Cover (low vs high + tertiles + continuous interaction)
        h3_strata = {}
        valid_nv = obs_post_m.dropna(subset=["nat_veg_frac"]).copy()
        for sname, mask in [
            ("low_natveg_lt_0.70", valid_nv["nat_veg_frac"] < 0.70),
            ("high_natveg_ge_0.85", valid_nv["nat_veg_frac"] >= 0.85),
            (f"tertile1_le_{nv_q33:.2f}", valid_nv["nat_veg_frac"] <= nv_q33),
            (f"tertile2_{nv_q33:.2f}_{nv_q67:.2f}", (valid_nv["nat_veg_frac"] > nv_q33) & (valid_nv["nat_veg_frac"] <= nv_q67)),
            (f"tertile3_gt_{nv_q67:.2f}", valid_nv["nat_veg_frac"] > nv_q67),
        ]:
            sdf = valid_nv[mask]
            h3_strata[sname] = {
                "n_lakes": int(sdf["Hylak_id"].nunique()),
                "shock_1_15d": fit_within_lake_fe_ols(
                    sdf[sdf["lag_day"] <= SHOCK_END_DAY], "delta_zsd_star", ["compound", "p3d_mm"] + m_cols
                ).get("params", {}).get("compound", {}),
                "lag_16_45d": fit_within_lake_fe_ols(
                    sdf[sdf["lag_day"] > SHOCK_END_DAY], "delta_zsd_star", ["compound", "p3d_mm"] + m_cols
                ).get("params", {}).get("compound", {}),
            }

        valid_nv["nv_c"] = valid_nv["nat_veg_frac"] - nv_med
        valid_nv["cmp_x_nv"] = valid_nv["compound"] * valid_nv["nv_c"]
        h3_int_shock = fit_within_lake_fe_ols(
            valid_nv[valid_nv["lag_day"] <= SHOCK_END_DAY], "delta_zsd_star", ["compound", "cmp_x_nv", "p3d_mm"] + m_cols
        )
        h3_int_lag = fit_within_lake_fe_ols(
            valid_nv[valid_nv["lag_day"] > SHOCK_END_DAY], "delta_zsd_star", ["compound", "cmp_x_nv", "p3d_mm"] + m_cols
        )
        cal_c["H3_natural_veg"] = {
            "median_nat_veg": nv_med,
            "tertile_cuts": [nv_q33, nv_q67],
            "strata": h3_strata,
            "interaction_cmp_x_natveg": {
                "shock_1_15d": h3_int_shock.get("params", {}).get("cmp_x_nv", {}),
                "lag_16_45d": h3_int_lag.get("params", {}).get("cmp_x_nv", {}),
            },
        }
        spec_res["calibration_c_buffers"] = cal_c

    return spec_res, events_df, obs_df


def make_diagnostic_figure(baseline: dict[str, Any]) -> dict[str, Any]:
    """
    Generate outputs/figures/stage0_pilot_recovery_curve.pdf (+ 300 DPI PNG)
    following publication-grade standards (SPEC.md §2.6) and run automated PyMuPDF bbox audit.
    """
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.labelsize": 8.0,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    # Double-column Nature width: 183 mm = 7.205 in
    fig_w = 183.0 / 25.4
    fig_h = 80.0 / 25.4
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(fig_w, fig_h), gridspec_kw={"width_ratios": [1.30, 1.0]}
    )

    # --- Panel a: Post-storm 1-45 day recovery trajectories (with Pre-storm anchor) ---
    curve = baseline["binned_recovery_curve"]
    post_bins = [b for b in curve if b["lo"] >= 1]
    pre_bin = [b for b in curve if b["lo"] < 0][0]

    days = np.array([b["mid_day"] for b in post_bins])
    iso_mu = np.array([b["isolated"]["mean"] for b in post_bins])
    iso_lo = np.array([b["isolated"]["ci95"][0] for b in post_bins])
    iso_hi = np.array([b["isolated"]["ci95"][1] for b in post_bins])

    cmp_mu = np.array([b["compound"]["mean"] for b in post_bins])
    cmp_lo = np.array([b["compound"]["ci95"][0] for b in post_bins])
    cmp_hi = np.array([b["compound"]["ci95"][1] for b in post_bins])

    # Shade shock window (1-15d) vs lagged recovery window (16-45d)
    ax1.axvspan(0, 15.5, color="#F3F4F6", alpha=0.85, zorder=0)
    ax1.axvline(0, color="#374151", lw=0.8, ls="--", zorder=1)
    ax1.axvline(15.5, color="#9CA3AF", lw=0.6, ls=":", zorder=1)
    ax1.axhline(0, color="#9CA3AF", lw=0.6, ls="-", zorder=1)

    # Pre-storm markers at x = -5
    pre_x_iso, pre_x_cmp = -5.6, -4.0
    ax1.errorbar(
        [pre_x_iso], [pre_bin["isolated"]["mean"]],
        yerr=[[pre_bin["isolated"]["mean"] - pre_bin["isolated"]["ci95"][0]], [pre_bin["isolated"]["ci95"][1] - pre_bin["isolated"]["mean"]]],
        fmt="o", color=COL_ISO, ms=3.8, capsize=2.0, lw=1.0, zorder=4
    )
    ax1.errorbar(
        [pre_x_cmp], [pre_bin["compound"]["mean"]],
        yerr=[[pre_bin["compound"]["mean"] - pre_bin["compound"]["ci95"][0]], [pre_bin["compound"]["ci95"][1] - pre_bin["compound"]["mean"]]],
        fmt="s", color=COL_CMP, ms=3.8, capsize=2.0, lw=1.0, zorder=4
    )

    # Post-storm curves + 95% CI ribbons
    ax1.fill_between(days, iso_lo, iso_hi, color=COL_ISO, alpha=0.18, lw=0, zorder=2)
    ax1.plot(days, iso_mu, "-o", color=COL_ISO, lw=1.35, ms=3.4, label=f"Isolated storm (n={baseline['sample']['isolated_events']:,})", zorder=4)

    ax1.fill_between(days, cmp_lo, cmp_hi, color=COL_CMP, alpha=0.20, lw=0, zorder=3)
    ax1.plot(days, cmp_mu, "-s", color=COL_CMP, lw=1.35, ms=3.4, label=f"Compound shock (n={baseline['sample']['compound_events']:,})", zorder=5)

    # Dynamic y-limits with clean separation for legend & annotations
    all_vals = np.concatenate([iso_lo, iso_hi, cmp_lo, cmp_hi, [pre_bin["isolated"]["ci95"][0], pre_bin["isolated"]["ci95"][1], pre_bin["compound"]["ci95"][0], pre_bin["compound"]["ci95"][1]]])
    ymin, ymax = float(np.nanmin(all_vals)), float(np.nanmax(all_vals))
    yrng = max(0.06, ymax - ymin)
    ax1.set_ylim(ymin - 0.36 * yrng, ymax + 0.36 * yrng)
    ax1.set_xlim(-9.2, 46.5)

    y_top = ymax + 0.28 * yrng
    ax1.text(7.75, y_top, "Shock\n(1–15 d)", ha="center", va="top", fontsize=6.5, color="#4B5563")
    ax1.text(30.5, y_top, "Lagged recovery\n(16–45 d)", ha="center", va="top", fontsize=6.5, color="#4B5563")
    ax1.text(-4.8, ymin - 0.28 * yrng, "Pre\n(-14..-1)", ha="center", va="bottom", fontsize=6.2, color="#4B5563")

    ax1.set_xlabel("Days relative to extreme rainstorm peak (d)")
    ax1.set_ylabel(r"Deseasonalized clarity anomaly, $\Delta Z_{\mathrm{SD}}\,^*$")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#D1D5DB", framealpha=0.96, fontsize=6.6)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.text(-0.15, 1.05, "a", transform=ax1.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    # --- Panel b: Forest plot of Compound - Isolated FE effects across windows & H2/H3 strata ---
    cal_a = baseline["calibration_a_fe"]
    cal_c = baseline["calibration_c_buffers"]
    depth_med = cal_c["H2_depth"]["median_depth_m"]

    rows_b = [
        ("All lakes (1–15 d)", cal_a["shock_1_15d"], COL_CMP),
        ("All lakes (16–45 d)", cal_a["lag_16_45d"], COL_CMP),
        (f"Shallow \u2264{depth_med:.1f} m (Lag)", cal_c["H2_depth"]["strata"][f"shallow_le_{depth_med:.1f}m"]["lag_16_45d"], COL_ISO),
        (f"Deep >{depth_med:.1f} m (Lag)", cal_c["H2_depth"]["strata"][f"deep_gt_{depth_med:.1f}m"]["lag_16_45d"], COL_ISO),
        ("Nat. veg <70% (Lag)", cal_c["H3_natural_veg"]["strata"]["low_natveg_lt_0.70"]["lag_16_45d"], COL_BUF),
        ("Nat. veg \u226585% (Lag)", cal_c["H3_natural_veg"]["strata"]["high_natveg_ge_0.85"]["lag_16_45d"], COL_BUF),
    ]

    y_pos = np.arange(len(rows_b))[::-1]
    ax2.axvline(0.0, color="#374151", lw=0.8, ls="--", zorder=1)
    xs = [r[1]["ci95"] for r in rows_b if r[1] and "ci95" in r[1]]
    x_min = min(min(v[0] for v in xs), -0.02)
    x_max = max(max(v[1] for v in xs), 0.005)
    p_col_x = max(0.006, x_max + 0.006)

    for yp, (lbl, stat, col) in zip(y_pos, rows_b):
        if not stat or "coef" not in stat:
            continue
        b = stat["coef"]
        lo, hi = stat["ci95"]
        p = stat["p"]
        ax2.errorbar(
            [b], [yp], xerr=[[b - lo], [hi - b]],
            fmt="o", color=col, ms=4.3, lw=1.25, capsize=2.4, zorder=4
        )
        p_txt = f"p = {p:.3f}" if p >= 0.001 else "p < 0.001"
        ax2.text(p_col_x, yp, p_txt, va="center", ha="left", fontsize=6.3, color="#374151")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows_b], fontsize=6.8)
    ax2.set_xlabel(r"Compound vs. Isolated $\Delta Z_{\mathrm{SD}}\,^*$ (95% CI)")
    xrng = max(0.05, x_max - x_min)
    ax2.set_xlim(x_min - 0.10 * xrng, p_col_x + 0.44 * xrng)
    ax2.set_ylim(-0.6, len(rows_b) - 0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.text(-0.42, 1.05, "b", transform=ax2.transAxes, fontsize=9.0, fontweight="bold", va="bottom", ha="left")

    fig.subplots_adjust(left=0.095, right=0.985, top=0.90, bottom=0.17, wspace=0.56)
    fig.savefig(FIG_PDF, format="pdf")
    fig.savefig(FIG_PNG, format="png", dpi=300)
    plt.close(fig)

    # Automated PyMuPDF bounding-box audit (SPEC.md §2.6)
    doc = pymupdf.open(FIG_PDF)
    page = doc[0]
    rect = page.rect
    words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
    clipped = []
    margin = 1.0  # 1 pt safety margin from page boundary
    for w in words:
        x0, y0, x1, y1, txt = w[:5]
        if x0 < margin or y0 < margin or x1 > rect.width - margin or y1 > rect.height - margin:
            clipped.append({"text": txt, "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]})

    # Check text block overlaps between distinct text objects (ignoring single mathtext subscript/stem pairs in same block)
    blocks = page.get_text("dict").get("blocks", [])
    line_boxes = []
    for b_idx, blk in enumerate(blocks):
        if blk.get("type", 0) != 0:
            continue
        blk_rect = pymupdf.Rect(blk["bbox"])
        txt = " ".join(
            "".join(sp.get("text", "") for sp in ln.get("spans", [])).strip()
            for ln in blk.get("lines", [])
        ).strip()
        if txt:
            line_boxes.append((b_idx, txt, blk_rect))

    overlaps = []
    for i in range(len(line_boxes)):
        for j in range(i + 1, len(line_boxes)):
            inter = line_boxes[i][2] & line_boxes[j][2]
            if not inter.is_empty and inter.get_area() > 0.5:
                overlaps.append({"a": line_boxes[i][1], "b": line_boxes[j][1], "area_pt2": round(inter.get_area(), 2)})
    doc.close()

    audit = {
        "pdf_path": str(FIG_PDF.relative_to(ROOT)),
        "png_path": str(FIG_PNG.relative_to(ROOT)),
        "page_size_pt": [round(rect.width, 2), round(rect.height, 2)],
        "n_text_words": len(words),
        "clipped_words": clipped,
        "overlapping_lines": overlaps,
        "passed": len(clipped) == 0 and len(overlaps) == 0,
    }
    print(f"[AUDIT] PyMuPDF figure audit: passed={audit['passed']} | clipped={len(clipped)} | overlaps={len(overlaps)}")
    return audit


def fmt_stat(d: dict[str, Any], mult: float = 1.0, suffix: str = "") -> str:
    if not d or "coef" not in d:
        return "N/A"
    b = d["coef"] * mult
    lo = d["ci95"][0] * mult
    hi = d["ci95"][1] * mult
    p = d["p"]
    p_str = f"{p:.4g}" if np.isfinite(p) else "NA"
    return f"{b:+.4f}{suffix} [{lo:+.4f}, {hi:+.4f}] (p={p_str})"


def diagnose_gate(stats_all: dict[str, Any]) -> dict[str, Any]:
    """
    Objective Go / Tune / No-Go diagnosis based strictly on empirical effect direction,
    precision, sensitivity consistency, and pre-storm confounding diagnostics.
    """
    base = stats_all["specifications"]["q90_hw5"]
    cal_a = base["calibration_a_fe"]
    cal_b = base["calibration_b_survival"]
    cal_c = base["calibration_c_buffers"]

    shock = cal_a["shock_1_15d"]
    lag = cal_a["lag_16_45d"]
    pre = cal_a["pre_storm_m14_m1"]
    net_shock = cal_a["net_post_minus_pre"]["shock_1_15d"]
    net_lag = cal_a["net_post_minus_pre"]["lag_16_45d"]

    # Check direction across 2x2 sensitivity matrix: H1 predicts MORE negative Delta Z_SD^* (coef < 0)
    # for compound vs isolated during shock and/or lag, and longer recovery time (time_ratio > 1) in Cal B.
    sens_shock_neg = sum(1 for s in stats_all["specifications"].values() if s["calibration_a_fe"]["shock_1_15d"].get("coef", 0) < 0)
    sens_lag_neg = sum(1 for s in stats_all["specifications"].values() if s["calibration_a_fe"]["lag_16_45d"].get("coef", 0) < 0)
    sens_lag_sig = sum(
        1 for s in stats_all["specifications"].values()
        if s["calibration_a_fe"]["lag_16_45d"].get("coef", 0) < 0 and s["calibration_a_fe"]["lag_16_45d"].get("p", 1) < 0.05
    )
    sens_shock_sig = sum(
        1 for s in stats_all["specifications"].values()
        if s["calibration_a_fe"]["shock_1_15d"].get("coef", 0) < 0 and s["calibration_a_fe"]["shock_1_15d"].get("p", 1) < 0.05
    )

    b1_weib = cal_b.get("B1_shocked_events", {}).get("aft_models", {}).get("weibull_aft", {})
    b2_weib = cal_b.get("B2_all_tracked_events", {}).get("aft_models", {}).get("weibull_aft", {})
    b1_tr = b1_weib.get("time_ratio", np.nan)
    b1_p = b1_weib.get("p", np.nan)
    b2_tr = b2_weib.get("time_ratio", np.nan)
    b2_p = b2_weib.get("p", np.nan)

    reasons = []
    # Evaluate H1 objectively
    h1_lag_ok = lag.get("coef", 0) < 0 and lag.get("p", 1) < 0.05
    h1_shock_ok = shock.get("coef", 0) < 0 and shock.get("p", 1) < 0.05
    h1_b_ok = (np.isfinite(b1_tr) and b1_tr > 1.0 and b1_p < 0.05) or (np.isfinite(b2_tr) and b2_tr > 1.0 and b2_p < 0.05)

    if h1_lag_ok and (h1_shock_ok or h1_b_ok) and sens_lag_neg >= 3:
        verdict = "GO"
        reasons.append("Baseline and sensitivity specifications show statistically significant deeper/more persistent clarity loss under compound heatwave-rainstorm shocks in the hypothesized direction (H1 supported).")
    elif (sens_lag_neg >= 3 or sens_shock_neg >= 3) and (lag.get("p", 1) < 0.15 or shock.get("p", 1) < 0.15 or (np.isfinite(b1_tr) and b1_tr > 1.0) or (np.isfinite(b2_tr) and b2_tr > 1.0)):
        verdict = "TUNE"
        reasons.append("Directional signal is consistent or partially significant across specifications, but effect magnitude/precision or pre-storm heatwave pre-conditioning requires refinement before full Stage 1 satellite scaling.")
    else:
        verdict = "NO-GO (or Pivot/Reframe Required)"
        reasons.append("Empirical in-situ pilot data do NOT show statistically significant compound amplification in the hypothesized negative clarity direction (or show opposite/null direction).")

    # Check pre-storm confounding explicitly
    if pre.get("p", 1) < 0.05:
        direction = "lower (more turbid)" if pre.get("coef", 0) < 0 else "higher (clearer)"
        reasons.append(
            f"IMPORTANT DIAGNOSTIC: Pre-storm clarity (-14 to -1 d) already differs significantly between Compound and Isolated storms "
            f"(coef={pre['coef']:+.4f}, p={pre['p']:.4g}; compound pre-storm water is {direction}). "
            f"Net storm-induced change (post minus pre) is shock={net_shock.get('coef', np.nan):+.4f} (p={net_shock.get('p', np.nan):.4g}), "
            f"lag={net_lag.get('coef', np.nan):+.4f} (p={net_lag.get('p', np.nan):.4g})."
        )

    # Check H2 / H3 interaction signals
    h2_int = cal_c["H2_depth"]["interaction_cmp_x_log_depth"]["lag_16_45d"]
    h3_int = cal_c["H3_natural_veg"]["interaction_cmp_x_natveg"]["lag_16_45d"]
    reasons.append(
        f"H2 (Depth modulation in lag 16-45 d): Compound x log(Depth) interaction = {h2_int.get('coef', np.nan):+.4f} (p={h2_int.get('p', np.nan):.4g})."
    )
    reasons.append(
        f"H3 (Natural vegetation buffer in lag 16-45 d): Compound x NatVeg interaction = {h3_int.get('coef', np.nan):+.4f} (p={h3_int.get('p', np.nan):.4g})."
    )

    return {
        "verdict": verdict,
        "sens_shock_negative_count": f"{sens_shock_neg}/4",
        "sens_shock_sig_p05_count": f"{sens_shock_sig}/4",
        "sens_lag_negative_count": f"{sens_lag_neg}/4",
        "sens_lag_sig_p05_count": f"{sens_lag_sig}/4",
        "reasons": reasons,
    }


def write_diagnostic_report(stats_all: dict[str, Any], manifest: dict[str, Any]) -> None:
    funnel = manifest.get("stage0_prepare_panel", {}).get("funnel", {})
    base = stats_all["specifications"]["q90_hw5"]
    cal_a = base["calibration_a_fe"]
    cal_b = base["calibration_b_survival"]
    cal_c = base["calibration_c_buffers"]
    diag = stats_all["pilot_gate_diagnosis"]
    audit = stats_all["figure_audit"]

    lines = [
        "# Stage 0 Pilot Gate Diagnostic Report",
        "",
        f"- **Generated (UTC):** {stats_all['timestamp_utc']}",
        f"- **Gate Verdict:** **{diag['verdict']}**",
        f"- **Data Policy:** 100% real public datasets (AquaSat in-situ harmonized Secchi + HydroLAKES v1.0 + GEE ERA5-Land Daily + ESA WorldCover v200); zero synthetic or placeholder data.",
        "",
        "---",
        "",
        "## 1. Real Data Sources & Sample Funnel",
        "",
        "| Dataset | Verified Source | Key Role |",
        "| :--- | :--- | :--- |",
        "| AquaSat Harmonized In-Situ (`wqp_lagos_unity.csv`) | Figshare API Article `8139362` (`10.6084/m9.figshare.8139362.v1`) | In-situ Secchi depth ($Z_{\\mathrm{SD}}$), 1990–2018 |",
        "| AquaSat Unique Site Inventory (`unique_site_inventory.feather`) | Figshare API Article `12974741` (`10.6084/m9.figshare.12974741.v1`) | Monitoring station coordinates |",
        "| HydroLAKES v1.0 (`HydroLAKES_points_v10` + GEE `lake_poly_v10`) | HydroSHEDS Official + GEE Community Catalog (`10.1038/ncomms13603`) | Exact polygon join, `Hylak_id`, `Depth_avg`, `Res_time`, `Lake_area` |",
        "| ERA5-Land Daily Aggregated (`ECMWF/ERA5_LAND/DAILY_AGGR`) | Google Earth Engine (10 km catchment buffer mean, 1990–2019) | Daily $T_{\\max}$ (°C) and precipitation $P$ (mm) |",
        "| ESA WorldCover v200 (`ESA/WorldCover/v200`) | Google Earth Engine (3–12 km terrestrial buffer, water excluded) | Terrestrial natural vegetation fraction (`nat_veg_frac`) |",
        "",
        "### Sample Funnel (Baseline Spec: Rain P90, Antecedent Heatwave >= 5 d)",
        "",
        "| Screening Stage | Count |",
        "| :--- | ---: |",
        f"| Raw AquaSat in-situ rows (`wqp_lagos_unity.csv`) | {funnel.get('raw_total_rows', 0):,} |",
        f"| Valid Secchi ($0.05 < Z_{{\\mathrm{{SD}}}} \\le 45$ m, 1990–2019) with coordinates | {funnel.get('valid_secchi_with_coords', 0):,} |",
        f"| Warm-season (May–Oct) site-day observations | {funnel.get('warm_season_site_days', 0):,} |",
        f"| Eligible high-frequency sites ($\\ge 20$ obs, $\\ge 5$ yr span) | {funnel.get('eligible_highfreq_sites', 0):,} |",
        f"| Top candidate sites sent to exact GEE HydroLAKES polygon join | {funnel.get('candidate_sites_sent_to_gee', 0):,} |",
        f"| Sites matched inside HydroLAKES polygons (100 m tolerance) | {funnel.get('sites_matched_to_hydrolakes', 0):,} |",
        f"| Unique eligible HydroLAKES lakes ($0.1 \\le \\text{{Area}} \\le 5000\\text{{ km}}^2$, $\\ge 20$ obs, $\\ge 5$ yr) | {funnel.get('unique_hydrolakes_eligible', 0):,} |",
        f"| **Selected Stage 0 pilot lakes (with 100% ERA5-Land coverage)** | **{funnel.get('lakes_with_complete_meteorology', 0):,}** |",
        f"| Total in-situ $Z_{{\\mathrm{{SD}}}}$ lake-day observations in pilot panel | {funnel.get('selected_lake_clarity_obs', 0):,} |",
        f"| **Paired within-lake self-control lakes** (both Compound & Isolated events) | **{base['sample']['paired_lakes']:,}** |",
        f"| **Compound Heatwave–Rainstorm events** (with post-storm $Z_{{\\mathrm{{SD}}}}$) | **{base['sample']['compound_events']:,}** |",
        f"| **Isolated Rainstorm events** (with post-storm $Z_{{\\mathrm{{SD}}}}$) | **{base['sample']['isolated_events']:,}** |",
        f"| Post-storm ($t \\in [1, 45]$ d) in-situ $\\Delta Z_{{\\mathrm{{SD}}}}^*$ observations | {base['sample']['post_clarity_obs']:,} |",
        "",
        "### Covariate Balance (Baseline Paired Lakes)",
        f"- Mean 3-day storm rainfall ($P_{{3\\mathrm{{d}}}}$): Compound = **{base['covariate_balance']['compound_mean_p3d_mm']:.2f} mm** vs. Isolated = **{base['covariate_balance']['isolated_mean_p3d_mm']:.2f} mm** (relative difference: **{base['covariate_balance']['p3d_diff_pct']:+.2f}%**).",
        f"- Mean storm day-of-year (DOY): Compound = **{base['covariate_balance']['compound_mean_doy']:.1f}** vs. Isolated = **{base['covariate_balance']['isolated_mean_doy']:.1f}** (difference: **{base['covariate_balance']['doy_diff_days']:+.1f} d**).",
        f"- Mean antecedent 14-day peak $T_{{\\max}}$: Compound = **{base['covariate_balance']['compound_mean_ant_tmax_c']:.2f} °C** vs. Isolated = **{base['covariate_balance']['isolated_mean_ant_tmax_c']:.2f} °C**.",
        "",
        "---",
        "",
        "## 2. Calibration A & 2x2 Sensitivity Matrix (Longitudinal Lake-FE Models)",
        "",
        "All models absorb lake fixed effects and control for 3-day storm rainfall ($P_{3\\mathrm{d}}$) and calendar month, with **lake-clustered robust standard errors**. Negative coefficients indicate deeper/more persistent water clarity loss under Compound vs. Isolated rainstorms.",
        "",
        "| Spec (Rain / HW) | Paired Lakes | Compound / Isolated Events | Pre-storm (-14..-1 d) Diff [95% CI] (p) | Shock (1–15 d) Diff [95% CI] (p) | Lag (16–45 d) Diff [95% CI] (p) | Slope Interaction (per day) (p) |",
        "| :--- | ---: | ---: | :--- | :--- | :--- | :--- |",
    ]

    for key, label in [
        ("q90_hw5", "**Baseline: P90 / >=5 d**"),
        ("q90_hw3", "Sens 1: P90 / >=3 d"),
        ("q95_hw5", "Sens 2: P95 / >=5 d"),
        ("q95_hw3", "Sens 3: P95 / >=3 d"),
    ]:
        s = stats_all["specifications"][key]
        ca = s["calibration_a_fe"]
        slp = ca["slope_model"]["compound_x_time_slope"]
        slp_str = f"{slp['coef']:+.5f} (p={slp['p']:.4g})" if slp and "coef" in slp else "N/A"
        lines.append(
            f"| {label} | {s['sample']['paired_lakes']} | {s['sample']['compound_events']:,} / {s['sample']['isolated_events']:,} | "
            f"{fmt_stat(ca['pre_storm_m14_m1'])} | {fmt_stat(ca['shock_1_15d'])} | {fmt_stat(ca['lag_16_45d'])} | {slp_str} |"
        )

    # Additional baseline robustness checks
    mp = base["matched_pairs_1to1"]
    ns = base["no_subseq_storm_sensitivity"]
    mx = base["calibration_a_mixedlm"]
    lines.extend([
        "",
        "### Baseline Robustness Diagnostics (P90 / >=5 d)",
        f"- **Log-ratio clarity anomaly $\\ln(Z_{{\\mathrm{{SD}}}} / \\mu_{{\\mathrm{{lake,mo}}}})$**: Shock (1–15 d) = {fmt_stat(cal_a['shock_1_15d_log'])}; Lag (16–45 d) = {fmt_stat(cal_a['lag_16_45d_log'])}.",
        f"- **Linear Mixed Model (`MixedLM`, random lake intercept)**: Shock (1–15 d) = {fmt_stat(mx.get('shock_1_15d', {}))}; Lag (16–45 d) = {fmt_stat(mx.get('lag_16_45d', {}))}.",
        f"- **Net storm-induced change ($\\Delta Z_{{\\mathrm{{SD}}}}^*(t) - \\Delta Z_{{\\mathrm{{SD}}}}^*(\\mathrm{{pre}})$, n={cal_a['net_post_minus_pre']['n_obs_with_pre']:,} obs)**: Shock (1–15 d) = {fmt_stat(cal_a['net_post_minus_pre']['shock_1_15d'])}; Lag (16–45 d) = {fmt_stat(cal_a['net_post_minus_pre']['lag_16_45d'])}.",
        f"- **Strict within-lake 1:1 matched pairs** ($|\\Delta P_{{3\\mathrm{{d}}}}| \\le 15\\%$, $|\\Delta \\mathrm{{DOY}}| \\le 30\\text{{ d}}$, **{mp['n_matched_pairs']:,} pairs**, mean $P_{{3\\mathrm{{d}}}}$ diff = {mp['mean_rel_p3d_diff_pct']:+.2f}%): Shock = {fmt_stat(mp['shock_1_15d'])}; Lag = {fmt_stat(mp['lag_16_45d'])}.",
        f"- **No subsequent extreme storm within 45 d** (n={ns['n_obs']:,} obs): Shock = {fmt_stat(ns['shock_1_15d'])}; Lag = {fmt_stat(ns['lag_16_45d'])}.",
        "",
        "---",
        "",
        "## 3. Calibration B: Interval-Censored Survival Analysis (`lifelines`)",
        "",
        f"Recovery criterion: return to pre-storm seasonal baseline ($\\Delta Z_{{\\mathrm{{SD}}}}^* \\ge {RECOVERY_THRESHOLD:.2f}$) within 45 days post-storm.",
        "",
        "| Spec & Event Subset | Compound / Isolated (Lakes) | Turnbull Median Iso vs. Cmp (d) | Weibull AFT Time Ratio [95% CI] (p) | Weibull Pred. Median Diff (d) | LogNormal AFT Time Ratio (p) |",
        "| :--- | ---: | :--- | :--- | ---: | :--- |",
    ])

    for key, slbl in [("q90_hw5", "Baseline P90/5d"), ("q90_hw3", "P90/3d"), ("q95_hw5", "P95/5d"), ("q95_hw3", "P95/3d")]:
        cb = stats_all["specifications"][key]["calibration_b_survival"]
        for subkey, sublbl in [("B1_shocked_events", "B1 Shocked"), ("B2_all_tracked_events", "B2 All >=2obs")]:
            d = cb.get(subkey, {})
            if "error" in d:
                lines.append(f"| {slbl} ({sublbl}) | {d.get('n_compound', 0)} / {d.get('n_isolated', 0)} | N/A | {d['error']} | N/A | N/A |")
                continue
            tm = d["turnbull_median_days"]
            tm_iso = f"{tm['isolated']:.1f}" if tm["isolated"] is not None else ">45"
            tm_cmp = f"{tm['compound']:.1f}" if tm["compound"] is not None else ">45"
            wb = d["aft_models"].get("weibull_aft", {})
            ln = d["aft_models"].get("lognormal_aft", {})
            wb_str = (
                f"{wb['time_ratio']:.3f} [{wb['time_ratio_ci95'][0]:.3f}, {wb['time_ratio_ci95'][1]:.3f}] (p={wb['p']:.4g})"
                if "time_ratio" in wb else wb.get("error", "N/A")
            )
            wb_diff = f"{wb['pred_median_diff_days']:+.2f}" if "pred_median_diff_days" in wb else "N/A"
            ln_str = f"{ln['time_ratio']:.3f} (p={ln['p']:.4g})" if "time_ratio" in ln else ln.get("error", "N/A")
            lines.append(
                f"| {slbl} ({sublbl}) | {d['n_compound']:,} / {d['n_isolated']:,} ({d['n_lakes']}) | {tm_iso} vs. {tm_cmp} | {wb_str} | {wb_diff} | {ln_str} |"
            )

    # Section 4: Calibration C (H2 & H3)
    dmed = cal_c["H2_depth"]["median_depth_m"]
    nv_med = cal_c["H3_natural_veg"]["median_nat_veg"]
    lines.extend([
        "",
        "---",
        "",
        "## 4. Calibration C: Preliminary Buffer Gradients (H2 Morphometry & H3 Natural Vegetation)",
        "",
        f"### H2: Mean Lake Depth Stratification (Pilot median depth = {dmed:.2f} m, median residence time = {cal_c['H2_depth']['median_res_time_d']:.1f} d)",
        "",
        "| Stratum | Lakes | Shock (1–15 d) Compound Effect [95% CI] (p) | Lag (16–45 d) Compound Effect [95% CI] (p) |",
        "| :--- | ---: | :--- | :--- |",
    ])
    for sname, svals in cal_c["H2_depth"]["strata"].items():
        lines.append(
            f"| `{sname}` | {svals['n_lakes']} | {fmt_stat(svals['shock_1_15d'])} | {fmt_stat(svals['lag_16_45d'])} |"
        )
    lines.extend([
        f"- Continuous interaction `Compound x log(Depth_avg)`: Shock = {fmt_stat(cal_c['H2_depth']['interaction_cmp_x_log_depth']['shock_1_15d'])}; Lag = {fmt_stat(cal_c['H2_depth']['interaction_cmp_x_log_depth']['lag_16_45d'])}.",
        "",
        f"### H3: Surrounding Terrestrial Natural Vegetation Cover (`ESA/WorldCover/v200`, median = {nv_med:.2f})",
        "",
        "| Stratum | Lakes | Shock (1–15 d) Compound Effect [95% CI] (p) | Lag (16–45 d) Compound Effect [95% CI] (p) |",
        "| :--- | ---: | :--- | :--- |",
    ])
    for sname, svals in cal_c["H3_natural_veg"]["strata"].items():
        lines.append(
            f"| `{sname}` | {svals['n_lakes']} | {fmt_stat(svals['shock_1_15d'])} | {fmt_stat(svals['lag_16_45d'])} |"
        )
    lines.extend([
        f"- Continuous interaction `Compound x nat_veg_frac`: Shock = {fmt_stat(cal_c['H3_natural_veg']['interaction_cmp_x_natveg']['shock_1_15d'])}; Lag = {fmt_stat(cal_c['H3_natural_veg']['interaction_cmp_x_natveg']['lag_16_45d'])}.",
        "",
        "---",
        "",
        "## 5. Pilot Gate Diagnosis & Recommendations (Go / Tune / No-Go)",
        "",
        f"### Decision Recommendation: **{diag['verdict']}**",
        "",
        f"- Sensitivity consistency (negative clarity effect, Compound < Isolated): Shock = **{diag['sens_shock_negative_count']}** (p<0.05 in {diag['sens_shock_sig_p05_count']}); Lag = **{diag['sens_lag_negative_count']}** (p<0.05 in {diag['sens_lag_sig_p05_count']}).",
    ])
    for r in diag["reasons"]:
        lines.append(f"- {r}")

    lines.extend([
        "",
        "### Vector Figure Audit (`PyMuPDF`)",
        f"- Output PDF: `{audit['pdf_path']}` ({audit['page_size_pt'][0]} x {audit['page_size_pt'][1]} pt) | 300 DPI PNG: `{audit['png_path']}`",
        f"- Automated bounding-box audit: **{'PASSED' if audit['passed'] else 'FAILED'}** (clipped words: {len(audit['clipped_words'])}, overlapping lines: {len(audit['overlapping_lines'])}).",
        "",
        "> **HARD STOP (Stage 0 Gate):** Pipeline execution has halted here per `SPEC.md`. Awaiting human scientific review before authorizing Stage 1.",
        "",
    ])

    REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("=== Stage 0 Steps 4 & 5: Pilot Gate Statistical Testing & Diagnostics ===")

    lakes_meta = pd.read_parquet(LAKES_META_PATH)
    panel_df = pl.read_parquet(PANEL_PATH)
    print(f"[INFO] Loaded {len(lakes_meta)} lakes and {panel_df.height:,} daily panel rows.")

    lake_dict = compute_climatology_and_flags(panel_df)

    # Run 2x2 sensitivity matrix (Rain P90/P95 x Heatwave 5d/3d)
    specs = [
        ("q90_hw5", 0.90, 5, True),
        ("q90_hw3", 0.90, 3, False),
        ("q95_hw5", 0.95, 5, False),
        ("q95_hw3", 0.95, 3, False),
    ]
    spec_results: dict[str, Any] = {}
    for key, rq, hwd, is_base in specs:
        print(f"[INFO] Running spec {key} (rain_q={rq}, hw_days>={hwd})...", flush=True)
        res, _, _ = run_specification(lake_dict, lakes_meta, rain_q=rq, hw_min_days=hwd, full_diagnostics=is_base)
        spec_results[key] = res
        ca = res["calibration_a_fe"]
        print(
            f"  -> {key}: lakes={res['sample']['paired_lakes']}, cmp={res['sample']['compound_events']}, iso={res['sample']['isolated_events']} | "
            f"pre={ca['pre_storm_m14_m1'].get('coef', np.nan):+.4f} (p={ca['pre_storm_m14_m1'].get('p', np.nan):.3g}) | "
            f"shock={ca['shock_1_15d'].get('coef', np.nan):+.4f} (p={ca['shock_1_15d'].get('p', np.nan):.3g}) | "
            f"lag={ca['lag_16_45d'].get('coef', np.nan):+.4f} (p={ca['lag_16_45d'].get('p', np.nan):.3g})",
            flush=True,
        )

    # Generate figure & PyMuPDF audit from baseline specification
    fig_audit = make_diagnostic_figure(spec_results["q90_hw5"])

    stats_all: dict[str, Any] = {
        "stage": "stage0_pilot_gate",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - t0, 2),
        "specifications": spec_results,
        "figure_audit": fig_audit,
    }
    stats_all["pilot_gate_diagnosis"] = diagnose_gate(stats_all)

    # Save JSON and Markdown report
    STATS_OUT.write_text(json.dumps(stats_all, indent=2), encoding="utf-8")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    write_diagnostic_report(stats_all, manifest)

    # Update manifest with Step 4-5 outputs & SHA-256
    manifest["stage0_pilot_gate"] = {
        "timestamp_utc": stats_all["timestamp_utc"],
        "duration_seconds": stats_all["duration_seconds"],
        "verdict": stats_all["pilot_gate_diagnosis"]["verdict"],
        "outputs": [
            {"path": str(STATS_OUT.relative_to(ROOT)), "bytes": STATS_OUT.stat().st_size, "sha256": sha256_file(STATS_OUT)},
            {"path": str(REPORT_OUT.relative_to(ROOT)), "bytes": REPORT_OUT.stat().st_size, "sha256": sha256_file(REPORT_OUT)},
            {"path": str(FIG_PDF.relative_to(ROOT)), "bytes": FIG_PDF.stat().st_size, "sha256": sha256_file(FIG_PDF)},
            {"path": str(FIG_PNG.relative_to(ROOT)), "bytes": FIG_PNG.stat().st_size, "sha256": sha256_file(FIG_PNG)},
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n[DONE] Stage 0 Pilot Gate finished in {time.time() - t0:.1f}s")
    print(f"  -> Stats JSON: {STATS_OUT}")
    print(f"  -> Diagnostic Report: {REPORT_OUT}")
    print(f"  -> Figure PDF: {FIG_PDF} (PyMuPDF audit passed={fig_audit['passed']})")
    print(f"  -> Verdict: {stats_all['pilot_gate_diagnosis']['verdict']}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        log_error_and_exit("unhandled_exception", exc)
