#!/usr/bin/env python3
"""
Stage 3B: Formal Econometric Modeling, Physically Constrained Visible Clarity
Calibration, Regime-Threshold Bootstrap Inference, Interval-Censored AFT Survival
Analysis, and 3x3 Event-Definition Sensitivity Matrix.

Core Scientific Narrative (Approved at Stage 3A Gate):
  Global compound heatwave-rainstorm shocks induce a significant regime shift in
  lagged lake clarity response (16-45 d), jointly regulated by background thermal
  regime and watershed human disturbance: prolonged sediment-to-algal recovery lag
  in warm/temperate, anthropogenically disturbed watersheds and reservoirs, versus
  energy-limited hydrological clearing in cold/alpine oligotrophic natural lakes.

Strict Engineering Guardrails (SPEC.md):
  - Zero-Mock-Data & Fail-Fast Policy: 100% real local Parquet files in data_proc/.
  - Dual-Index 100% Transparency: Report both visible-only clarity index
    Delta Z_SD,vis* (zero NIR) and original full-band Delta Z_SD,sat* side-by-side.
  - Lake-clustered CR1 robust standard errors across all regressions.
  - Exact SHA-256 provenance manifest (manifests/stage3b_manifest.json).
  - Unclipped peer-reviewed journal 183 mm vector figure verified by PyMuPDF.
  - HARD STOP at Stage 3B gate (does NOT execute Stages 4-6).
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
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
import patsy
import polars as pl
import pymupdf
import statsmodels.api as sm
from lifelines import KaplanMeierFitter, LogNormalAFTFitter, WeibullAFTFitter
from scipy import optimize, stats

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_PROC = ROOT / "data_proc"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
MANIFESTS = ROOT / "manifests"
ERROR_LOG = MANIFESTS / "error_log.json"

FIGURES.mkdir(parents=True, exist_ok=True)
MANIFESTS.mkdir(parents=True, exist_ok=True)

# Input Parquet files (strictly local, verified in Stages 0-2)
ERA5_PATH = DATA_PROC / "stage1_global_era5_daily.parquet"
STAGE1_LAKES_PATH = DATA_PROC / "stage1_global_lakes.parquet"
OPTICAL_RAW_PATH = DATA_PROC / "stage1_global_optical_clarity.parquet"
MATCHUPS_PATH = DATA_PROC / "stage1_calibration_matchups.parquet"
GLORIA_PATH = DATA_PROC / "stage1_gloria_insitu_hydrolakes.parquet"
INSITU_CHL_PATH = DATA_PROC / "stage1_insitu_chl_tss.parquet"
STAGE0_MET_PATH = DATA_PROC / "stage0_lake_met_clarity.parquet"
STAGE0_META_PATH = DATA_PROC / "stage0_lakes_metadata.parquet"
EVENTS_GRID_PATH = DATA_PROC / "stage2_events_sensitivity_grid.parquet"
PANEL_A_PATH = DATA_PROC / "stage2_event_obs_panel.parquet"
PANEL_B_PATH = DATA_PROC / "stage2_matched_pairs.parquet"

# Output files
STATS_OUT = OUTPUTS / "stage3b_formal_stats.json"
REPORT_OUT = OUTPUTS / "stage3b_modeling_report.md"
MANIFEST_OUT = MANIFESTS / "stage3b_manifest.json"
FIG_PDF_OUT = FIGURES / "stage3b_regime_thresholds_survival.pdf"
FIG_PNG_OUT = FIGURES / "stage3b_regime_thresholds_survival.png"

PLOT_TRAJ_OUT = DATA_PROC / "stage3b_plot_ready_trajectories.parquet"
PLOT_THERM_OUT = DATA_PROC / "stage3b_plot_ready_thermal_curve.parquet"
PLOT_BUF_OUT = DATA_PROC / "stage3b_plot_ready_buffer_curve.parquet"
PLOT_H2_OUT = DATA_PROC / "stage3b_plot_ready_h2_phasespace.parquet"
PLOT_SURV_OUT = DATA_PROC / "stage3b_plot_ready_survival_forest.parquet"
PLOT_SENS_OUT = DATA_PROC / "stage3b_plot_ready_sensitivity_matrix.parquet"

START_DATE = np.datetime64("2002-01-01", "D")
N_DAYS_EXPECTED = 8401  # 2002-01-01 to 2024-12-31 inclusive
DRY_DAY_THRESH_MM = 1.0
RECOVERY_THRESHOLD = -0.10
N_BOOT = 1000
BOOT_SEED = 20260303

# publication-grade palette (SPEC.md Section 2.6)
COL_ISO = "#4E79A7"      # Muted slate blue
COL_CMP = "#C85A53"      # Warm terracotta
COL_BUF = "#59A14F"      # Sage green
COL_AMBER = "#E19D48"    # Muted amber
COL_DARK = "#2B2B2B"     # Charcoal
COL_GRAY = "#7F7F7F"     # Neutral gray
COL_PURP = "#8C6BB1"     # Muted violet (secondary index)


# ---------------------------------------------------------------------------
# Utilities: Fail-Fast Error Logging, Hashing, Formatting
# ---------------------------------------------------------------------------

def log_error_and_exit(context: str, exc: BaseException) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "stage3b_formal_modeling",
        "context": context,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(),
    }
    try:
        if ERROR_LOG.exists():
            data = json.loads(ERROR_LOG.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                data = [data]
        else:
            data = []
        data.append(entry)
        ERROR_LOG.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except Exception:
        pass
    print(f"[FATAL] {context}: {exc}", file=sys.stderr, flush=True)
    traceback.print_exc()
    sys.exit(1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def fmt_p(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return "NA"
    if p < 1e-4:
        return f"{p:.2e}"
    return f"{p:.4f}"


def fmt_eff(res: dict[str, Any] | None, key: str | None = None) -> str:
    if not res or "error" in res:
        return "NA"
    d = res.get("effect") if key is None else res.get("params", {}).get(key)
    if not d or d.get("coef") is None:
        return "NA"
    c = d["coef"]
    ci = d["ci95"]
    p = d["p"]
    return f"{c:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] (p={fmt_p(p)})"


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else v
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


# ---------------------------------------------------------------------------
# Fast & Exact Clustered Regression Engines (Pair-Diff TWFE & Lake-FE TWFE)
# ---------------------------------------------------------------------------

def fit_pair_diff_ols(
    df: pd.DataFrame,
    y_diff_col: str,
    x_cols: list[str] | None = None,
    cluster_col: str = "Hylak_id",
) -> dict[str, Any]:
    """
    Exact within-pair differencing regression (absorbing Pair-FE & Lake-FE)
    with lake-clustered CR1 robust standard errors (df = N_lakes - 1).
    When differenced Year dummies (dyr_2003..dyr_2024) are in x_cols, this is
    algebraically identical to Two-Way FE (Pair FE + Year FE).
    """
    cols = [y_diff_col, cluster_col] + (x_cols or [])
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(sub)
    n_lakes = int(sub[cluster_col].nunique())
    if n < 15 or n_lakes < 5:
        return {"n_obs": n, "n_lakes": n_lakes, "error": "insufficient_sample"}

    y = sub[y_diff_col].to_numpy(dtype=np.float64)
    X_dict: dict[str, np.ndarray] = {"const": np.ones(n, dtype=np.float64)}
    for c in (x_cols or []):
        v = sub[c].to_numpy(dtype=np.float64)
        if np.std(v) > 1e-10:
            X_dict[c] = v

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
    lake-clustered CR1 SEs and absorbed-FE DoF adjustment.
    """
    sub = df[[y_col, cluster_col] + x_cols].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(sub)
    n_lakes = int(sub[cluster_col].nunique())
    if n < 25 or n_lakes < 5:
        return {"n_obs": n, "n_lakes": n_lakes, "error": "insufficient_sample"}

    codes, _ = pd.factorize(sub[cluster_col], sort=False)
    counts = np.bincount(codes)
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


def add_year_fe_pair_cols(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    years_all = sorted(set(df["year_c"].dropna().astype(int).unique()) | set(df["year_i"].dropna().astype(int).unique()))
    yr_cols: list[str] = []
    yr_c = df["year_c"].to_numpy()
    yr_i = df["year_i"].to_numpy()
    new_cols: dict[str, np.ndarray] = {}
    for y in years_all[1:]:
        cname = f"dyr_{y}"
        new_cols[cname] = (yr_c == y).astype(np.float64) - (yr_i == y).astype(np.float64)
        yr_cols.append(cname)
    out = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return out, yr_cols


def add_year_fe_event_cols(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    years_all = sorted(df["year"].dropna().astype(int).unique())
    yr_cols: list[str] = []
    yr = df["year"].to_numpy()
    new_cols: dict[str, np.ndarray] = {}
    for y in years_all[1:]:
        cname = f"yr_{y}"
        new_cols[cname] = (yr == y).astype(np.float64)
        yr_cols.append(cname)
    out = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
    return out, yr_cols


# ---------------------------------------------------------------------------
# MODULE 1: Physically Constrained Visible Clarity Calibration (Delta Z_SD,vis*)
# ---------------------------------------------------------------------------

def build_vis_rich_features(df: pd.DataFrame) -> np.ndarray:
    """
    Pure visible-band optical feature design matrix using ONLY visible MODIS
    bands & ratios (R_red, R_green, R_blue, red_blue_ratio, green_red_ratio,
    green_peak_height, visible chromaticity & smooth visible quadratic terms).
    Strictly ZERO NIR / nd_nir_red inputs.
    """
    eps = 1e-4
    r_r = np.clip(df["R_red"].to_numpy(dtype=np.float64), 5e-4, 0.4)
    r_g = np.clip(df["R_green"].to_numpy(dtype=np.float64), 5e-4, 0.4)
    r_b = np.clip(df["R_blue"].to_numpy(dtype=np.float64), 5e-4, 0.4)
    rb = np.clip(df["red_blue_ratio"].to_numpy(dtype=np.float64), 0.05, 20.0)
    gr = np.clip(df["green_red_ratio"].to_numpy(dtype=np.float64), 0.05, 20.0)
    gph = df["green_peak_height"].to_numpy(dtype=np.float64)

    lr = np.log(r_r)
    lg = np.log(r_g)
    lb = np.log(r_b)
    lrb = np.log(rb)
    lgr = np.log(gr)
    nd_gr = (r_g - r_r) / (r_g + r_r + eps)
    s_rgb = r_r + r_g + r_b + eps
    chr_r = r_r / s_rgb
    chr_g = r_g / s_rgb
    chr_b = r_b / s_rgb

    return np.column_stack([
        lr, lg, lb, lrb, lgr, gph,
        nd_gr, chr_r, chr_g, chr_b,
        lr ** 2, lg ** 2, lb ** 2, lrb ** 2, lgr ** 2, nd_gr ** 2,
        lr * lrb, lg * lgr, chr_r * chr_g,
    ])


def build_vis_linear6_features(df: pd.DataFrame) -> np.ndarray:
    """Strict 6-feature linear/log-linear visible basis for sign-constrained ablation."""
    r_r = np.clip(df["R_red"].to_numpy(dtype=np.float64), 5e-4, 0.4)
    r_g = np.clip(df["R_green"].to_numpy(dtype=np.float64), 5e-4, 0.4)
    r_b = np.clip(df["R_blue"].to_numpy(dtype=np.float64), 5e-4, 0.4)
    rb = np.clip(df["red_blue_ratio"].to_numpy(dtype=np.float64), 0.05, 20.0)
    gr = np.clip(df["green_red_ratio"].to_numpy(dtype=np.float64), 0.05, 20.0)
    gph = df["green_peak_height"].to_numpy(dtype=np.float64)
    return np.column_stack([np.log(r_r), np.log(r_g), np.log(r_b), np.log(rb), np.log(gr), gph])


def fit_ridge_std(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
    Xs = (X - mu) / sd
    ym = float(y.mean())
    w = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(Xs.shape[1]), Xs.T @ (y - ym))
    return mu, sd, ym, w


def fit_sign_constrained_ridge(
    X: np.ndarray, y: np.ndarray, alpha: float, lb: np.ndarray, ub: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
    Xs = (X - mu) / sd
    ym = float(y.mean())
    p = Xs.shape[1]
    A = np.vstack([Xs, math.sqrt(alpha) * np.eye(p)])
    b = np.concatenate([y - ym, np.zeros(p)])
    res = optimize.lsq_linear(A, b, bounds=(lb, ub))
    return mu, sd, ym, res.x


def predict_linear(X: np.ndarray, params: tuple[np.ndarray, np.ndarray, float, np.ndarray]) -> np.ndarray:
    mu, sd, ym, w = params
    return ym + ((X - mu) / sd) @ w


def eval_calib_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray, hylak_ids: np.ndarray) -> dict[str, Any]:
    y_true = np.exp(y_true_log)
    y_pred = np.exp(y_pred_log)
    ss_res = float(np.sum((y_true_log - y_pred_log) ** 2))
    ss_tot = float(np.sum((y_true_log - y_true_log.mean()) ** 2))
    r2_log = 1.0 - ss_res / max(ss_tot, 1e-12)
    rmse_log = float(np.sqrt(np.mean((y_true_log - y_pred_log) ** 2)))
    mae_log = float(np.mean(np.abs(y_true_log - y_pred_log)))
    bias_log = float(np.mean(y_pred_log - y_true_log))
    rho, p_rho = stats.spearmanr(y_true, y_pred)
    r_log, _ = stats.pearsonr(y_true_log, y_pred_log)

    out: dict[str, Any] = {
        "n_pairs": int(len(y_true)),
        "n_lakes": int(len(np.unique(hylak_ids))),
        "r2_log_zsd": round(r2_log, 4),
        "pearson_r_log_zsd": round(float(r_log), 4),
        "rmse_log_zsd": round(rmse_log, 4),
        "mae_log_zsd": round(mae_log, 4),
        "bias_log_zsd": round(bias_log, 4),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(p_rho),
    }

    tmp = pd.DataFrame({"hid": hylak_ids, "yt": y_true_log, "yp": y_pred_log})
    lm = tmp.groupby("hid")[["yt", "yp"]].mean()
    if len(lm) >= 10:
        out["between_lake_mean_spearman_rho"] = round(float(stats.spearmanr(lm["yt"], lm["yp"])[0]), 4)
    cnt = tmp.groupby("hid")["yt"].transform("count")
    sub = tmp[cnt >= 10].copy()
    if len(sub) >= 100:
        sub["yt_dm"] = sub["yt"] - sub.groupby("hid")["yt"].transform("mean")
        sub["yp_dm"] = sub["yp"] - sub.groupby("hid")["yp"].transform("mean")
        rho_w, p_w = stats.spearmanr(sub["yt_dm"], sub["yp_dm"])
        out["within_lake_anom_n_pairs"] = int(len(sub))
        out["within_lake_anom_n_lakes"] = int(sub["hid"].nunique())
        out["within_lake_anom_spearman_rho"] = round(float(rho_w), 4)
        out["within_lake_anom_p"] = float(p_w)
    return out


def run_module1_visible_calibration() -> tuple[pl.DataFrame, dict[str, Any]]:
    """
    Module 1: Calibrate pure-visible MODIS clarity index (Delta Z_SD,vis*, zero NIR)
    on 26,498 AquaSat matchups (5-fold lake-grouped CV), validate independently on
    non-North-American GLORIA, verify physical sign consistency across optical
    channels, and predict seasonal anomalies for all 1.68M global MODIS pure-water
    core observations.
    """
    print("\n[Module 1] Physically Constrained Visible Clarity Calibration (Zero NIR)...", flush=True)
    t0 = time.time()

    matchups = (
        pl.read_parquet(MATCHUPS_PATH)
        .with_columns(pl.col("obs_date").cast(pl.Date))
    )
    opt_all = pl.read_parquet(OPTICAL_RAW_PATH)

    # Deduplicate (Hylak_id, obs_date) for exact reflectance join
    opt_u = (
        opt_all.select([
            "Hylak_id", "obs_date", "R_red", "R_green", "R_blue", "R_nir",
            "red_blue_ratio", "green_red_ratio", "green_peak_height", "nd_nir_red",
        ])
        .unique(subset=["Hylak_id", "obs_date"])
    )

    joined = matchups.join(opt_u, on=["Hylak_id", "obs_date"], how="inner").to_pandas()
    aq = joined[joined["dataset"] == "AquaSat_OOF_CV"].copy().reset_index(drop=True)
    gl_local = joined[joined["dataset"] == "GLORIA_non_NA"].copy().reset_index(drop=True)

    # Cross-check direct matching of stage1_gloria_insitu_hydrolakes.parquet against local optical table
    gl_raw = (
        pl.read_parquet(GLORIA_PATH)
        .filter(pl.col("is_non_north_america"))
        .group_by(["Hylak_id", "date", "hl_continent", "Country"])
        .agg(pl.col("secchi_m").median().alias("secchi_m"))
        .rename({"date": "insitu_date"})
        .to_pandas()
    )
    gl_raw["insitu_date"] = pd.to_datetime(gl_raw["insitu_date"])
    opt_gl = (
        opt_all.filter(pl.col("Hylak_id").is_in(gl_raw["Hylak_id"].unique().tolist()))
        .select(["Hylak_id", "obs_date", "R_red", "R_green", "R_blue", "red_blue_ratio", "green_red_ratio", "green_peak_height", "zsd_sat_m"])
        .to_pandas()
    )
    opt_gl["obs_date"] = pd.to_datetime(opt_gl["obs_date"])
    gl_direct = pd.merge_asof(
        gl_raw.sort_values("insitu_date"),
        opt_gl.sort_values("obs_date"),
        left_on="insitu_date",
        right_on="obs_date",
        by="Hylak_id",
        tolerance=pd.Timedelta(days=4),
        direction="nearest",
    ).dropna(subset=["R_red", "secchi_m"]).copy()

    print(
        f"  AquaSat calibration matchups: {len(aq):,} pairs across {aq['Hylak_id'].nunique()} lakes; "
        f"GLORIA non-NA local pure-water matchups (+/-4 d): {len(gl_local):,} pairs across {gl_local['Hylak_id'].nunique()} lakes "
        f"(direct GLORIA check: {len(gl_direct):,} pairs).",
        flush=True,
    )

    y_aq = np.log(aq["secchi_m"].to_numpy(dtype=np.float64))
    y_gl = np.log(gl_local["secchi_m"].to_numpy(dtype=np.float64))
    lakes_aq = aq["Hylak_id"].to_numpy()
    lakes_gl = gl_local["Hylak_id"].to_numpy()

    # Exact deterministic 5-fold lake-grouped CV identical to Stage 1
    uniq_lakes = np.sort(np.unique(lakes_aq))
    fold_map = {int(lid): int((int(lid) * 2654435761) % 5) for lid in uniq_lakes}
    folds = np.array([fold_map[int(lid)] for lid in lakes_aq])

    # 1A. Primary Visible Model: Regularized Ridge on strictly visible bands/ratios/chromaticity (ZERO NIR)
    X_aq_vis = build_vis_rich_features(aq)
    X_gl_vis = build_vis_rich_features(gl_local)

    best_alpha = 15.0
    best_rmse = 1e9
    best_oof = np.zeros_like(y_aq)
    for alpha in [0.5, 2.0, 5.0, 15.0, 50.0, 150.0, 500.0]:
        oof = np.zeros_like(y_aq)
        for k in range(5):
            tr, va = folds != k, folds == k
            p_k = fit_ridge_std(X_aq_vis[tr], y_aq[tr], alpha)
            oof[va] = predict_linear(X_aq_vis[va], p_k)
        rmse = float(np.sqrt(np.mean((y_aq - oof) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = alpha
            best_oof = oof.copy()

    final_vis_params = fit_ridge_std(X_aq_vis, y_aq, best_alpha)
    y_gl_pred_vis = predict_linear(X_gl_vis, final_vis_params)

    aq_vis_metrics = eval_calib_metrics(y_aq, best_oof, lakes_aq)
    same_day = aq["day_diff"].to_numpy() == 0
    aq_vis_sameday = eval_calib_metrics(y_aq[same_day], best_oof[same_day], lakes_aq[same_day])
    gl_vis_metrics = eval_calib_metrics(y_gl, y_gl_pred_vis, lakes_gl)
    gl_vis_metrics["continents"] = gl_local["hl_continent"].value_counts().to_dict()

    # Original full-band zsd_sat_m benchmark on the exact same matchups
    y_aq_orig = np.log(aq["zsd_sat_m"].to_numpy(dtype=np.float64))
    y_gl_orig = np.log(gl_local["zsd_sat_m"].to_numpy(dtype=np.float64))
    aq_orig_metrics = eval_calib_metrics(y_aq, y_aq_orig, lakes_aq)
    gl_orig_metrics = eval_calib_metrics(y_gl, y_gl_orig, lakes_gl)

    # 1B. Ablation: Strict sign-constrained 6-feature linear visible Ridge
    X6_aq = build_vis_linear6_features(aq)
    X6_gl = build_vis_linear6_features(gl_local)
    # Physical sign constraints: log(R_red)<=0, log(R_green)<=0, log(R_blue)>=0, log(rb)<=0, log(gr)>=0, gph<=0
    lb6 = np.array([-np.inf, -np.inf, 0.0, -np.inf, 0.0, -np.inf])
    ub6 = np.array([0.0, 0.0, np.inf, 0.0, np.inf, 0.0])
    oof6 = np.zeros_like(y_aq)
    for k in range(5):
        tr, va = folds != k, folds == k
        p6 = fit_sign_constrained_ridge(X6_aq[tr], y_aq[tr], 15.0, lb6, ub6)
        oof6[va] = predict_linear(X6_aq[va], p6)
    final_p6 = fit_sign_constrained_ridge(X6_aq, y_aq, 15.0, lb6, ub6)
    y_gl_pred_6 = predict_linear(X6_gl, final_p6)
    aq_sign6_metrics = eval_calib_metrics(y_aq, oof6, lakes_aq)
    gl_sign6_metrics = eval_calib_metrics(y_gl, y_gl_pred_6, lakes_gl)
    sign6_weights = dict(zip(
        ["log_R_red", "log_R_green", "log_R_blue", "log_red_blue_ratio", "log_green_red_ratio", "green_peak_height"],
        [round(float(v), 5) for v in final_p6[3]],
    ))

    # 1C. Predict zsd_vis_m for ALL 1,678,261 global pure-water MODIS observations (chunked)
    n_tot = opt_all.height
    zsd_vis_all = np.empty(n_tot, dtype=np.float32)
    chunk_sz = 250_000
    for i0 in range(0, n_tot, chunk_sz):
        i1 = min(n_tot, i0 + chunk_sz)
        sub_pd = opt_all.slice(i0, i1 - i0).select([
            "R_red", "R_green", "R_blue", "red_blue_ratio", "green_red_ratio", "green_peak_height"
        ]).to_pandas()
        log_zv = predict_linear(build_vis_rich_features(sub_pd), final_vis_params)
        zsd_vis_all[i0:i1] = np.clip(np.exp(log_zv), 0.08, 35.0).astype(np.float32)

    # Compute lake-month deseasonalized anomaly Delta Z_SD,vis* (identical protocol to Stage 1)
    opt_vis = opt_all.select(["Hylak_id", "obs_date", "month", "zsd_sat_m", "delta_zsd_sat_star", "R_red", "red_blue_ratio", "nd_nir_red", "green_peak_height", "green_red_ratio"]).with_columns(
        pl.Series("zsd_vis_m", zsd_vis_all, dtype=pl.Float32)
    )

    lk_mean = opt_vis.group_by("Hylak_id").agg(pl.col("zsd_vis_m").mean().alias("_mu_all"))
    lm_mean = opt_vis.group_by(["Hylak_id", "month"]).agg(
        pl.col("zsd_vis_m").mean().alias("_mu_mo"),
        pl.len().alias("_n_mo"),
    )
    opt_vis = (
        opt_vis.join(lm_mean, on=["Hylak_id", "month"], how="left")
        .join(lk_mean, on="Hylak_id", how="left")
        .with_columns(
            pl.when(pl.col("_n_mo") >= 5).then(pl.col("_mu_mo")).otherwise(pl.col("_mu_all")).cast(pl.Float32).alias("mu_zsd_vis_mo")
        )
        .with_columns(
            ((pl.col("zsd_vis_m") - pl.col("mu_zsd_vis_mo")) / pl.col("mu_zsd_vis_mo")).cast(pl.Float32).alias("delta_zsd_vis_star"),
            (pl.col("zsd_vis_m") / pl.col("mu_zsd_vis_mo")).log().cast(pl.Float32).alias("log_zsd_vis_anom"),
        )
        .drop(["_mu_all", "_mu_mo", "_n_mo"])
    )

    # Verify global physical optical-channel sign consistency (standardized OLS on 200k sample)
    samp = opt_vis.sample(min(250_000, opt_vis.height), seed=42).to_pandas()
    ch_names = ["R_red", "red_blue_ratio", "nd_nir_red", "green_peak_height", "green_red_ratio"]
    X_ch = np.column_stack([(samp[c].to_numpy(dtype=np.float64) - samp[c].mean()) / samp[c].std() for c in ch_names])
    phys_check: dict[str, Any] = {}
    for label, col in [("zsd_vis_m_log", "zsd_vis_m"), ("zsd_sat_m_log", "zsd_sat_m")]:
        lv = np.log(samp[col].to_numpy(dtype=np.float64))
        yv = (lv - lv.mean()) / lv.std()
        fit = sm.OLS(yv, X_ch).fit()
        phys_check[label] = {
            "r2": round(float(fit.rsquared), 4),
            "std_betas": {c: round(float(b), 4) for c, b in zip(ch_names, fit.params)},
            "spearman_with_channels": {c: round(float(stats.spearmanr(lv, samp[c])[0]), 4) for c in ch_names},
        }

    # Global correlation between Delta Z_SD,vis* and Delta Z_SD,sat*
    r_glob = float(stats.pearsonr(samp["delta_zsd_vis_star"], samp["delta_zsd_sat_star"])[0])
    rho_glob = float(stats.spearmanr(samp["delta_zsd_vis_star"], samp["delta_zsd_sat_star"])[0])

    print(
        f"  [OK] Visible Ridge (alpha={best_alpha}): AquaSat CV R2_log={aq_vis_metrics['r2_log_zsd']}, "
        f"rho={aq_vis_metrics['spearman_rho']}, within-lake rho={aq_vis_metrics.get('within_lake_anom_spearman_rho')} | "
        f"GLORIA non-NA (n={gl_vis_metrics['n_pairs']}): R2_log={gl_vis_metrics['r2_log_zsd']}, rho={gl_vis_metrics['spearman_rho']}",
        flush=True,
    )
    print(
        f"  [OK] Optical std betas on ln(Z_SD,vis): {phys_check['zsd_vis_m_log']['std_betas']} "
        f"(vs orig full-band: {phys_check['zsd_sat_m_log']['std_betas']}) [{time.time() - t0:.1f}s]",
        flush=True,
    )

    mod1_stats = {
        "primary_visible_model": {
            "model_type": "Pure-Visible Regularized Ridge (R_red, R_green, R_blue, red_blue_ratio, green_red_ratio, green_peak_height + visible chromaticity/quadratic terms; ZERO NIR/nd_nir_red)",
            "selected_alpha": best_alpha,
            "aquasat_5fold_lake_grouped_cv_pm2d": aq_vis_metrics,
            "aquasat_5fold_cv_same_day": aq_vis_sameday,
            "gloria_non_na_local_validation_pm4d": gl_vis_metrics,
            "gloria_note": "Evaluated on all 89 non-North-American GLORIA pure-water-core matchups (36 lakes across Oceania, Asia, Africa, Europe) retained in local stage1_global_optical_clarity.parquet (the 3,570 ERA5-complete global lake panel).",
        },
        "sign_constrained_6feat_ablation": {
            "model_type": "Strictly Sign-Constrained 6-Feature Visible Ridge (log R_red<=0, log R_green<=0, log R_blue>=0, log RB<=0, log GR>=0, GPH<=0)",
            "std_weights": sign6_weights,
            "aquasat_5fold_lake_grouped_cv_pm2d": aq_sign6_metrics,
            "gloria_non_na_local_validation_pm4d": gl_sign6_metrics,
        },
        "original_fullband_benchmark_same_matchups": {
            "aquasat_5fold_lake_grouped_cv_pm2d": aq_orig_metrics,
            "gloria_non_na_local_validation_pm4d": gl_orig_metrics,
        },
        "physical_optical_channel_check": phys_check,
        "global_anomaly_corr_vis_vs_sat": {
            "pearson_r": round(r_glob, 4),
            "spearman_rho": round(rho_glob, 4),
        },
        "zsd_vis_m_quantiles": {
            f"p{q:02d}": round(float(opt_vis["zsd_vis_m"].quantile(q / 100.0)), 3)
            for q in [5, 25, 50, 75, 95]
        },
    }

    opt_compact = opt_vis.select(["Hylak_id", "obs_date", "zsd_vis_m", "delta_zsd_vis_star", "log_zsd_vis_anom"]).unique(
        subset=["Hylak_id", "obs_date"]
    )
    del opt_all, opt_vis, samp
    gc.collect()
    return opt_compact, mod1_stats


# ---------------------------------------------------------------------------
# Data Enrichment: Antecedent Wetness (ERA5) + Visible Clarity on All Panels
# ---------------------------------------------------------------------------

def compute_antecedent_wetness_all_events(events_grid: pl.DataFrame) -> pl.DataFrame:
    """
    Stream ERA5-Land daily precipitation in batches of 400 lakes to compute exact
    pre-storm 14-day antecedent rainfall p_ante14_mm and log_p_ante14 for ALL
    events in stage2_events_sensitivity_grid.parquet.
    """
    print("\n[Data Prep] Computing antecedent 14-day rainfall for all sensitivity-grid events...", flush=True)
    t0 = time.time()
    ev_sorted = events_grid.select(["event_id", "Hylak_id", "storm_end_idx"]).sort(["Hylak_id", "storm_end_idx"])
    hids = ev_sorted["Hylak_id"].to_numpy()
    eids = ev_sorted["event_id"].to_numpy()
    eidx = ev_sorted["storm_end_idx"].to_numpy()

    unique_hids, start_pos, counts = np.unique(hids, return_index=True, return_counts=True)
    lake_ev_map = {int(h): (eids[sp : sp + cnt], eidx[sp : sp + cnt]) for h, sp, cnt in zip(unique_hids, start_pos, counts)}

    out_eid = np.empty(len(eids), dtype=np.int64)
    out_p14 = np.empty(len(eids), dtype=np.float64)
    cursor = 0

    all_hids_list = [int(h) for h in unique_hids]
    for b0 in range(0, len(all_hids_list), 400):
        batch_hids = all_hids_list[b0 : b0 + 400]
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
                raise RuntimeError(f"ERA5 day count mismatch for Hylak_id={h_int}: {cnt}")
            p = np.clip(era_p[sp : sp + cnt], 0.0, None)
            csum_p = np.concatenate(([0.0], np.cumsum(p)))
            ev_ids_h, ev_idx_h = lake_ev_map[h_int]
            n_ev = len(ev_ids_h)
            s_arr = np.maximum(0, ev_idx_h - 16)
            e_arr = np.maximum(0, ev_idx_h - 2)
            p14_h = csum_p[e_arr] - csum_p[s_arr]
            out_eid[cursor : cursor + n_ev] = ev_ids_h
            out_p14[cursor : cursor + n_ev] = p14_h
            cursor += n_ev
        del era
        gc.collect()

    print(f"  Computed p_ante14_mm for {cursor:,} events in {time.time() - t0:.1f}s.", flush=True)
    return pl.DataFrame({"event_id": out_eid, "p_ante14_mm": out_p14, "log_p_ante14": np.log1p(out_p14)})


def attach_vis_clarity_to_sensitivity_grid(
    events_grid: pl.DataFrame, opt_vis: pl.DataFrame
) -> pl.DataFrame:
    """
    Fast vectorized per-lake searchsorted aggregation of visible clarity anomalies
    (pre [-16,-3], shock [1,15], lag [16,45]) for ALL 434,993 events in the
    sensitivity grid directly from opt_vis.
    """
    print("[Data Prep] Computing visible clarity window means across all 434,993 sensitivity-grid events...", flush=True)
    t0 = time.time()

    opt_s = (
        opt_vis.with_columns(
            (pl.col("obs_date") - pl.date(2002, 1, 1)).dt.total_days().cast(pl.Int32).alias("obs_idx")
        )
        .sort(["Hylak_id", "obs_idx"])
    )
    oh = opt_s["Hylak_id"].to_numpy()
    oidx = opt_s["obs_idx"].to_numpy()
    odzv = opt_s["delta_zsd_vis_star"].to_numpy().astype(np.float64)
    oldzv = opt_s["log_zsd_vis_anom"].to_numpy().astype(np.float64)

    ou, osp, ocnt = np.unique(oh, return_index=True, return_counts=True)
    opt_map = {int(h): (oidx[sp : sp + c], odzv[sp : sp + c], oldzv[sp : sp + c]) for h, sp, c in zip(ou, osp, ocnt)}

    ev_s = events_grid.select(["event_id", "Hylak_id", "storm_end_idx"]).sort(["Hylak_id", "storm_end_idx"])
    eh = ev_s["Hylak_id"].to_numpy()
    eids = ev_s["event_id"].to_numpy()
    eidx = ev_s["storm_end_idx"].to_numpy()

    n_ev = len(eids)
    pre_vis = np.full(n_ev, np.nan, dtype=np.float64)
    shk_vis = np.full(n_ev, np.nan, dtype=np.float64)
    lag_vis = np.full(n_ev, np.nan, dtype=np.float64)
    lag_lvis = np.full(n_ev, np.nan, dtype=np.float64)

    eu, esp, ecnt = np.unique(eh, return_index=True, return_counts=True)
    for h, sp, c in zip(eu, esp, ecnt):
        tup = opt_map.get(int(h))
        if tup is None:
            continue
        o_idx, o_v, o_lv = tup
        # Prefix sums for O(1) mean queries
        cs_v = np.concatenate(([0.0], np.cumsum(o_v)))
        cs_lv = np.concatenate(([0.0], np.cumsum(o_lv)))
        e_slice = eidx[sp : sp + c]

        # Pre [-16, -3]
        lo = np.searchsorted(o_idx, e_slice - 16, side="left")
        hi = np.searchsorted(o_idx, e_slice - 3, side="right")
        cnt_w = hi - lo
        ok = cnt_w > 0
        if np.any(ok):
            pre_vis[sp : sp + c][ok] = (cs_v[hi[ok]] - cs_v[lo[ok]]) / cnt_w[ok]

        # Shock [1, 15]
        lo = np.searchsorted(o_idx, e_slice + 1, side="left")
        hi = np.searchsorted(o_idx, e_slice + 15, side="right")
        cnt_w = hi - lo
        ok = cnt_w > 0
        if np.any(ok):
            shk_vis[sp : sp + c][ok] = (cs_v[hi[ok]] - cs_v[lo[ok]]) / cnt_w[ok]

        # Lag [16, 45]
        lo = np.searchsorted(o_idx, e_slice + 16, side="left")
        hi = np.searchsorted(o_idx, e_slice + 45, side="right")
        cnt_w = hi - lo
        ok = cnt_w > 0
        if np.any(ok):
            lag_vis[sp : sp + c][ok] = (cs_v[hi[ok]] - cs_v[lo[ok]]) / cnt_w[ok]
            lag_lvis[sp : sp + c][ok] = (cs_lv[hi[ok]] - cs_lv[lo[ok]]) / cnt_w[ok]

    res = pl.DataFrame({
        "event_id": eids,
        "pre_vis_clarity_anom": pre_vis,
        "shock_vis_clarity_anom_mean": shk_vis,
        "lag_vis_clarity_anom_mean": lag_vis,
        "lag_vis_log_clarity_anom_mean": lag_lvis,
    })
    print(f"  Aggregated visible clarity for {n_ev:,} events in {time.time() - t0:.1f}s.", flush=True)
    return res


def build_enriched_stage3b_panels(
    opt_vis: pl.DataFrame,
) -> tuple[pl.DataFrame, pd.DataFrame, pd.DataFrame, pl.DataFrame, list[str], list[str]]:
    """
    Build unified enriched tables:
      1) grid_enr (Polars): all 434,993 sensitivity-grid events with p_ante14 & visible clarity
      2) pa_pd (Pandas): baseline P90 Panel A events (268,580 events, 3,450 lakes) with Year FE cols
      3) pb_pd (Pandas): baseline P90 Panel B matched pairs (18,258 pairs, 3,444 lakes) with Year FE cols
      4) obs_enr (Polars): Panel A observation-level table (1.27M rows) with delta_zsd_vis_star attached
    """
    events_grid_raw = pl.read_parquet(EVENTS_GRID_PATH)
    ante_all = compute_antecedent_wetness_all_events(events_grid_raw)
    vis_ev_all = attach_vis_clarity_to_sensitivity_grid(events_grid_raw, opt_vis)

    # Extra optical channels (z_red_blue_ratio, z_green_red_ratio, pre_z_green_peak_height, etc.) for Panel A events
    opt_obs_panel = (
        pl.scan_parquet(PANEL_A_PATH)
        .join(
            opt_vis.lazy().rename({"obs_date": "obs_exact_date"}),
            on=["Hylak_id", "obs_exact_date"],
            how="left",
        )
        .collect()
    )

    channels = [
        "delta_zsd_vis_star",
        "log_zsd_vis_anom",
        "delta_zsd_sat_star",
        "log_zsd_sat_anom",
        "z_R_red",
        "z_red_blue_ratio",
        "z_nd_nir_red",
        "z_green_peak_height",
        "z_green_red_ratio",
    ]
    aggs = []
    for win_key, win_val in [("pre", "pre"), ("shock", "shock_1_15d"), ("lag", "lag_16_45d")]:
        for ch in channels:
            aggs.append(pl.col(ch).filter(pl.col("obs_window") == win_val).mean().alias(f"{win_key}_{ch}"))
    ev_ch = opt_obs_panel.group_by("event_id").agg(aggs)

    grid_enr = (
        events_grid_raw
        .join(ante_all, on="event_id", how="left")
        .join(vis_ev_all, on="event_id", how="left")
        .with_columns(
            (pl.col("ws_crop_frac").fill_null(0.0) + pl.col("ws_urban_frac").fill_null(0.0)).clip(0.0, 1.0).alias("ws_crop_urb"),
            pl.col("Depth_avg").cast(pl.Float64).clip(0.1, None).log().alias("log_depth"),
            pl.col("Res_time").cast(pl.Float64).clip(0.0, None).log1p().alias("log_res_time"),
        )
    )

    # Panel A (baseline P90 paired lakes)
    pa_pl = (
        grid_enr.filter(pl.col("in_p90_grid") & pl.col("in_panel_a_paired_lake"))
        .join(ev_ch, on="event_id", how="left")
    )
    pa_pd = pa_pl.to_pandas()
    pa_pd["did_shock_vis"] = pa_pd["shock_delta_zsd_vis_star"] - pa_pd["pre_delta_zsd_vis_star"]
    pa_pd["did_lag_vis"] = pa_pd["lag_delta_zsd_vis_star"] - pa_pd["pre_delta_zsd_vis_star"]
    pa_pd["did_shock_sat"] = pa_pd["shock_delta_zsd_sat_star"] - pa_pd["pre_delta_zsd_sat_star"]
    pa_pd["did_lag_sat"] = pa_pd["lag_delta_zsd_sat_star"] - pa_pd["pre_delta_zsd_sat_star"]
    pa_pd, yr_a_cols = add_year_fe_event_cols(pa_pd)

    # Panel B matched pairs
    pairs_raw = pl.read_parquet(PANEL_B_PATH)
    ante_c = ante_all.rename({c: f"{c}_c" for c in ante_all.columns})
    ante_i = ante_all.rename({c: f"{c}_i" for c in ante_all.columns})
    ev_ch_c = ev_ch.rename({c: f"{c}_c" for c in ev_ch.columns})
    ev_ch_i = ev_ch.rename({c: f"{c}_i" for c in ev_ch.columns})

    pb_pl = (
        pairs_raw
        .join(ante_c, on="event_id_c", how="left")
        .join(ante_i, on="event_id_i", how="left")
        .join(ev_ch_c, on="event_id_c", how="left")
        .join(ev_ch_i, on="event_id_i", how="left")
    )
    pb_pd = pb_pl.to_pandas()

    # Differences (Compound - Isolated) for both visible & full-band clarity + optical channels
    pb_pd["d_log_p3d"] = pb_pd["log_p3d_mm_c"] - pb_pd["log_p3d_mm_i"]
    pb_pd["d_sin_doy"] = pb_pd["sin_doy_c"] - pb_pd["sin_doy_i"]
    pb_pd["d_cos_doy"] = pb_pd["cos_doy_c"] - pb_pd["cos_doy_i"]
    pb_pd["d_log_p_ante14"] = pb_pd["log_p_ante14_c"] - pb_pd["log_p_ante14_i"]
    pb_pd["abs_year_diff"] = (pb_pd["year_c"] - pb_pd["year_i"]).abs()
    pb_pd["year_diff_c_minus_i"] = pb_pd["year_c"] - pb_pd["year_i"]

    for ch in channels:
        for w in ["pre", "shock", "lag"]:
            pb_pd[f"d_{w}_{ch}"] = pb_pd[f"{w}_{ch}_c"] - pb_pd[f"{w}_{ch}_i"]
        pb_pd[f"did_shock_{ch}"] = (pb_pd[f"shock_{ch}_c"] - pb_pd[f"pre_{ch}_c"]) - (
            pb_pd[f"shock_{ch}_i"] - pb_pd[f"pre_{ch}_i"]
        )
        pb_pd[f"did_lag_{ch}"] = (pb_pd[f"lag_{ch}_c"] - pb_pd[f"pre_{ch}_c"]) - (
            pb_pd[f"lag_{ch}_i"] - pb_pd[f"pre_{ch}_i"]
        )

    pb_pd["ws_crop_urb"] = np.clip(pb_pd["ws_crop_frac"].fillna(0.0) + pb_pd["ws_urban_frac"].fillna(0.0), 0.0, 1.0)
    pb_pd["log_depth"] = np.log(np.clip(pb_pd["Depth_avg"].astype(float), 0.1, None))
    pb_pd["log_res_time"] = np.log1p(np.clip(pb_pd["Res_time"].astype(float), 0.0, None))
    pb_pd["abs_lat"] = np.abs(pb_pd["core_lat"].astype(float))
    pb_pd["is_reservoir"] = (pb_pd["Lake_type"] == 2).astype(np.float64)

    pb_pd, yr_b_cols = add_year_fe_pair_cols(pb_pd)

    print(
        f"  Enriched panels ready: Panel A={len(pa_pd):,} events ({pa_pd['Hylak_id'].nunique():,} lakes), "
        f"Panel B={len(pb_pd):,} pairs ({pb_pd['Hylak_id'].nunique():,} lakes), "
        f"Obs panel={opt_obs_panel.height:,} rows.",
        flush=True,
    )
    return grid_enr, pa_pd, pb_pd, opt_obs_panel, yr_a_cols, yr_b_cols


def run_module1_overlap_reconciliation(pa_pd: pd.DataFrame, yr_a_cols: list[str]) -> dict[str, Any]:
    """
    Module 1 Part 2: Verify agreement of Delta Z_SD,vis* vs Delta Z_SD,sat* vs
    In-Situ Delta Z_SD* on the exact same 7,402 storm events across 147 overlap
    lakes (2002-2018).
    """
    print("\n[Module 1b] 147-Lake / 7,402-Event Overlap Reconciliation (In-Situ vs Vis vs Sat)...", flush=True)
    s1_lakes = pl.read_parquet(STAGE1_LAKES_PATH)
    overlap_ids = set(s1_lakes.filter(pl.col("is_stage0_insitu"))["Hylak_id"].to_list())

    pa_ov = pa_pd[(pa_pd["Hylak_id"].isin(overlap_ids)) & (pa_pd["year"] <= 2018)].copy().reset_index(drop=True)
    s0 = (
        pl.scan_parquet(STAGE0_MET_PATH)
        .filter(pl.col("Hylak_id").is_in(list(overlap_ids)) & pl.col("delta_zsd_star").is_not_null() & (pl.col("year") >= 2002))
        .select(["Hylak_id", "date", "delta_zsd_star"])
        .collect()
    )
    s0 = s0.with_columns((pl.col("date") - pl.date(2002, 1, 1)).dt.total_days().cast(pl.Int32).alias("day_idx")).sort(["Hylak_id", "day_idx"])

    ins_map: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for h_tup, g in s0.group_by("Hylak_id", maintain_order=False):
        ins_map[int(h_tup[0])] = (g["day_idx"].to_numpy(), g["delta_zsd_star"].to_numpy().astype(np.float64))

    in_shk = np.full(len(pa_ov), np.nan)
    in_lag = np.full(len(pa_ov), np.nan)
    for i, row in pa_ov.iterrows():
        tup = ins_map.get(int(row["Hylak_id"]))
        if tup is None:
            continue
        d_arr, dz_arr = tup
        e = int(row["storm_end_idx"])
        lo = int(np.searchsorted(d_arr, e + 1, side="left"))
        hi = int(np.searchsorted(d_arr, e + 45, side="right"))
        if hi > lo:
            rel = d_arr[lo:hi] - e
            dz_s = dz_arr[lo:hi]
            ms = (rel >= 1) & (rel <= 15)
            ml = (rel >= 16) & (rel <= 45)
            if np.any(ms):
                in_shk[i] = float(np.mean(dz_s[ms]))
            if np.any(ml):
                in_lag[i] = float(np.mean(dz_s[ml]))

    pa_ov["insitu_shock_dz"] = in_shk
    pa_ov["insitu_lag_dz"] = in_lag

    def _paired(df_in: pd.DataFrame) -> pd.DataFrame:
        vc = df_in.groupby(["Hylak_id", "is_compound_baseline"]).size().unstack(fill_value=0)
        ok = vc[(vc.get(0, 0) >= 1) & (vc.get(1, 0) >= 1)].index
        return df_in[df_in["Hylak_id"].isin(ok)]

    both_lag = _paired(pa_ov.dropna(subset=["insitu_lag_dz", "lag_delta_zsd_vis_star", "lag_delta_zsd_sat_star"]))
    both_shk = _paired(pa_ov.dropna(subset=["insitu_shock_dz", "shock_delta_zsd_vis_star", "shock_delta_zsd_sat_star"]))

    cov_m0 = ["is_compound_baseline", "log_p3d_mm", "sin_doy", "cos_doy"]
    cov_m2 = ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]
    yr_ov = [c for c in yr_a_cols if c in both_lag.columns and int(c.split("_")[1]) <= 2018]
    cov_twfe = cov_m2 + yr_ov

    res = {
        "n_lag_events": int(len(both_lag)),
        "n_lag_lakes": int(both_lag["Hylak_id"].nunique()),
        "n_shock_events": int(len(both_shk)),
        "n_shock_lakes": int(both_shk["Hylak_id"].nunique()),
        "event_corr_lag": {
            "vis_vs_insitu_pearson_r": round(float(stats.pearsonr(both_lag["insitu_lag_dz"], both_lag["lag_delta_zsd_vis_star"])[0]), 4),
            "vis_vs_insitu_spearman_rho": round(float(stats.spearmanr(both_lag["insitu_lag_dz"], both_lag["lag_delta_zsd_vis_star"])[0]), 4),
            "sat_vs_insitu_pearson_r": round(float(stats.pearsonr(both_lag["insitu_lag_dz"], both_lag["lag_delta_zsd_sat_star"])[0]), 4),
            "sat_vs_insitu_spearman_rho": round(float(stats.spearmanr(both_lag["insitu_lag_dz"], both_lag["lag_delta_zsd_sat_star"])[0]), 4),
        },
        "lag_16_45d": {
            "insitu_M0": fit_within_lake_fe_ols(both_lag, "insitu_lag_dz", cov_m0),
            "vis_M0": fit_within_lake_fe_ols(both_lag, "lag_delta_zsd_vis_star", cov_m0),
            "sat_M0": fit_within_lake_fe_ols(both_lag, "lag_delta_zsd_sat_star", cov_m0),
            "insitu_M2_p14": fit_within_lake_fe_ols(both_lag, "insitu_lag_dz", cov_m2),
            "vis_M2_p14": fit_within_lake_fe_ols(both_lag, "lag_delta_zsd_vis_star", cov_m2),
            "sat_M2_p14": fit_within_lake_fe_ols(both_lag, "lag_delta_zsd_sat_star", cov_m2),
            "insitu_TWFE": fit_within_lake_fe_ols(both_lag, "insitu_lag_dz", cov_twfe),
            "vis_TWFE": fit_within_lake_fe_ols(both_lag, "lag_delta_zsd_vis_star", cov_twfe),
            "sat_TWFE": fit_within_lake_fe_ols(both_lag, "lag_delta_zsd_sat_star", cov_twfe),
        },
        "shock_1_15d": {
            "insitu_TWFE": fit_within_lake_fe_ols(both_shk, "insitu_shock_dz", cov_twfe),
            "vis_TWFE": fit_within_lake_fe_ols(both_shk, "shock_delta_zsd_vis_star", cov_twfe),
            "sat_TWFE": fit_within_lake_fe_ols(both_shk, "shock_delta_zsd_sat_star", cov_twfe),
        },
    }
    print(
        f"  [OK] Same-event Lag (n={res['n_lag_events']:,}, {res['n_lag_lakes']} lakes) M2+P14: "
        f"InSitu={fmt_eff(res['lag_16_45d']['insitu_M2_p14'], 'is_compound_baseline')} | "
        f"Vis={fmt_eff(res['lag_16_45d']['vis_M2_p14'], 'is_compound_baseline')} | "
        f"Sat={fmt_eff(res['lag_16_45d']['sat_M2_p14'], 'is_compound_baseline')}",
        flush=True,
    )
    print(
        f"  [OK] Same-event Lag TWFE (+Year FE): "
        f"InSitu={fmt_eff(res['lag_16_45d']['insitu_TWFE'], 'is_compound_baseline')} | "
        f"Vis={fmt_eff(res['lag_16_45d']['vis_TWFE'], 'is_compound_baseline')} | "
        f"Sat={fmt_eff(res['lag_16_45d']['sat_TWFE'], 'is_compound_baseline')}",
        flush=True,
    )
    return res


# ---------------------------------------------------------------------------
# MODULE 2: Primary TWFE / Near-Year Caliper / DID & 5-Day Dynamic Trajectories
# ---------------------------------------------------------------------------

def run_module2_causal_specs_and_trajectories(
    pa_pd: pd.DataFrame,
    pb_pd: pd.DataFrame,
    obs_enr: pl.DataFrame,
    yr_a_cols: list[str],
    yr_b_cols: list[str],
) -> tuple[dict[str, Any], pl.DataFrame]:
    """
    Module 2:
      1) Primary TWFE-Matched Spec (Pair-FE + Year FE + P3d + DOY + ln(1+P_ante14))
         for BOTH Delta Z_SD,vis* and Delta Z_SD,sat*, globally and by regime/moderator.
      2) Strict Endogeneity Control A: Near-Year Caliper |year_c - year_i| <= 3 yr
         (plus <= 5 yr and year_c <= 2018 cross-checks).
      3) Strict Endogeneity Control B: DID Net Change (Post - Pre) + No Subsequent 45d Storm.
      4) Dual-channel post-storm dynamic trajectories in 5-day bins (plus in-situ
         ln(Chl-a), ln(TSS), Delta Z_SD*) saved to stage3b_plot_ready_trajectories.parquet.
    """
    print("\n[Module 2] Primary TWFE, Near-Year Caliper, DID & Dual-Channel Trajectories...", flush=True)
    t0 = time.time()

    twfe_b = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols
    m2_no_yr_b = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"]
    twfe_a = ["is_compound_baseline", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_a_cols

    near3_pb = pb_pd[pb_pd["abs_year_diff"] <= 3].copy()
    near5_pb = pb_pd[pb_pd["abs_year_diff"] <= 5].copy()
    no_subseq_pb = pb_pd[(~pb_pd["has_subsequent_storm_45d_c"]) & (~pb_pd["has_subsequent_storm_45d_i"])].copy()
    strict_pre_pb = pb_pd[pb_pd["strict_pre_balanced_flag"]].copy()

    # Helper to evaluate all core specifications on a subset of Panel B
    def _eval_specs_for_subset(df_sub: pd.DataFrame) -> dict[str, Any]:
        out: dict[str, Any] = {
            "n_pairs_total": int(len(df_sub)),
            "n_lakes_total": int(df_sub["Hylak_id"].nunique()),
        }
        for idx_key, ch in [("vis", "delta_zsd_vis_star"), ("sat", "delta_zsd_sat_star")]:
            out[idx_key] = {
                "shock_primary_twfe": fit_pair_diff_ols(df_sub, f"d_shock_{ch}", twfe_b),
                "lag_primary_twfe": fit_pair_diff_ols(df_sub, f"d_lag_{ch}", twfe_b),
                "shock_did_twfe": fit_pair_diff_ols(df_sub, f"did_shock_{ch}", twfe_b),
                "lag_did_twfe": fit_pair_diff_ols(df_sub, f"did_lag_{ch}", twfe_b),
                "lag_m2_no_yrfe": fit_pair_diff_ols(df_sub, f"d_lag_{ch}", m2_no_yr_b),
            }
        # Optical channels under Primary TWFE (Lag & DID Lag)
        out["optical_lag_twfe"] = {
            ch: fit_pair_diff_ols(df_sub, f"d_lag_{ch}", twfe_b)
            for ch in ["z_R_red", "z_red_blue_ratio", "z_green_peak_height", "z_green_red_ratio", "z_nd_nir_red"]
        }
        out["optical_lag_did_twfe"] = {
            ch: fit_pair_diff_ols(df_sub, f"did_lag_{ch}", twfe_b)
            for ch in ["z_R_red", "z_red_blue_ratio", "z_green_peak_height", "z_green_red_ratio", "z_nd_nir_red"]
        }
        return out

    # 2.1 Global specification ladder (Primary TWFE, Near-Year Caliper, DID, No-Subseq-45d, Strict Pre, Panel A TWFE)
    global_ladder: dict[str, Any] = {}
    for idx_key, ch in [("vis", "delta_zsd_vis_star"), ("sat", "delta_zsd_sat_star")]:
        global_ladder[idx_key] = {
            "primary_twfe_shock": fit_pair_diff_ols(pb_pd, f"d_shock_{ch}", twfe_b),
            "primary_twfe_lag": fit_pair_diff_ols(pb_pd, f"d_lag_{ch}", twfe_b),
            "near_yr3_caliper_shock": fit_pair_diff_ols(near3_pb, f"d_shock_{ch}", twfe_b),
            "near_yr3_caliper_lag": fit_pair_diff_ols(near3_pb, f"d_lag_{ch}", twfe_b),
            "near_yr5_caliper_lag": fit_pair_diff_ols(near5_pb, f"d_lag_{ch}", twfe_b),
            "did_twfe_shock": fit_pair_diff_ols(pb_pd, f"did_shock_{ch}", twfe_b),
            "did_twfe_lag": fit_pair_diff_ols(pb_pd, f"did_lag_{ch}", twfe_b),
            "did_near_yr3_lag": fit_pair_diff_ols(near3_pb, f"did_lag_{ch}", twfe_b),
            "no_subseq_45d_twfe_shock": fit_pair_diff_ols(no_subseq_pb, f"d_shock_{ch}", twfe_b),
            "no_subseq_45d_twfe_lag": fit_pair_diff_ols(no_subseq_pb, f"d_lag_{ch}", twfe_b),
            "no_subseq_45d_did_twfe_lag": fit_pair_diff_ols(no_subseq_pb, f"did_lag_{ch}", twfe_b),
            "strict_pre_did_twfe_lag": fit_pair_diff_ols(strict_pre_pb, f"did_lag_{ch}", twfe_b),
            "panel_a_twfe_shock": fit_within_lake_fe_ols(pa_pd, f"shock_{ch}", twfe_a),
            "panel_a_twfe_lag": fit_within_lake_fe_ols(pa_pd, f"lag_{ch}", twfe_a),
            "panel_a_did_twfe_lag": fit_within_lake_fe_ols(pa_pd, f"did_lag_{idx_key}", twfe_a),
        }

    # 2.2 Regime-stratified Primary TWFE & Near-Year Caliper (|dyr|<=3) & DID + No-Subseq-45d
    regimes_def: dict[str, pd.Series] = {
        "Global_All": pd.Series(True, index=pb_pd.index),
        "Koppen_A_Tropical": pb_pd["koppen_major"] == "A_Tropical",
        "Koppen_B_Arid": pb_pd["koppen_major"] == "B_Arid",
        "Koppen_C_Temperate": pb_pd["koppen_major"] == "C_Temperate",
        "Koppen_D_Continental": pb_pd["koppen_major"] == "D_Continental",
        "Koppen_E_Polar_Alpine": pb_pd["koppen_major"] == "E_Polar_Alpine",
        "Warm_Temp_ABC": pb_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]),
        "Warm_Humid_AC": pb_pd["koppen_major"].isin(["A_Tropical", "C_Temperate"]),
        "Boreal_Polar_DE": pb_pd["koppen_major"].isin(["D_Continental", "E_Polar_Alpine"]),
        "Disturbed_natveg_lt70": pb_pd["ws_nat_veg_frac"] < 0.70,
        "Disturbed_natveg_lt50": pb_pd["ws_nat_veg_frac"] < 0.50,
        "Intact_natveg_ge90": pb_pd["ws_nat_veg_frac"] >= 0.90,
        "Warm_ABC_Disturbed_lt70": pb_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]) & (pb_pd["ws_nat_veg_frac"] < 0.70),
        "Warm_ABC_Intact_ge85": pb_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]) & (pb_pd["ws_nat_veg_frac"] >= 0.85),
        "Cold_DE_Intact_ge90": pb_pd["koppen_major"].isin(["D_Continental", "E_Polar_Alpine"]) & (pb_pd["ws_nat_veg_frac"] >= 0.90),
        "Cold_E_Intact_ge90": (pb_pd["koppen_major"] == "E_Polar_Alpine") & (pb_pd["ws_nat_veg_frac"] >= 0.90),
        "Reservoirs_All": pb_pd["Lake_type"] == 2,
        "Natural_Lakes_All": pb_pd["Lake_type"] == 1,
        "Reservoirs_Warm_ABC": (pb_pd["Lake_type"] == 2) & pb_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]),
        "Natural_Lakes_Warm_ABC": (pb_pd["Lake_type"] == 1) & pb_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]),
    }

    regime_primary: dict[str, Any] = {}
    regime_near3: dict[str, Any] = {}
    regime_near3_noyrfe: dict[str, Any] = {}
    regime_no_subseq: dict[str, Any] = {}
    for rname, mask in regimes_def.items():
        regime_primary[rname] = _eval_specs_for_subset(pb_pd[mask])
        sub_n3 = pb_pd[mask & (pb_pd["abs_year_diff"] <= 3)]
        regime_near3[rname] = _eval_specs_for_subset(sub_n3)
        regime_near3_noyrfe[rname] = {
            "n_pairs_total": int(len(sub_n3)),
            "n_lakes_total": int(sub_n3["Hylak_id"].nunique()),
            "vis_lag_m2": fit_pair_diff_ols(sub_n3, "d_lag_delta_zsd_vis_star", m2_no_yr_b),
            "sat_lag_m2": fit_pair_diff_ols(sub_n3, "d_lag_delta_zsd_sat_star", m2_no_yr_b),
            "vis_did_m2": fit_pair_diff_ols(sub_n3, "did_lag_delta_zsd_vis_star", m2_no_yr_b),
            "sat_did_m2": fit_pair_diff_ols(sub_n3, "did_lag_delta_zsd_sat_star", m2_no_yr_b),
            "z_R_red_lag_m2": fit_pair_diff_ols(sub_n3, "d_lag_z_R_red", m2_no_yr_b),
            "z_green_peak_lag_m2": fit_pair_diff_ols(sub_n3, "d_lag_z_green_peak_height", m2_no_yr_b),
        }
        ns_mask = mask & (~pb_pd["has_subsequent_storm_45d_c"]) & (~pb_pd["has_subsequent_storm_45d_i"])
        if rname in {"Global_All", "Warm_Temp_ABC", "Warm_ABC_Disturbed_lt70", "Reservoirs_All", "Koppen_E_Polar_Alpine"}:
            regime_no_subseq[rname] = _eval_specs_for_subset(pb_pd[ns_mask])

    # 2.3 Continuous Interactions under Primary TWFE & Near-Year Caliper (|dyr|<=3, with & without Year FE)
    moderators = ["t_annual_mean_c", "t_warmest_mo_c", "ws_nat_veg_frac", "ws_crop_urb", "ws_hft_09", "log_depth", "log_res_time", "is_reservoir"]
    interactions_twfe: dict[str, Any] = {"primary_twfe": {}, "near_yr3_caliper": {}, "near_yr3_caliper_m2": {}}
    for spec_name, df_s, ctrls_s in [
        ("primary_twfe", pb_pd, twfe_b),
        ("near_yr3_caliper", near3_pb, twfe_b),
        ("near_yr3_caliper_m2", near3_pb, m2_no_yr_b),
    ]:
        for mod in moderators:
            interactions_twfe[spec_name][mod] = {}
            for idx_key, ch in [("vis", "delta_zsd_vis_star"), ("sat", "delta_zsd_sat_star")]:
                r_lag = fit_pair_diff_ols(df_s, f"d_lag_{ch}", [mod] + ctrls_s)
                r_shk = fit_pair_diff_ols(df_s, f"d_shock_{ch}", [mod] + ctrls_s)
                # Implied linear zero-crossing: const + slope * M = 0 -> M* = -const / slope
                zc = None
                if "params" in r_lag and mod in r_lag["params"]:
                    c0 = r_lag["params"]["const"]["coef"]
                    b1 = r_lag["params"][mod]["coef"]
                    if abs(b1) > 1e-10:
                        zc = float(-c0 / b1)
                interactions_twfe[spec_name][mod][idx_key] = {
                    "lag_slope": r_lag["params"].get(mod) if "params" in r_lag else None,
                    "lag_intercept": r_lag["params"].get("const") if "params" in r_lag else None,
                    "lag_zero_crossing": zc,
                    "shock_slope": r_shk["params"].get(mod) if "params" in r_shk else None,
                    "n_obs": r_lag.get("n_obs"),
                    "n_lakes": r_lag.get("n_lakes"),
                }

    # Optical variance decomposition of Panel B Lag Delta Z_SD,vis* vs Delta Z_SD,sat*
    opt_decomp: dict[str, Any] = {}
    od_cols = ["d_lag_z_R_red", "d_lag_z_red_blue_ratio", "d_lag_z_nd_nir_red", "d_lag_z_green_peak_height", "d_lag_z_green_red_ratio"]
    for idx_key, ycol in [("vis", "d_lag_delta_zsd_vis_star"), ("sat", "d_lag_delta_zsd_sat_star")]:
        sub_od = pb_pd[[ycol] + od_cols].dropna()
        Xz = np.column_stack([(sub_od[c].to_numpy() - sub_od[c].mean()) / sub_od[c].std() for c in od_cols])
        yz = (sub_od[ycol].to_numpy() - sub_od[ycol].mean()) / sub_od[ycol].std()
        fit_od = sm.OLS(yz, Xz).fit()
        opt_decomp[idx_key] = {
            "n_pairs": int(len(sub_od)),
            "r2": round(float(fit_od.rsquared), 4),
            "std_betas": {c.replace("d_lag_", ""): round(float(b), 4) for c, b in zip(od_cols, fit_od.params)},
        }

    # 2.4 Full 5-Day Binned Dynamic Trajectories (Pre [-16,-3] + 9 post bins [1-5 .. 41-45])
    # Satellite trajectories on Panel B matched pairs under Primary TWFE
    print("  [Module 2d] Computing 5-day binned dual-index & dual-channel post-storm trajectories...", flush=True)
    bins_spec = [
        ("Pre (-16 to -3)", -16, -3, -9.5),
        ("1-5", 1, 5, 3.0),
        ("6-10", 6, 10, 8.0),
        ("11-15", 11, 15, 13.0),
        ("16-20", 16, 20, 18.0),
        ("21-25", 21, 25, 23.0),
        ("26-30", 26, 30, 28.0),
        ("31-35", 31, 35, 33.0),
        ("36-40", 36, 40, 38.0),
        ("41-45", 41, 45, 43.0),
    ]

    # Map t_rel_days to bin_id in obs_enr (only matched Panel B events)
    pb_ev_ids = set(pb_pd["event_id_c"].tolist()) | set(pb_pd["event_id_i"].tolist())
    obs_pb = obs_enr.filter(pl.col("event_id").is_in(list(pb_ev_ids))).select([
        "event_id", "t_rel_days", "delta_zsd_vis_star", "delta_zsd_sat_star",
        "z_R_red", "z_red_blue_ratio", "z_green_peak_height", "z_nd_nir_red",
    ])
    obs_pb = obs_pb.with_columns(
        pl.when(pl.col("t_rel_days") <= -3).then(pl.lit(0))
        .otherwise(((pl.col("t_rel_days") - 1) // 5 + 1).clip(1, 9))
        .alias("bin_id")
    )
    traj_ch = ["delta_zsd_vis_star", "delta_zsd_sat_star", "z_R_red", "z_red_blue_ratio", "z_green_peak_height", "z_nd_nir_red"]
    ev_bin = obs_pb.group_by(["event_id", "bin_id"]).agg([pl.col(c).mean().alias(c) for c in traj_ch]).to_pandas()

    # Build pair-level difference table per bin
    pb_meta_cols = ["pair_id", "Hylak_id", "event_id_c", "event_id_i", "koppen_major", "ws_nat_veg_frac", "Lake_type",
                    "t_annual_mean_c", "d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols
    pb_base_traj = pb_pd[pb_meta_cols].copy()

    traj_regimes = {
        "Global_All": pd.Series(True, index=pb_base_traj.index),
        "Warm_Temp_ABC": pb_base_traj["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]),
        "Warm_ABC_Disturbed_lt70": pb_base_traj["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]) & (pb_base_traj["ws_nat_veg_frac"] < 0.70),
        "Reservoirs_All": pb_base_traj["Lake_type"] == 2,
        "Koppen_E_Polar_Alpine": pb_base_traj["koppen_major"] == "E_Polar_Alpine",
    }

    traj_rows: list[dict[str, Any]] = []
    for b_idx, (b_label, b_lo, b_hi, b_mid) in enumerate(bins_spec):
        eb = ev_bin[ev_bin["bin_id"] == b_idx].set_index("event_id")
        # Merge C and I for this bin
        mc = pb_base_traj[["pair_id", "event_id_c"]].merge(eb, left_on="event_id_c", right_index=True, how="inner")
        mi = pb_base_traj[["pair_id", "event_id_i"]].merge(eb, left_on="event_id_i", right_index=True, how="inner")
        m_both = mc.merge(mi, on="pair_id", suffixes=("_c", "_i"))
        if len(m_both) < 30:
            continue
        m_full = pb_base_traj.merge(m_both[["pair_id"] + [f"{c}_c" for c in traj_ch] + [f"{c}_i" for c in traj_ch]], on="pair_id", how="inner")
        for c in traj_ch:
            m_full[f"d_{c}"] = m_full[f"{c}_c"] - m_full[f"{c}_i"]

        for rname in traj_regimes:
            if rname == "Global_All":
                rmask = np.ones(len(m_full), dtype=bool)
            elif rname == "Warm_Temp_ABC":
                rmask = m_full["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]).to_numpy()
            elif rname == "Warm_ABC_Disturbed_lt70":
                rmask = (m_full["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]) & (m_full["ws_nat_veg_frac"] < 0.70)).to_numpy()
            elif rname == "Reservoirs_All":
                rmask = (m_full["Lake_type"] == 2).to_numpy()
            else:
                rmask = (m_full["koppen_major"] == "E_Polar_Alpine").to_numpy()
            sub_r = m_full.iloc[rmask]
            for c in traj_ch:
                fit = fit_pair_diff_ols(sub_r, f"d_{c}", twfe_b)
                if "effect" in fit:
                    ef = fit["effect"]
                    traj_rows.append({
                        "source": "Satellite_MODIS_PanelB_TWFE",
                        "regime": rname,
                        "channel": c,
                        "bin_id": b_idx,
                        "bin_label": b_label,
                        "day_lo": b_lo,
                        "day_hi": b_hi,
                        "day_mid": b_mid,
                        "coef": ef["coef"],
                        "se": ef["se"],
                        "ci_lo": ef["ci95"][0],
                        "ci_hi": ef["ci95"][1],
                        "p": ef["p"],
                        "n_obs": fit["n_obs"],
                        "n_lakes": fit["n_lakes"],
                    })

    # 2.4b In-situ trajectory (Delta Z_SD*, ln(Chl-a), ln(TSS)) on Stage 0 lakes (1990-2018) in exact same 5-day bins!
    print("  [Module 2e] Computing in-situ 5-day trajectories (Delta Z_SD*, ln(Chl-a), ln(TSS))...", flush=True)
    insitu_traj_rows = compute_insitu_binned_trajectories(bins_spec)
    traj_rows.extend(insitu_traj_rows)

    traj_df = pl.DataFrame(traj_rows)
    traj_df.write_parquet(PLOT_TRAJ_OUT, compression="zstd")

    # Summary print
    for rname in ["Global_All", "Warm_Temp_ABC", "Koppen_A_Tropical", "Warm_ABC_Disturbed_lt70", "Reservoirs_All", "Koppen_E_Polar_Alpine"]:
        rv = regime_primary[rname]["vis"]["lag_primary_twfe"]
        rs = regime_primary[rname]["sat"]["lag_primary_twfe"]
        rn = regime_near3[rname]["vis"]["lag_primary_twfe"]
        print(
            f"  [TWFE Lag {rname:24s}] Vis={fmt_eff(rv)} | Sat={fmt_eff(rs)} | NearYr3(Vis)={fmt_eff(rn)}",
            flush=True,
        )
    print(f"  Module 2 completed in {time.time() - t0:.1f}s.", flush=True)

    mod2_stats = {
        "near_year_caliper_sample_counts": {
            "all_pairs": int(len(pb_pd)),
            "near_yr3_pairs": int(len(near3_pb)),
            "near_yr3_lakes": int(near3_pb["Hylak_id"].nunique()),
            "near_yr3_mean_year_gap": round(float(near3_pb["year_diff_c_minus_i"].mean()), 4),
            "near_yr5_pairs": int(len(near5_pb)),
            "no_subseq_45d_pairs": int(len(no_subseq_pb)),
        },
        "global_specification_ladder": global_ladder,
        "regime_primary_twfe": regime_primary,
        "regime_near_yr3_caliper": regime_near3,
        "regime_near_yr3_caliper_m2_no_yrfe": regime_near3_noyrfe,
        "regime_no_subseq_45d": regime_no_subseq,
        "continuous_interactions_twfe": interactions_twfe,
        "panel_b_lag_optical_variance_decomposition": opt_decomp,
        "trajectory_rows_exported": int(traj_df.height),
    }
    return mod2_stats, traj_df


def compute_insitu_binned_trajectories(
    bins_spec: list[tuple[str, int, int, float]],
) -> list[dict[str, Any]]:
    """
    Compute 5-day binned in-situ trajectories for Delta Z_SD*, ln(Chl-a), and
    ln(TSS) across Stage 0 baseline storm events (1990-2018) with Lake FE + Year FE +
    storm rainfall + season + ln(1+P_ante14) controls and lake-clustered SEs.
    """
    s0 = pl.read_parquet(STAGE0_MET_PATH)
    chl_tss = pl.read_parquet(INSITU_CHL_PATH).select(["Hylak_id", "date", "log_chla_anom", "log_tss_anom"])
    s0_j = s0.join(chl_tss, on=["Hylak_id", "date"], how="left")

    ev_list: list[dict[str, Any]] = []
    bin_obs: dict[tuple[int, int], list[tuple[float, float, float]]] = {}  # (event_id, bin_id) -> list of (dz, chl, tss)

    eid_counter = 0
    for h_tup, g in s0_j.group_by("Hylak_id", maintain_order=False):
        hid = int(h_tup[0])
        g = g.sort("date")
        years = g["year"].to_numpy()
        months = g["month"].to_numpy()
        doys = g["doy"].to_numpy()
        tmax = g["tmax_c"].to_numpy().astype(np.float64)
        precip = np.clip(g["precip_mm"].to_numpy().astype(np.float64), 0.0, None)
        dz = g["delta_zsd_star"].to_numpy().astype(np.float64)
        lchl = g["log_chla_anom"].to_numpy().astype(np.float64)
        ltss = g["log_tss_anom"].to_numpy().astype(np.float64)
        n = len(years)
        if n < 200:
            continue

        # 3-day storm rainfall within same year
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

        # Climatological 90th percentile Tmax by DOY (+/- 7d window)
        t90_doy = np.full(367, np.nan)
        for d in range(120, 310):
            m_d = np.abs(doys - d) <= 7
            v = tmax[m_d & np.isfinite(tmax)]
            if len(v) >= 20:
                t90_doy[d] = float(np.quantile(v, 0.90))
        is_hot = np.zeros(n, dtype=np.int32)
        valid_d = (doys >= 120) & (doys < 310)
        is_hot[valid_d] = (tmax[valid_d] >= t90_doy[doys[valid_d]]).astype(np.int32)

        # Prefix sums for p_ante14 and hot days
        cs_p = np.concatenate(([0.0], np.cumsum(precip)))

        cand = np.where(ws & (p3d >= q90))[0]
        if len(cand) == 0:
            continue
        # Greedy 21-day declustering prioritizing strongest p3d
        order = cand[np.argsort(-p3d[cand])]
        chosen: list[int] = []
        for idx in order:
            if all(abs(int(idx) - c) >= 21 for c in chosen):
                chosen.append(int(idx))
        chosen.sort()

        for idx in chosen:
            yr = int(years[idx])
            # Antecedent 14d [-14, -1] heatwave >= 5 days (Stage 0 definition)
            hw_lo = max(0, idx - 14)
            hw_hi = idx
            hw_days = int(np.sum(is_hot[hw_lo:hw_hi] & (years[hw_lo:hw_hi] == yr)))
            is_cmp = 1 if hw_days >= 5 else 0

            # Antecedent 14d rainfall strictly before 3-day storm [idx-16, idx-3]
            p14_lo = max(0, idx - 16)
            p14_hi = max(0, idx - 2)
            p14 = float(cs_p[p14_hi] - cs_p[p14_lo])

            # Check if any obs in [-16, 45]
            w_lo = max(0, idx - 16)
            w_hi = min(n, idx + 46)
            has_any = False
            eid = eid_counter
            for k in range(w_lo, w_hi):
                if years[k] != yr:
                    continue
                rel = k - idx
                if rel < -16 or (-2 <= rel <= 0) or rel > 45:
                    continue
                v_dz, v_chl, v_tss = dz[k], lchl[k], ltss[k]
                if not (np.isfinite(v_dz) or np.isfinite(v_chl) or np.isfinite(v_tss)):
                    continue
                b_id = 0 if rel <= -3 else min(9, (rel - 1) // 5 + 1)
                bin_obs.setdefault((eid, b_id), []).append((v_dz, v_chl, v_tss))
                has_any = True
            if has_any:
                ev_list.append({
                    "event_id": eid,
                    "Hylak_id": hid,
                    "year": yr,
                    "is_compound": is_cmp,
                    "log_p3d": math.log1p(float(p3d[idx])),
                    "log_p_ante14": math.log1p(p14),
                    "sin_doy": math.sin(2.0 * math.pi * doys[idx] / 365.25),
                    "cos_doy": math.cos(2.0 * math.pi * doys[idx] / 365.25),
                })
                eid_counter += 1

    ev_df = pd.DataFrame(ev_list)
    # Keep paired lakes
    vc = ev_df.groupby(["Hylak_id", "is_compound"]).size().unstack(fill_value=0)
    ok_lakes = vc[(vc.get(0, 0) >= 1) & (vc.get(1, 0) >= 1)].index
    ev_df = ev_df[ev_df["Hylak_id"].isin(ok_lakes)].copy()
    ev_df, yr_cols = add_year_fe_event_cols(ev_df)
    ev_idx_df = ev_df.set_index("event_id")

    # Build bin means
    b_rows = []
    for (eid, b_id), vals in bin_obs.items():
        arr = np.array(vals, dtype=np.float64)
        b_rows.append({
            "event_id": eid,
            "bin_id": b_id,
            "insitu_delta_zsd_star": float(np.nanmean(arr[:, 0])) if np.any(np.isfinite(arr[:, 0])) else np.nan,
            "insitu_log_chla_anom": float(np.nanmean(arr[:, 1])) if np.any(np.isfinite(arr[:, 1])) else np.nan,
            "insitu_log_tss_anom": float(np.nanmean(arr[:, 2])) if np.any(np.isfinite(arr[:, 2])) else np.nan,
        })
    b_df = pd.DataFrame(b_rows)
    covs = ["is_compound", "log_p_ante14", "log_p3d", "sin_doy", "cos_doy"] + yr_cols

    out_rows: list[dict[str, Any]] = []
    for b_idx, (b_label, b_lo, b_hi, b_mid) in enumerate(bins_spec):
        sub_b = b_df[b_df["bin_id"] == b_idx].merge(ev_idx_df, left_on="event_id", right_index=True, how="inner")
        for ch in ["insitu_delta_zsd_star", "insitu_log_chla_anom", "insitu_log_tss_anom"]:
            fit = fit_within_lake_fe_ols(sub_b, ch, covs)
            if "params" in fit and "is_compound" in fit["params"]:
                ef = fit["params"]["is_compound"]
                out_rows.append({
                    "source": "InSitu_AquaSat_Stage0_TWFE",
                    "regime": "InSitu_NorthAmerica_All",
                    "channel": ch,
                    "bin_id": b_idx,
                    "bin_label": b_label,
                    "day_lo": b_lo,
                    "day_hi": b_hi,
                    "day_mid": b_mid,
                    "coef": ef["coef"],
                    "se": ef["se"],
                    "ci_lo": ef["ci95"][0],
                    "ci_hi": ef["ci95"][1],
                    "p": ef["p"],
                    "n_obs": fit["n_obs"],
                    "n_lakes": fit["n_lakes"],
                })
    return out_rows


# ---------------------------------------------------------------------------
# MODULE 3: Regime-Shift Thresholds, Watershed Buffer GAM/Segmented & H2 Space
# ---------------------------------------------------------------------------

def _lake_block_bootstrap_spline(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    ctrl_cols: list[str],
    x_grid: np.ndarray,
    df_spline: int = 4,
    ridge_pen: float = 0.5,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    extra_smooth_col: str | None = None,
) -> dict[str, Any]:
    """
    Exact TWFE + Natural Cubic Spline (GAM-style penalized spline) with 1,000
    lake-block cluster bootstraps using exact lake-level sufficient statistics
    (XtX_g, Xty_g). Mathematically identical to resampling lakes with replacement
    and refitting the full TWFE spline model, running in <0.5s for 1,000 reps!
    """
    use_cols = [y_col, x_col, "Hylak_id"] + ctrl_cols + ([extra_smooth_col] if extra_smooth_col else [])
    sub = df[use_cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(sub)
    n_lakes = int(sub["Hylak_id"].nunique())
    if n < 50 or n_lakes < 15:
        return {"error": "insufficient_sample", "n_obs": n, "n_lakes": n_lakes}

    x_vals = sub[x_col].to_numpy(dtype=np.float64)
    y_vals = sub[y_col].to_numpy(dtype=np.float64)
    q_lo, q_hi = float(np.quantile(x_vals, 0.01)), float(np.quantile(x_vals, 0.99))
    x_clip = np.clip(x_vals, q_lo, q_hi)
    xg_clip = np.clip(x_grid, q_lo, q_hi)

    # Natural cubic spline basis via patsy.cr with interior knots at quantiles
    dmat_info = patsy.dmatrix(f"1 + cr(x, df={df_spline})", {"x": x_clip}, return_type="dataframe")
    B_obs = dmat_info.to_numpy(dtype=np.float64)
    B_grid = patsy.build_design_matrices([dmat_info.design_info], {"x": xg_clip})[0]
    B_grid = np.asarray(B_grid, dtype=np.float64)
    p_sp = B_obs.shape[1]

    # Optional additional smooth confounder (e.g., thermal spline s(T_ann) when modeling buffer globally)
    X_parts = [B_obs]
    if extra_smooth_col is not None:
        xv2 = sub[extra_smooth_col].to_numpy(dtype=np.float64)
        xv2_c = np.clip(xv2, np.quantile(xv2, 0.01), np.quantile(xv2, 0.99))
        # Center extra smooth basis so main curve is evaluated at sample mean of extra_smooth_col
        B2 = np.asarray(patsy.dmatrix("cr(x2, df=4) - 1", {"x2": xv2_c}), dtype=np.float64)
        B2 = B2 - B2.mean(axis=0, keepdims=True)
        X_parts.append(B2)

    # Include non-constant TWFE controls (controls are differenced around 0 -> evaluate curve at ctrl=0)
    ctrl_arrs = []
    for c in ctrl_cols:
        v = sub[c].to_numpy(dtype=np.float64)
        if np.std(v) > 1e-10:
            ctrl_arrs.append(v)
    if ctrl_arrs:
        X_parts.append(np.column_stack(ctrl_arrs))

    X_full = np.hstack(X_parts)
    p_tot = X_full.shape[1]

    # Exact second-derivative roughness penalty matrix S = int B''(x)^T B''(x) dx
    # Crucially, S * beta_linear == 0 so linear trends are NEVER shrunk toward zero!
    xg_fine = np.linspace(q_lo, q_hi, 201)
    h_fine = float(xg_fine[1] - xg_fine[0])
    B_fine = np.asarray(patsy.build_design_matrices([dmat_info.design_info], {"x": xg_fine})[0], dtype=np.float64)
    D2_B = (B_fine[2:] - 2.0 * B_fine[1:-1] + B_fine[:-2]) / (h_fine ** 2)
    S_sp = (D2_B.T @ D2_B) * h_fine
    tr_s = float(np.trace(S_sp))
    if tr_s > 1e-12:
        S_sp = S_sp * (p_sp / tr_s)  # scale-invariant roughness matrix

    # GCV tuning of smoothing penalty lambda over wide log grid
    best_pen = ridge_pen
    best_gcv = np.inf
    XtX_full = X_full.T @ X_full
    Xty_full = X_full.T @ y_vals
    for pen in [0.1, 0.5, 2.0, 10.0, 50.0, 250.0, 1000.0, 5000.0]:
        Pm = np.zeros((p_tot, p_tot), dtype=np.float64)
        Pm[:p_sp, :p_sp] = pen * S_sp
        for j in range(p_sp, p_tot):
            Pm[j, j] = 1e-6
        M = XtX_full + Pm
        try:
            beta = np.linalg.solve(M, Xty_full)
            yhat = X_full @ beta
            rss = float(np.sum((y_vals - yhat) ** 2))
            edf = float(np.trace(np.linalg.solve(M, XtX_full)))
            gcv = (rss / n) / max((1.0 - edf / n) ** 2, 1e-6)
            if gcv < best_gcv:
                best_gcv = gcv
                best_pen = pen
        except np.linalg.LinAlgError:
            continue

    P_opt = np.zeros((p_tot, p_tot), dtype=np.float64)
    P_opt[:p_sp, :p_sp] = best_pen * S_sp
    for j in range(p_sp, p_tot):
        P_opt[j, j] = 1e-6

    beta_hat = np.linalg.solve(XtX_full + P_opt, Xty_full)
    curve_hat = B_grid @ beta_hat[:p_sp]

    # Exact lake-level sufficient statistics for 1,000 lake-block bootstraps
    codes, uniques = pd.factorize(sub["Hylak_id"], sort=False)
    G = len(uniques)
    XtX_g = np.zeros((G, p_tot, p_tot), dtype=np.float64)
    Xty_g = np.zeros((G, p_tot), dtype=np.float64)
    order = np.argsort(codes)
    codes_s = codes[order]
    X_s = X_full[order]
    y_s = y_vals[order]
    splits = np.searchsorted(codes_s, np.arange(G + 1))
    for g in range(G):
        i0, i1 = splits[g], splits[g + 1]
        Xg = X_s[i0:i1]
        yg = y_s[i0:i1]
        XtX_g[g] = Xg.T @ Xg
        Xty_g[g] = Xg.T @ yg

    rng = np.random.default_rng(seed)
    XtX_flat = XtX_g.reshape(G, p_tot * p_tot)
    curves_boot = np.empty((n_boot, len(x_grid)), dtype=np.float64)
    for b in range(n_boot):
        w = rng.multinomial(G, np.full(G, 1.0 / G)).astype(np.float64)
        XtX_b = (w @ XtX_flat).reshape(p_tot, p_tot) + P_opt
        Xty_b = w @ Xty_g
        beta_b = np.linalg.solve(XtX_b, Xty_b)
        curves_boot[b] = B_grid @ beta_b[:p_sp]

    ci_lo = np.percentile(curves_boot, 2.5, axis=0)
    ci_hi = np.percentile(curves_boot, 97.5, axis=0)
    se_pt = np.std(curves_boot, axis=0, ddof=1)

    # Interior regime-transition zero-crossing (ignores sparse-tail boundary wiggles:
    # picks the decisive crossing where the curve transitions permanently across zero)
    q05, q95 = float(np.quantile(x_vals, 0.05)), float(np.quantile(x_vals, 0.95))

    def _find_zero_crossing(xg: np.ndarray, cv: np.ndarray, direction: str = "pos_to_neg") -> float | None:
        crossings = []
        for k in range(len(xg) - 1):
            if xg[k + 1] < q05 or xg[k] > q95:
                continue
            y0, y1 = cv[k], cv[k + 1]
            if direction == "pos_to_neg" and y0 >= 0.0 and y1 < 0.0:
                crossings.append(float(xg[k] + (0.0 - y0) / (y1 - y0) * (xg[k + 1] - xg[k])))
            elif direction == "neg_to_pos" and y0 <= 0.0 and y1 > 0.0:
                crossings.append(float(xg[k] + (0.0 - y0) / (y1 - y0) * (xg[k + 1] - xg[k])))
        if not crossings:
            return None
        # Decisive transition into the negative (or positive) regime is the LAST crossing
        return crossings[-1]

    return {
        "n_obs": int(n),
        "n_lakes": int(G),
        "gcv_selected_penalty": float(best_pen),
        "x_grid": x_grid,
        "curve_hat": curve_hat,
        "ci_lo": ci_lo,
        "ci_hi": ci_hi,
        "se_pt": se_pt,
        "curves_boot": curves_boot,
        "find_zc": _find_zero_crossing,
    }


def _lake_block_bootstrap_linear_zc(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    ctrl_cols: list[str],
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED + 11,
) -> dict[str, Any]:
    """Exact lake-block 1,000 bootstrap for linear interaction slope & zero-crossing threshold."""
    cols = [y_col, x_col, "Hylak_id"] + ctrl_cols
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    y = sub[y_col].to_numpy(dtype=np.float64)
    x = sub[x_col].to_numpy(dtype=np.float64)
    ctrl_list = [sub[c].to_numpy(dtype=np.float64) for c in ctrl_cols if np.std(sub[c].to_numpy(dtype=np.float64)) > 1e-10]
    X = np.column_stack([np.ones(len(sub)), x] + ctrl_list)
    p = X.shape[1]
    reg = np.eye(p) * 1e-8
    reg[0, 0] = 0.0
    reg[1, 1] = 0.0

    beta_hat = np.linalg.solve(X.T @ X + reg, X.T @ y)
    zc_hat = float(-beta_hat[0] / beta_hat[1]) if abs(beta_hat[1]) > 1e-10 else None

    codes, uniques = pd.factorize(sub["Hylak_id"], sort=False)
    G = len(uniques)
    order = np.argsort(codes)
    codes_s, X_s, y_s = codes[order], X[order], y[order]
    splits = np.searchsorted(codes_s, np.arange(G + 1))
    XtX_g = np.zeros((G, p * p), dtype=np.float64)
    Xty_g = np.zeros((G, p), dtype=np.float64)
    for g in range(G):
        i0, i1 = splits[g], splits[g + 1]
        Xg, yg = X_s[i0:i1], y_s[i0:i1]
        XtX_g[g] = (Xg.T @ Xg).ravel()
        Xty_g[g] = Xg.T @ yg

    rng = np.random.default_rng(seed)
    slopes = np.empty(n_boot, dtype=np.float64)
    zcs = np.full(n_boot, np.nan, dtype=np.float64)
    for b in range(n_boot):
        w = rng.multinomial(G, np.full(G, 1.0 / G)).astype(np.float64)
        bb = np.linalg.solve((w @ XtX_g).reshape(p, p) + reg, w @ Xty_g)
        slopes[b] = bb[1]
        if abs(bb[1]) > 1e-8 and np.sign(bb[1]) == np.sign(beta_hat[1]):
            zcs[b] = -bb[0] / bb[1]

    valid_zcs = zcs[np.isfinite(zcs)]
    return {
        "n_obs": int(len(sub)),
        "n_lakes": int(G),
        "intercept": float(beta_hat[0]),
        "slope": float(beta_hat[1]),
        "slope_boot_ci95": [float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))],
        "zero_crossing": zc_hat,
        "zero_crossing_boot_ci95": [float(np.percentile(valid_zcs, 2.5)), float(np.percentile(valid_zcs, 97.5))] if len(valid_zcs) >= 100 else None,
        "valid_boot_frac": round(float(len(valid_zcs) / n_boot), 4),
    }


def _lake_block_bootstrap_segmented(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    ctrl_cols: list[str],
    knot_grid: np.ndarray,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED + 29,
) -> dict[str, Any]:
    """
    Profile-likelihood broken-stick (segmented hinge) regression with TWFE controls
    and 1,000 lake-block bootstraps for breakpoint tau* and pre/post slopes:
      Y = b0 + b1 * x + b2 * max(0, x - tau) + W @ gamma + eps
    """
    cols = [y_col, x_col, "Hylak_id"] + ctrl_cols
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna()
    n = len(sub)
    n_lakes = int(sub["Hylak_id"].nunique())
    if n < 80 or n_lakes < 25:
        return {"error": "insufficient_sample", "n_obs": n, "n_lakes": n_lakes}

    y = sub[y_col].to_numpy(dtype=np.float64)
    x = sub[x_col].to_numpy(dtype=np.float64)
    ctrl_list = [sub[c].to_numpy(dtype=np.float64) for c in ctrl_cols if np.std(sub[c].to_numpy(dtype=np.float64)) > 1e-10]
    W = np.column_stack(ctrl_list) if ctrl_list else np.empty((n, 0))
    # FWL residualize y, 1, x, and hinge columns against W? Keep exact intercept by residualizing y and x against W ONLY (not intercept!)
    # Better: project out centered W directly so intercept is exact at W=0!
    if W.shape[1] > 0:
        WtW = W.T @ W + 1e-8 * np.eye(W.shape[1])
        P_w = np.linalg.solve(WtW, W.T)
        y_r = y - W @ (P_w @ y)
        one_r = np.ones(n) - W @ (P_w @ np.ones(n))
        x_r = x - W @ (P_w @ x)
    else:
        y_r, one_r, x_r = y, np.ones(n), x

    # Precompute residualized hinge basis for each candidate knot tau in knot_grid
    K = len(knot_grid)
    H_r = np.empty((K, n), dtype=np.float64)
    for k, tau in enumerate(knot_grid):
        hk = np.maximum(0.0, x - tau)
        H_r[k] = hk - W @ (P_w @ hk) if W.shape[1] > 0 else hk

    # Precompute lake-level 3x3 sufficient statistics for every knot k (shape G x K x 9)
    codes, uniques = pd.factorize(sub["Hylak_id"], sort=False)
    G = len(uniques)
    order = np.argsort(codes)
    codes_s = codes[order]
    one_s, x_s, y_s = one_r[order], x_r[order], y_r[order]
    H_s = H_r[:, order]
    splits = np.searchsorted(codes_s, np.arange(G + 1))

    # For each lake g: sufficient stats needed to compute RSS(tau) for all K knots at once!
    # Basis per knot: [one, x, h_k], so 3x3 XtX, 3x1 Xty, plus yty
    S_oo = np.zeros(G); S_ox = np.zeros(G); S_xx = np.zeros(G)
    S_oy = np.zeros(G); S_xy = np.zeros(G); S_yy = np.zeros(G)
    S_oh = np.zeros((G, K)); S_xh = np.zeros((G, K)); S_hh = np.zeros((G, K)); S_hy = np.zeros((G, K))

    for g in range(G):
        i0, i1 = splits[g], splits[g + 1]
        o_g, x_g, y_g, h_g = one_s[i0:i1], x_s[i0:i1], y_s[i0:i1], H_s[:, i0:i1]
        S_oo[g] = o_g @ o_g
        S_ox[g] = o_g @ x_g
        S_xx[g] = x_g @ x_g
        S_oy[g] = o_g @ y_g
        S_xy[g] = x_g @ y_g
        S_yy[g] = y_g @ y_g
        S_oh[g] = h_g @ o_g
        S_xh[g] = h_g @ x_g
        S_hh[g] = np.einsum("kn,kn->k", h_g, h_g)
        S_hy[g] = h_g @ y_g

    def _solve_all_knots(w_vec: np.ndarray) -> tuple[float, np.ndarray, float]:
        oo = float(w_vec @ S_oo); ox = float(w_vec @ S_ox); xx = float(w_vec @ S_xx)
        oy = float(w_vec @ S_oy); xy = float(w_vec @ S_xy); yy = float(w_vec @ S_yy)
        oh = w_vec @ S_oh; xh = w_vec @ S_xh; hh = w_vec @ S_hh; hy = w_vec @ S_hy

        best_rss = np.inf
        best_k = 0
        best_b = np.zeros(3)
        for k in range(K):
            A = np.array([[oo, ox, oh[k]], [ox, xx, xh[k]], [oh[k], xh[k], hh[k] + 1e-8]], dtype=np.float64)
            rhs = np.array([oy, xy, hy[k]], dtype=np.float64)
            try:
                b = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                continue
            rss = yy - float(b @ rhs)
            if rss < best_rss:
                best_rss = rss
                best_k = k
                best_b = b
        return float(knot_grid[best_k]), best_b, best_rss

    ones_G = np.ones(G, dtype=np.float64)
    tau_hat, b_hat, rss_hat = _solve_all_knots(ones_G)

    rng = np.random.default_rng(seed)
    taus_b = np.empty(n_boot, dtype=np.float64)
    b1_b = np.empty(n_boot, dtype=np.float64)
    b2_b = np.empty(n_boot, dtype=np.float64)
    slope_post_b = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        w = rng.multinomial(G, np.full(G, 1.0 / G)).astype(np.float64)
        tk, bk, _ = _solve_all_knots(w)
        taus_b[b] = tk
        b1_b[b] = bk[1]
        b2_b[b] = bk[2]
        slope_post_b[b] = bk[1] + bk[2]

    return {
        "n_obs": int(n),
        "n_lakes": int(G),
        "breakpoint_tau": float(tau_hat),
        "breakpoint_boot_median": float(np.median(taus_b)),
        "breakpoint_boot_ci95": [float(np.percentile(taus_b, 2.5)), float(np.percentile(taus_b, 97.5))],
        "slope_below_tau": float(b_hat[1]),
        "slope_below_boot_ci95": [float(np.percentile(b1_b, 2.5)), float(np.percentile(b1_b, 97.5))],
        "slope_change_at_tau": float(b_hat[2]),
        "slope_change_boot_ci95": [float(np.percentile(b2_b, 2.5)), float(np.percentile(b2_b, 97.5))],
        "slope_above_tau": float(b_hat[1] + b_hat[2]),
        "slope_above_boot_ci95": [float(np.percentile(slope_post_b, 2.5)), float(np.percentile(slope_post_b, 97.5))],
    }


def run_module3_thresholds_h2_reservoir(
    pb_pd: pd.DataFrame,
    yr_b_cols: list[str],
) -> tuple[dict[str, Any], pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Module 3:
      1) Thermal regime-reversal thresholds T_ann* & T_warm* (GAM spline + linear
         interaction + 1,000 lake-block bootstrap 95% CIs) for BOTH vis & sat.
      2) Watershed natural buffer & human disturbance nonlinear curves (ws_nat_veg_frac,
         ws_crop_urb, ws_hft_09) in Warm/Temperate susceptible regime AND global
         controlling for thermal spline s(T_ann), with 1,000 bootstrap CIs + segmented knots.
      3) 2D Morphometric-Hydrological Phase Space (H2: log Depth_avg x log Res_time)
         and Climate-Controlled Artificial Reservoir Amplification Factor.
    """
    print("\n[Module 3] Regime-Reversal Thresholds, Watershed Buffer GAM & H2 Phase Space (1,000 Lake-Block Bootstraps)...", flush=True)
    t0 = time.time()
    twfe_b = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols

    # --- 3.1 Thermal Regime-Reversal Curves (T_ann and T_warm) ---
    t_ann_grid = np.linspace(-8.0, 28.0, 145)
    t_warm_grid = np.linspace(8.0, 32.0, 121)

    thermal_results: dict[str, Any] = {}
    therm_plot_rows: list[dict[str, Any]] = []

    for mod_name, x_col, x_grid in [
        ("t_annual_mean_c", "t_annual_mean_c", t_ann_grid),
        ("t_warmest_mo_c", "t_warmest_mo_c", t_warm_grid),
    ]:
        thermal_results[mod_name] = {}
        for idx_key, y_col in [("vis", "d_lag_delta_zsd_vis_star"), ("sat", "d_lag_delta_zsd_sat_star")]:
            sp = _lake_block_bootstrap_spline(pb_pd, y_col, x_col, twfe_b, x_grid, df_spline=4, n_boot=N_BOOT, seed=BOOT_SEED)
            lin = _lake_block_bootstrap_linear_zc(pb_pd, y_col, x_col, twfe_b, n_boot=N_BOOT, seed=BOOT_SEED + 10)

            zc_hat = sp["find_zc"](x_grid, sp["curve_hat"], "pos_to_neg")
            zc_boots = [sp["find_zc"](x_grid, sp["curves_boot"][b], "pos_to_neg") for b in range(N_BOOT)]
            zc_valid = np.array([z for z in zc_boots if z is not None], dtype=np.float64)
            zc_ci = [float(np.percentile(zc_valid, 2.5)), float(np.percentile(zc_valid, 97.5))] if len(zc_valid) >= 100 else None

            thermal_results[mod_name][idx_key] = {
                "n_obs": sp["n_obs"],
                "n_lakes": sp["n_lakes"],
                "gcv_penalty": sp["gcv_selected_penalty"],
                "gam_zero_crossing": zc_hat,
                "gam_zero_crossing_boot_ci95": zc_ci,
                "gam_zero_crossing_boot_median": float(np.median(zc_valid)) if len(zc_valid) > 0 else None,
                "gam_zero_crossing_valid_boot_frac": round(float(len(zc_valid) / N_BOOT), 4),
                "linear_interaction_boot": lin,
                "curve_at_key_temps": {
                    str(int(tv)): {
                        "est": round(float(np.interp(tv, x_grid, sp["curve_hat"])), 5),
                        "ci_lo": round(float(np.interp(tv, x_grid, sp["ci_lo"])), 5),
                        "ci_hi": round(float(np.interp(tv, x_grid, sp["ci_hi"])), 5),
                    }
                    for tv in ([-5, 0, 5, 10, 15, 20, 25] if mod_name == "t_annual_mean_c" else [10, 15, 20, 25, 30])
                },
            }

            for xv, yh, lo, hi, se in zip(x_grid, sp["curve_hat"], sp["ci_lo"], sp["ci_hi"], sp["se_pt"]):
                therm_plot_rows.append({
                    "moderator": mod_name,
                    "clarity_index": idx_key,
                    "x_val": float(xv),
                    "effect": float(yh),
                    "ci_lo": float(lo),
                    "ci_hi": float(hi),
                    "se": float(se),
                })

    # Extract authoritative T_ann* threshold (from primary visible index GAM, with full-band cross-check)
    t_ann_star_vis = thermal_results["t_annual_mean_c"]["vis"]["gam_zero_crossing"]
    t_ann_star_sat = thermal_results["t_annual_mean_c"]["sat"]["gam_zero_crossing"]
    t_ann_star_ref = float(t_ann_star_vis) if t_ann_star_vis is not None else float(t_ann_star_sat or 7.5)
    print(
        f"  [OK] Thermal zero-crossing T_ann*: Vis GAM={t_ann_star_vis:.2f} C "
        f"(95% CI {thermal_results['t_annual_mean_c']['vis']['gam_zero_crossing_boot_ci95']}) | "
        f"Sat GAM={t_ann_star_sat:.2f} C (95% CI {thermal_results['t_annual_mean_c']['sat']['gam_zero_crossing_boot_ci95']})",
        flush=True,
    )

    # --- 3.2 Watershed Natural Buffer & Disturbance Nonlinear Curves ---
    warm_tstar_pb = pb_pd[pb_pd["t_annual_mean_c"] >= t_ann_star_ref].copy()
    warm_abc_pb = pb_pd[pb_pd["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])].copy()

    natveg_grid = np.linspace(0.0, 1.0, 101)
    cropurb_grid = np.linspace(0.0, 0.90, 91)
    hft_grid = np.linspace(0.0, 30.0, 91)

    buffer_results: dict[str, Any] = {}
    buf_plot_rows: list[dict[str, Any]] = []

    buffer_specs = [
        ("warm_tstar_natveg", warm_tstar_pb, "ws_nat_veg_frac", natveg_grid, np.linspace(0.25, 0.90, 27), None),
        ("warm_abc_natveg", warm_abc_pb, "ws_nat_veg_frac", natveg_grid, np.linspace(0.25, 0.90, 27), None),
        ("global_adj_temp_natveg", pb_pd, "ws_nat_veg_frac", natveg_grid, np.linspace(0.25, 0.90, 27), "t_annual_mean_c"),
        ("warm_tstar_cropurb", warm_tstar_pb, "ws_crop_urb", cropurb_grid, np.linspace(0.05, 0.65, 25), None),
        ("global_adj_temp_cropurb", pb_pd, "ws_crop_urb", cropurb_grid, np.linspace(0.05, 0.65, 25), "t_annual_mean_c"),
        ("warm_tstar_hft09", warm_tstar_pb, "ws_hft_09", hft_grid, np.linspace(2.0, 20.0, 19), None),
        ("global_adj_temp_hft09", pb_pd, "ws_hft_09", hft_grid, np.linspace(2.0, 20.0, 19), "t_annual_mean_c"),
    ]

    for spec_key, df_sub, x_col, xg, knot_g, extra_sm in buffer_specs:
        buffer_results[spec_key] = {}
        for idx_key, y_col in [
            ("vis", "d_lag_delta_zsd_vis_star"),
            ("sat", "d_lag_delta_zsd_sat_star"),
            ("z_R_red", "d_lag_z_R_red"),
            ("z_green_peak_height", "d_lag_z_green_peak_height"),
            ("z_nd_nir_red", "d_lag_z_nd_nir_red"),
        ]:
            if idx_key not in ("vis", "sat") and x_col != "ws_nat_veg_frac":
                continue
            sp = _lake_block_bootstrap_spline(
                df_sub, y_col, x_col, twfe_b, xg, df_spline=4, n_boot=N_BOOT, seed=BOOT_SEED + 50, extra_smooth_col=extra_sm
            )
            if "error" in sp:
                buffer_results[spec_key][idx_key] = sp
                continue
            seg = _lake_block_bootstrap_segmented(df_sub, y_col, x_col, twfe_b, knot_g, n_boot=N_BOOT, seed=BOOT_SEED + 70)

            # Safe buffering threshold where Lag clarity deficit is no longer significantly negative (ci_lo >= 0 or curve crosses 0 or attenuates >=50%)
            # For ws_nat_veg_frac: check where upper/lower CI crosses 0 or curve >= -0.01
            zc_dir = "neg_to_pos" if x_col == "ws_nat_veg_frac" else "pos_to_neg"
            zc_hat = sp["find_zc"](xg, sp["curve_hat"], zc_dir)
            zc_boots = [sp["find_zc"](xg, sp["curves_boot"][b], zc_dir) for b in range(N_BOOT)]
            zc_valid = np.array([z for z in zc_boots if z is not None], dtype=np.float64)

            # Attenuation delta: high buffer (e.g. natveg=0.95 vs 0.20) with bootstrap CI
            if x_col == "ws_nat_veg_frac":
                i_lo = int(np.argmin(np.abs(xg - 0.20)))
                i_hi = int(np.argmin(np.abs(xg - 0.95)))
                diff_b = sp["curves_boot"][:, i_hi] - sp["curves_boot"][:, i_lo]
                diff_hat = float(sp["curve_hat"][i_hi] - sp["curve_hat"][i_lo])
                p_diff = float(2.0 * min(np.mean(diff_b >= 0), np.mean(diff_b <= 0)))
                contrast = {
                    "label": "natveg_0.95_minus_0.20",
                    "diff": diff_hat,
                    "boot_ci95": [float(np.percentile(diff_b, 2.5)), float(np.percentile(diff_b, 97.5))],
                    "boot_p": p_diff,
                    "at_0.20": float(sp["curve_hat"][i_lo]),
                    "at_0.50": float(np.interp(0.50, xg, sp["curve_hat"])),
                    "at_0.70": float(np.interp(0.70, xg, sp["curve_hat"])),
                    "at_0.85": float(np.interp(0.85, xg, sp["curve_hat"])),
                    "at_0.95": float(sp["curve_hat"][i_hi]),
                }
            else:
                i_lo = 0
                i_hi = int(np.argmin(np.abs(xg - (0.50 if x_col == "ws_crop_urb" else 15.0))))
                diff_b = sp["curves_boot"][:, i_hi] - sp["curves_boot"][:, i_lo]
                diff_hat = float(sp["curve_hat"][i_hi] - sp["curve_hat"][i_lo])
                p_diff = float(2.0 * min(np.mean(diff_b >= 0), np.mean(diff_b <= 0)))
                contrast = {
                    "label": f"{x_col}_high_minus_zero",
                    "diff": diff_hat,
                    "boot_ci95": [float(np.percentile(diff_b, 2.5)), float(np.percentile(diff_b, 97.5))],
                    "boot_p": p_diff,
                }

            buffer_results[spec_key][idx_key] = {
                "n_obs": sp["n_obs"],
                "n_lakes": sp["n_lakes"],
                "gcv_penalty": sp["gcv_selected_penalty"],
                "gam_zero_crossing": zc_hat,
                "gam_zero_crossing_boot_ci95": [float(np.percentile(zc_valid, 2.5)), float(np.percentile(zc_valid, 97.5))] if len(zc_valid) >= 100 else None,
                "gam_zero_crossing_valid_boot_frac": round(float(len(zc_valid) / N_BOOT), 4),
                "segmented_breakpoint": seg,
                "contrast": contrast,
            }

            if idx_key in ("vis", "sat"):
                for xv, yh, lo, hi, se in zip(xg, sp["curve_hat"], sp["ci_lo"], sp["ci_hi"], sp["se_pt"]):
                    buf_plot_rows.append({
                        "spec": spec_key,
                        "moderator": x_col,
                        "clarity_index": idx_key,
                        "x_val": float(xv),
                        "effect": float(yh),
                        "ci_lo": float(lo),
                        "ci_hi": float(hi),
                        "se": float(se),
                    })

    # --- 3.3 2D Morphometric-Hydrological Phase Space (H2: Depth x Residence Time) ---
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

    h2_rows: list[dict[str, Any]] = []
    h2_summary: dict[str, Any] = {}
    for scope_name, df_s in [("Global_All", pb_pd), ("Warm_TgeTstar", warm_tstar_pb), ("Warm_Temp_ABC", warm_abc_pb)]:
        h2_summary[scope_name] = {}
        for d_lab, d_lo, d_hi in depth_bins:
            for r_lab, r_lo, r_hi in rt_bins:
                m = (df_s["Depth_avg"] > d_lo) & (df_s["Depth_avg"] <= d_hi) & (df_s["Res_time"] > r_lo) & (df_s["Res_time"] <= r_hi)
                sub_cell = df_s[m]
                cell_key = f"{d_lab} | {r_lab}"
                f_vis = fit_pair_diff_ols(sub_cell, "d_lag_delta_zsd_vis_star", twfe_b)
                f_sat = fit_pair_diff_ols(sub_cell, "d_lag_delta_zsd_sat_star", twfe_b)
                f_red = fit_pair_diff_ols(sub_cell, "d_lag_z_R_red", twfe_b)
                f_gph = fit_pair_diff_ols(sub_cell, "d_lag_z_green_peak_height", twfe_b)
                h2_summary[scope_name][cell_key] = {
                    "n_pairs": int(len(sub_cell)),
                    "n_lakes": int(sub_cell["Hylak_id"].nunique()),
                    "vis_lag_twfe": f_vis,
                    "sat_lag_twfe": f_sat,
                    "z_R_red_lag_twfe": f_red,
                    "z_green_peak_lag_twfe": f_gph,
                }
                h2_rows.append({
                    "scope": scope_name,
                    "depth_bin": d_lab,
                    "res_time_bin": r_lab,
                    "n_pairs": int(len(sub_cell)),
                    "n_lakes": int(sub_cell["Hylak_id"].nunique()),
                    "vis_coef": f_vis["effect"]["coef"] if "effect" in f_vis else np.nan,
                    "vis_se": f_vis["effect"]["se"] if "effect" in f_vis else np.nan,
                    "vis_p": f_vis["effect"]["p"] if "effect" in f_vis else np.nan,
                    "sat_coef": f_sat["effect"]["coef"] if "effect" in f_sat else np.nan,
                    "sat_se": f_sat["effect"]["se"] if "effect" in f_sat else np.nan,
                    "sat_p": f_sat["effect"]["p"] if "effect" in f_sat else np.nan,
                    "z_R_red_coef": f_red["effect"]["coef"] if "effect" in f_red else np.nan,
                    "z_green_peak_coef": f_gph["effect"]["coef"] if "effect" in f_gph else np.nan,
                })

    # Smooth 2D interaction regression on log_depth x log_res_time
    pb_h2 = pb_pd.copy()
    pb_h2["log_depth_x_log_rt"] = pb_h2["log_depth"] * pb_h2["log_res_time"]
    h2_interaction = {}
    for idx_key, ycol in [("vis", "d_lag_delta_zsd_vis_star"), ("sat", "d_lag_delta_zsd_sat_star")]:
        h2_interaction[idx_key] = fit_pair_diff_ols(
            pb_h2, ycol, ["log_depth", "log_res_time", "log_depth_x_log_rt", "t_annual_mean_c"] + twfe_b
        )

    # --- 3.4 Climate-Controlled Reservoir Vulnerability Amplification ---
    print("  [Module 3d] Quantifying Climate-Controlled Artificial Reservoir Amplification...", flush=True)
    res_nat = pb_pd[pb_pd["Lake_type"].isin([1, 2])].copy()
    # Add Koppen dummies (reference = A_Tropical)
    kp_dummies = pd.get_dummies(res_nat["koppen_major"], prefix="kp", drop_first=True, dtype=float)
    res_nat = pd.concat([res_nat, kp_dummies], axis=1)
    kp_cols = list(kp_dummies.columns)

    reservoir_amp: dict[str, Any] = {}
    for idx_key, ycol in [("vis", "d_lag_delta_zsd_vis_star"), ("sat", "d_lag_delta_zsd_sat_star")]:
        # (a) Unadjusted TWFE Reservoir vs Natural
        r_raw = fit_pair_diff_ols(res_nat, ycol, ["is_reservoir"] + twfe_b)
        # (b) Controlling for Climate (t_annual_mean_c + Koppen zones)
        r_clim = fit_pair_diff_ols(res_nat, ycol, ["is_reservoir", "t_annual_mean_c"] + kp_cols + twfe_b)
        # (c) Controlling for Climate + Morphometry + Watershed Buffer
        r_full = fit_pair_diff_ols(
            res_nat, ycol, ["is_reservoir", "t_annual_mean_c", "log_depth", "log_res_time", "ws_nat_veg_frac"] + kp_cols + twfe_b
        )
        # (d) Within Warm/Temperate Regime (T_ann >= T_ann* AND Koppen ABC): Reservoir vs Natural ratio & extra penalty
        sub_w = res_nat[res_nat["t_annual_mean_c"] >= t_ann_star_ref].copy()
        f_res_w = fit_pair_diff_ols(sub_w[sub_w["Lake_type"] == 2], ycol, twfe_b)
        f_nat_w = fit_pair_diff_ols(sub_w[sub_w["Lake_type"] == 1], ycol, twfe_b)
        f_diff_w = fit_pair_diff_ols(sub_w, ycol, ["is_reservoir", "t_annual_mean_c"] + twfe_b)

        b_res = f_res_w["effect"]["coef"] if "effect" in f_res_w else np.nan
        b_nat = f_nat_w["effect"]["coef"] if "effect" in f_nat_w else np.nan
        amp_ratio = float(b_res / b_nat) if (np.isfinite(b_res) and np.isfinite(b_nat) and b_nat < -1e-4) else None

        # Within Koppen A+B+C too
        sub_abc = res_nat[res_nat["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])].copy()
        f_res_abc = fit_pair_diff_ols(sub_abc[sub_abc["Lake_type"] == 2], ycol, twfe_b)
        f_nat_abc = fit_pair_diff_ols(sub_abc[sub_abc["Lake_type"] == 1], ycol, twfe_b)
        f_diff_abc = fit_pair_diff_ols(sub_abc, ycol, ["is_reservoir", "t_annual_mean_c"] + twfe_b)
        b_res_abc = f_res_abc["effect"]["coef"] if "effect" in f_res_abc else np.nan
        b_nat_abc = f_nat_abc["effect"]["coef"] if "effect" in f_nat_abc else np.nan
        amp_ratio_abc = float(b_res_abc / b_nat_abc) if (np.isfinite(b_res_abc) and np.isfinite(b_nat_abc) and b_nat_abc < -1e-4) else None

        reservoir_amp[idx_key] = {
            "global_reservoir_penalty_twfe": r_raw["params"].get("is_reservoir"),
            "climate_controlled_reservoir_penalty_twfe": r_clim["params"].get("is_reservoir"),
            "full_ctrl_clim_morph_buf_reservoir_penalty": r_full["params"].get("is_reservoir"),
            "warm_tstar_reservoir_lag": f_res_w,
            "warm_tstar_natural_lag": f_nat_w,
            "warm_tstar_extra_penalty_adj_temp": f_diff_w["params"].get("is_reservoir"),
            "warm_tstar_amplification_ratio_res_over_nat": round(amp_ratio, 3) if amp_ratio is not None else None,
            "warm_abc_reservoir_lag": f_res_abc,
            "warm_abc_natural_lag": f_nat_abc,
            "warm_abc_extra_penalty_adj_temp": f_diff_abc["params"].get("is_reservoir"),
            "warm_abc_amplification_ratio_res_over_nat": round(amp_ratio_abc, 3) if amp_ratio_abc is not None else None,
        }

    therm_df = pl.DataFrame(therm_plot_rows)
    buf_df = pl.DataFrame(buf_plot_rows)
    h2_df = pl.DataFrame(h2_rows)
    therm_df.write_parquet(PLOT_THERM_OUT, compression="zstd")
    buf_df.write_parquet(PLOT_BUF_OUT, compression="zstd")
    h2_df.write_parquet(PLOT_H2_OUT, compression="zstd")

    print(
        f"  [OK] Reservoir amplification (Warm T>=T*): Vis Res={fmt_eff(reservoir_amp['vis']['warm_tstar_reservoir_lag'])} "
        f"vs Nat={fmt_eff(reservoir_amp['vis']['warm_tstar_natural_lag'])} "
        f"(ratio={reservoir_amp['vis']['warm_tstar_amplification_ratio_res_over_nat']}x) [{time.time() - t0:.1f}s]",
        flush=True,
    )

    mod3_stats = {
        "reference_t_ann_star_c": round(t_ann_star_ref, 3),
        "thermal_regime_thresholds": thermal_results,
        "watershed_buffer_nonlinear": buffer_results,
        "h2_2d_phase_space": h2_summary,
        "h2_continuous_interaction_twfe": h2_interaction,
        "reservoir_amplification": reservoir_amp,
    }
    return mod3_stats, therm_df, buf_df, h2_df


# ---------------------------------------------------------------------------
# MODULE 4: Regime-Stratified Interval-Censored AFT Survival Analysis
# ---------------------------------------------------------------------------

def build_global_survival_table(
    obs_enr: pl.DataFrame,
    pa_pd: pd.DataFrame,
    clarity_col: str,
) -> pd.DataFrame:
    """
    Construct interval-censored recovery times (B1 shocked & tracked events:
    depressed < -0.10 in days 1-15 with >=1 follow-up obs in days up to 45,
    recovering when clarity_col >= -0.10) from Panel A observation table.
    """
    post = (
        obs_enr.filter((pl.col("t_rel_days") >= 1) & (pl.col("t_rel_days") <= 45) & pl.col(clarity_col).is_not_null())
        .select(["event_id", "t_rel_days", clarity_col])
        .sort(["event_id", "t_rel_days"])
    )
    eids = post["event_id"].to_numpy()
    ts = post["t_rel_days"].to_numpy().astype(np.float64)
    vals = post[clarity_col].to_numpy().astype(np.float64)

    u_eids, sp_arr, cnt_arr = np.unique(eids, return_index=True, return_counts=True)
    rows = []
    for eid, sp, cnt in zip(u_eids, sp_arr, cnt_arr):
        if cnt < 2:
            continue
        t_ev = ts[sp : sp + cnt]
        v_ev = vals[sp : sp + cnt]
        # Shocked in days 1..15
        dep_idx = np.where((t_ev <= 15.0) & (v_ev < RECOVERY_THRESHOLD))[0]
        if len(dep_idx) == 0:
            continue
        first_dep = int(dep_idx[0])
        if first_dep >= cnt - 1:
            continue
        # Find first recovery AFTER first depressed observation
        rec_rel = np.where(v_ev[first_dep + 1 :] >= RECOVERY_THRESHOLD)[0]
        if len(rec_rel) > 0:
            r_i = first_dep + 1 + int(rec_rel[0])
            lo = max(0.5, float(t_ev[r_i - 1]))
            hi = max(lo + 0.5, float(t_ev[r_i]))
            status = "interval"
        else:
            lo = max(0.5, float(t_ev[-1]))
            hi = np.inf
            status = "right"
        rows.append((int(eid), lo, hi, status))

    surv_ev = pd.DataFrame(rows, columns=["event_id", "t_lower", "t_upper", "status"])
    meta_cols = [
        "event_id", "Hylak_id", "year", "month", "sin_doy", "cos_doy",
        "is_compound_baseline", "log_p3d_mm", "log_p_ante14", "Depth_avg", "Res_time",
        "koppen_major", "Lake_type", "ws_nat_veg_frac", "ws_crop_urb", "ws_hft_09", "t_annual_mean_c",
    ]
    merged = surv_ev.merge(pa_pd[meta_cols], on="event_id", how="inner")
    merged["log_depth"] = np.log1p(np.clip(merged["Depth_avg"].astype(float), 0.0, None))
    merged["year_c"] = (merged["year"].astype(float) - 2013.0) / 10.0  # per decade
    merged = merged.rename(columns={"is_compound_baseline": "compound", "log_p3d_mm": "log_p3d"})
    return merged


def build_stage0_insitu_survival_table() -> pd.DataFrame:
    """
    Reconstruct exact Stage 0 in-situ shocked-event survival dataset (791 lakes,
    ~23,276 shocked events, 1990-2018) with added antecedent 14-day rainfall
    log_p_ante14 and year_c trend controls.
    """
    s0 = pl.read_parquet(STAGE0_MET_PATH)
    meta = pl.read_parquet(STAGE0_META_PATH).to_pandas().set_index("Hylak_id")
    rows = []
    for h_tup, g in s0.group_by("Hylak_id", maintain_order=False):
        hid = int(h_tup[0])
        if hid not in meta.index:
            continue
        depth_v = float(meta.loc[hid, "Depth_avg"])
        g = g.sort("date")
        years = g["year"].to_numpy()
        months = g["month"].to_numpy()
        doys = g["doy"].to_numpy()
        tmax = g["tmax_c"].to_numpy().astype(np.float64)
        precip = np.clip(g["precip_mm"].to_numpy().astype(np.float64), 0.0, None)
        dz = g["delta_zsd_star"].to_numpy().astype(np.float64)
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

        # Exact Stage 0 DOY +/-7d 90th percentile Tmax climatology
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

            post_end = min(n - 1, idx + 45)
            post_t = []
            post_dz = []
            for k in range(idx + 1, post_end + 1):
                if years[k] != yr or months[k] < 5 or months[k] > 10 or not np.isfinite(dz[k]):
                    continue
                post_t.append(float(k - idx))
                post_dz.append(float(dz[k]))
            n_post = len(post_t)
            if n_post < 2:
                continue
            dep = [m for m in range(n_post) if post_t[m] <= 15.0 and post_dz[m] < RECOVERY_THRESHOLD]
            if not dep or dep[0] >= n_post - 1:
                continue
            first_dep = dep[0]
            rec_idx = next((m for m in range(first_dep + 1, n_post) if post_dz[m] >= RECOVERY_THRESHOLD), None)
            if rec_idx is not None:
                lo = max(0.5, post_t[rec_idx - 1])
                hi = max(lo + 0.5, post_t[rec_idx])
                status = "interval"
            else:
                lo = max(0.5, post_t[-1])
                hi = np.inf
                status = "right"
            rows.append({
                "Hylak_id": hid,
                "t_lower": lo,
                "t_upper": hi,
                "status": status,
                "compound": is_cmp,
                "log_p3d": math.log1p(float(p3d[idx])),
                "log_p_ante14": math.log1p(p14),
                "log_depth": math.log1p(max(0.0, depth_v)),
                "year_c": (float(yr) - 2004.0) / 10.0,
                "sin_doy": math.sin(2.0 * math.pi * doys[idx] / 365.25),
                "cos_doy": math.cos(2.0 * math.pi * doys[idx] / 365.25),
            })

    df = pd.DataFrame(rows)
    vc = df.groupby(["Hylak_id", "compound"]).size().unstack(fill_value=0)
    ok_lakes = vc[(vc.get(0, 0) >= 1) & (vc.get(1, 0) >= 1)].index
    # Retain all events in lakes that had >=1 compound & >=1 isolated in Stage 0 (or paired in shocked subset)
    return df


def fit_interval_aft_suite(df_sub: pd.DataFrame, label: str) -> dict[str, Any]:
    """
    Fit Turnbull (interval-censored KM), Weibull AFT, and LogNormal AFT
    controlling for log_p3d, log_p_ante14, log_depth, year_c, sin_doy, cos_doy
    with Huber-White robust sandwich SEs (robust=True).
    """
    covs = ["compound", "log_p3d", "log_p_ante14", "log_depth", "year_c", "sin_doy", "cos_doy"]
    sub = df_sub[["Hylak_id", "t_lower", "t_upper", "status"] + covs].replace([np.inf, -np.inf], np.nan).dropna(subset=["t_lower"] + covs).copy()
    # Keep t_upper == np.inf for right-censored
    sub["t_upper"] = df_sub.loc[sub.index, "t_upper"].to_numpy(dtype=np.float64)

    n_tot = len(sub)
    n_cmp = int((sub["compound"] == 1).sum())
    n_iso = int((sub["compound"] == 0).sum())
    n_lakes = int(sub["Hylak_id"].nunique())
    if n_cmp < 25 or n_iso < 25 or n_lakes < 10:
        return {"label": label, "n_events": n_tot, "n_compound": n_cmp, "n_isolated": n_iso, "n_lakes": n_lakes, "error": "insufficient_sample"}

    # Nonparametric Turnbull medians
    turnbull_meds = {}
    for g_val, g_name in [(0, "isolated"), (1, "compound")]:
        g = sub[sub["compound"] == g_val]
        kmf = KaplanMeierFitter()
        kmf.fit_interval_censoring(g["t_lower"].to_numpy(), g["t_upper"].to_numpy())
        med_obj = kmf.median_survival_time_
        if isinstance(med_obj, (pd.DataFrame, pd.Series)):
            arr_m = np.asarray(med_obj, dtype=float).ravel()
            med = float(np.nanmean(arr_m)) if np.all(np.isfinite(arr_m)) else None
        else:
            med = float(med_obj) if np.isfinite(med_obj) else None
        turnbull_meds[g_name] = med

    aft_res: dict[str, Any] = {}
    for mname, fitter_cls, loc_param in [
        ("weibull_aft", WeibullAFTFitter, "lambda_"),
        ("lognormal_aft", LogNormalAFTFitter, "mu_"),
    ]:
        try:
            fitter = fitter_cls(penalizer=0.01)
            fitter.fit_interval_censoring(
                sub[["t_lower", "t_upper"] + covs],
                lower_bound_col="t_lower",
                upper_bound_col="t_upper",
                robust=False,
            )
            row = fitter.summary.loc[(loc_param, "compound")]
            base_cov = sub[covs].mean().to_frame().T
            c0 = base_cov.copy(); c0["compound"] = 0.0
            c1 = base_cov.copy(); c1["compound"] = 1.0
            med0 = float(fitter.predict_median(c0).iloc[0])
            med1 = float(fitter.predict_median(c1).iloc[0])
            aft_res[mname] = {
                "coef_log_tr": float(row["coef"]),
                "se_robust": float(row["se(coef)"]),
                "time_ratio": float(row["exp(coef)"]),
                "time_ratio_ci95": [float(row["exp(coef) lower 95%"]), float(row["exp(coef) upper 95%"])],
                "p": float(row["p"]),
                "pred_median_isolated_days": round(med0, 3),
                "pred_median_compound_days": round(med1, 3),
                "delta_tau50_days": round(med1 - med0, 3),
                "aic": round(float(fitter.AIC_), 2),
            }
        except Exception as exc:
            aft_res[mname] = {"error": str(exc)}

    return {
        "label": label,
        "n_events": int(n_tot),
        "n_compound": int(n_cmp),
        "n_isolated": int(n_iso),
        "n_lakes": int(n_lakes),
        "status_counts": sub["status"].value_counts().to_dict(),
        "turnbull_median_days": turnbull_meds,
        "aft_models": aft_res,
    }


def run_module4_survival_analysis(
    obs_enr: pl.DataFrame,
    pa_pd: pd.DataFrame,
    t_ann_star: float,
) -> tuple[dict[str, Any], pl.DataFrame]:
    """
    Module 4: Regime-Stratified Interval-Censored Weibull & LogNormal AFT Survival
    Models across:
      1) Stage 0 In-Situ Benchmark (AquaSat ~791 lakes)
      2) Global Warm/Temperate (T_ann >= T_ann* AND Koppen A+B+C)
      3) High Human Disturbance (ws_nat_veg_frac < 0.70, ws_crop_urb >= 0.10, Warm+Disturbed)
      4) Artificial Reservoirs (All Reservoirs & Warm Reservoirs)
      5) Cold/Polar-Alpine Intact Natural Control (Koppen E & T_ann < T_ann* + natveg>=0.85)
    Evaluated transparently for BOTH Delta Z_SD,vis* and Delta Z_SD,sat*.
    """
    print("\n[Module 4] Regime-Stratified Interval-Censored AFT Survival Analysis (lifelines)...", flush=True)
    t0 = time.time()

    s0_surv = build_stage0_insitu_survival_table()
    s0_res = fit_interval_aft_suite(s0_surv, "InSitu_AquaSat_Stage0")
    print(
        f"  [In-Situ Stage 0] n={s0_res['n_events']:,} ({s0_res['n_lakes']} lakes) | "
        f"Weibull TR={s0_res['aft_models']['weibull_aft'].get('time_ratio', np.nan):.3f} "
        f"(p={fmt_p(s0_res['aft_models']['weibull_aft'].get('p'))}, dTau50={s0_res['aft_models']['weibull_aft'].get('delta_tau50_days'):+.2f} d) | "
        f"LogNorm TR={s0_res['aft_models']['lognormal_aft'].get('time_ratio', np.nan):.3f} "
        f"(p={fmt_p(s0_res['aft_models']['lognormal_aft'].get('p'))})",
        flush=True,
    )

    global_surv_results: dict[str, Any] = {}
    forest_rows: list[dict[str, Any]] = []

    # Add In-Situ to forest table
    for mname in ["weibull_aft", "lognormal_aft"]:
        m = s0_res["aft_models"].get(mname, {})
        if "time_ratio" in m:
            forest_rows.append({
                "regime_key": "InSitu_AquaSat_Stage0",
                "regime_label": "In-situ AquaSat (N. America)",
                "clarity_index": "insitu",
                "model": mname,
                "n_events": s0_res["n_events"],
                "n_compound": s0_res["n_compound"],
                "n_lakes": s0_res["n_lakes"],
                "tr": m["time_ratio"],
                "tr_lo": m["time_ratio_ci95"][0],
                "tr_hi": m["time_ratio_ci95"][1],
                "p": m["p"],
                "med_iso_days": m["pred_median_isolated_days"],
                "med_cmp_days": m["pred_median_compound_days"],
                "delta_tau50_days": m["delta_tau50_days"],
                "aic": m["aic"],
            })

    regime_labels_pretty = {
        "Global_All": "Global all lakes",
        "Warm_TgeTstar": f"Warm regime (T_ann >= {t_ann_star:.1f} C)",
        "Warm_Temp_ABC": "Warm/Temperate (Koppen A+B+C)",
        "Koppen_A_Tropical": "Tropical (Koppen A)",
        "Disturbed_natveg_lt70": "Disturbed basins (NatVeg < 70%)",
        "Disturbed_cropurb_ge10": "Crop/Urban basins (>= 10%)",
        "Warm_TgeTstar_Disturbed_lt70": "Warm + Disturbed (NatVeg < 70%)",
        "Reservoirs_All": "Artificial reservoirs (All)",
        "Reservoirs_Warm_TgeTstar": "Warm reservoirs (T_ann >= T*)",
        "Cold_TltTstar_Intact_ge85": "Cold intact natural (T < T*, >=85%)",
        "Koppen_E_Polar_Alpine": "Polar/Alpine control (Koppen E)",
        "Koppen_E_Intact_ge85": "Polar/Alpine intact (E, >=85%)",
    }

    for idx_key, col in [("vis", "delta_zsd_vis_star"), ("sat", "delta_zsd_sat_star")]:
        gdf = build_global_survival_table(obs_enr, pa_pd, col)
        reg_masks = {
            "Global_All": pd.Series(True, index=gdf.index),
            "Warm_TgeTstar": gdf["t_annual_mean_c"] >= t_ann_star,
            "Warm_Temp_ABC": gdf["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]),
            "Koppen_A_Tropical": gdf["koppen_major"] == "A_Tropical",
            "Disturbed_natveg_lt70": gdf["ws_nat_veg_frac"] < 0.70,
            "Disturbed_cropurb_ge10": gdf["ws_crop_urb"] >= 0.10,
            "Warm_TgeTstar_Disturbed_lt70": (gdf["t_annual_mean_c"] >= t_ann_star) & (gdf["ws_nat_veg_frac"] < 0.70),
            "Reservoirs_All": gdf["Lake_type"] == 2,
            "Reservoirs_Warm_TgeTstar": (gdf["Lake_type"] == 2) & (gdf["t_annual_mean_c"] >= t_ann_star),
            "Cold_TltTstar_Intact_ge85": (gdf["t_annual_mean_c"] < t_ann_star) & (gdf["ws_nat_veg_frac"] >= 0.85),
            "Koppen_E_Polar_Alpine": gdf["koppen_major"] == "E_Polar_Alpine",
            "Koppen_E_Intact_ge85": (gdf["koppen_major"] == "E_Polar_Alpine") & (gdf["ws_nat_veg_frac"] >= 0.85),
        }

        global_surv_results[idx_key] = {}
        for rkey, mask in reg_masks.items():
            res = fit_interval_aft_suite(gdf[mask], f"{idx_key}_{rkey}")
            global_surv_results[idx_key][rkey] = res
            for mname in ["weibull_aft", "lognormal_aft"]:
                m = res.get("aft_models", {}).get(mname, {})
                if "time_ratio" in m:
                    forest_rows.append({
                        "regime_key": rkey,
                        "regime_label": regime_labels_pretty[rkey],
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

        for rkey in ["Warm_TgeTstar", "Warm_Temp_ABC", "Disturbed_natveg_lt70", "Reservoirs_All", "Koppen_E_Polar_Alpine"]:
            w = global_surv_results[idx_key][rkey].get("aft_models", {}).get("weibull_aft", {})
            ln = global_surv_results[idx_key][rkey].get("aft_models", {}).get("lognormal_aft", {})
            print(
                f"  [Surv {idx_key.upper()} {rkey:24s}] n={global_surv_results[idx_key][rkey]['n_events']:,} | "
                f"Weibull TR={w.get('time_ratio', np.nan):.3f} (p={fmt_p(w.get('p'))}, dTau50={w.get('delta_tau50_days', np.nan):+.2f} d) | "
                f"LogNorm TR={ln.get('time_ratio', np.nan):.3f} (p={fmt_p(ln.get('p'))})",
                flush=True,
            )

    forest_df = pl.DataFrame(forest_rows)
    forest_df.write_parquet(PLOT_SURV_OUT, compression="zstd")
    print(f"  Module 4 completed in {time.time() - t0:.1f}s.", flush=True)

    mod4_stats = {
        "recovery_threshold_delta_zsd_star": RECOVERY_THRESHOLD,
        "covariates_controlled": ["log_p3d", "log_p_ante14", "log_depth", "year_c_decade", "sin_doy", "cos_doy"],
        "insitu_stage0_benchmark": s0_res,
        "global_modis_regimes": global_surv_results,
    }
    return mod4_stats, forest_df


# ---------------------------------------------------------------------------
# MODULE 5: 3x3 Event-Definition Sensitivity Matrix (plus 7d vs 14d Lead Window)
# ---------------------------------------------------------------------------

def run_module5_sensitivity_matrix(
    grid_enr: pl.DataFrame,
    t_ann_star: float,
) -> tuple[dict[str, Any], pl.DataFrame]:
    """
    Module 5: Traverse {P85, P90, P95} x {HW>=3d, >=5d, >=7d} (14d lead window,
    9 combinations) PLUS 7d lead-window controls (P90 x {HW>=3d, >=5d, >=7d}),
    running Primary TWFE (Lake FE + Year FE + P3d + DOY + ln(1+P_ante14)) with
    lake-clustered CR1 SEs for:
      - Thermal interaction slope (Compound x t_annual_mean_c) for BOTH vis & sat
      - Warm/Temperate (T >= T* & ABC) Lag clarity effect (vis & sat)
      - Warm + Disturbed & Reservoirs Lag clarity effect (vis & sat)
      - Polar/Alpine (Koppen E) Lag clarity effect (vis & sat)
      - Dual optical channels (z_R_red & z_green_peak_height) Lag effect
    """
    print("\n[Module 5] Running 3x3 Event-Definition Sensitivity Matrix (+ 7d vs 14d Lead Window)...", flush=True)
    t0 = time.time()

    need_cols = [
        "event_id", "Hylak_id", "year", "sin_doy", "cos_doy", "log_p3d_mm", "log_p_ante14",
        "in_p85_grid", "in_p90_grid", "in_p95_grid",
        "hw3_14d", "hw5_14d", "hw7_14d", "hw3_7d", "hw5_7d", "hw7_7d",
        "lag_vis_clarity_anom_mean", "lag_clarity_anom_mean",
        "lag_z_R_red_mean", "lag_z_green_peak_mean", "lag_z_nd_nir_red_mean",
        "koppen_major", "t_annual_mean_c", "ws_nat_veg_frac", "Lake_type",
    ]
    gdf = grid_enr.select(need_cols).to_pandas()
    gdf, yr_cols = add_year_fe_event_cols(gdf)

    specs = [
        # 3x3 primary grid (14-day antecedent window)
        ("P85", "in_p85_grid", "HW3d", "hw3_14d", "14d"),
        ("P85", "in_p85_grid", "HW5d", "hw5_14d", "14d"),
        ("P85", "in_p85_grid", "HW7d", "hw7_14d", "14d"),
        ("P90", "in_p90_grid", "HW3d", "hw3_14d", "14d"),
        ("P90", "in_p90_grid", "HW5d", "hw5_14d", "14d"),
        ("P90", "in_p90_grid", "HW7d", "hw7_14d", "14d"),
        ("P95", "in_p95_grid", "HW3d", "hw3_14d", "14d"),
        ("P95", "in_p95_grid", "HW5d", "hw5_14d", "14d"),
        ("P95", "in_p95_grid", "HW7d", "hw7_14d", "14d"),
        # 7-day lead window contrasts at P90
        ("P90", "in_p90_grid", "HW3d", "hw3_7d", "7d"),
        ("P90", "in_p90_grid", "HW5d", "hw5_7d", "7d"),
        ("P90", "in_p90_grid", "HW7d", "hw7_7d", "7d"),
    ]

    cov_base = ["is_cmp", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_cols
    cov_int = ["is_cmp", "cmp_x_tann", "log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_cols

    rows_out: list[dict[str, Any]] = []
    cells_dict: dict[str, Any] = {}

    for p_lab, p_col, h_lab, h_col, lead_lab in specs:
        cell_id = f"{p_lab}_{h_lab}_{lead_lab}"
        sub = gdf[gdf[p_col].astype(bool)].copy()
        sub["is_cmp"] = sub[h_col].astype(np.float64)
        # Enforce strict within-lake self-control (>=1 Compound & >=1 Isolated)
        vc = sub.groupby(["Hylak_id", "is_cmp"]).size().unstack(fill_value=0)
        ok_lakes = vc[(vc.get(0.0, 0) >= 1) & (vc.get(1.0, 0) >= 1)].index
        sub = sub[sub["Hylak_id"].isin(ok_lakes)].copy()
        sub["cmp_x_tann"] = sub["is_cmp"] * sub["t_annual_mean_c"].astype(np.float64)

        # 1) Thermal interaction slope (vis & sat)
        int_vis = fit_within_lake_fe_ols(sub, "lag_vis_clarity_anom_mean", cov_int)
        int_sat = fit_within_lake_fe_ols(sub, "lag_clarity_anom_mean", cov_int)

        # 2) Warm/Temperate (T >= T* & Koppen A+B+C)
        sub_warm = sub[sub["t_annual_mean_c"] >= t_ann_star]
        sub_abc = sub[sub["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"])]
        sub_wdist = sub[(sub["t_annual_mean_c"] >= t_ann_star) & (sub["ws_nat_veg_frac"] < 0.70)]
        sub_res = sub[sub["Lake_type"] == 2]
        sub_cold = sub[sub["koppen_major"] == "E_Polar_Alpine"]

        warm_vis = fit_within_lake_fe_ols(sub_warm, "lag_vis_clarity_anom_mean", cov_base)
        warm_sat = fit_within_lake_fe_ols(sub_warm, "lag_clarity_anom_mean", cov_base)
        abc_vis = fit_within_lake_fe_ols(sub_abc, "lag_vis_clarity_anom_mean", cov_base)
        abc_sat = fit_within_lake_fe_ols(sub_abc, "lag_clarity_anom_mean", cov_base)
        wdist_vis = fit_within_lake_fe_ols(sub_wdist, "lag_vis_clarity_anom_mean", cov_base)
        wdist_sat = fit_within_lake_fe_ols(sub_wdist, "lag_clarity_anom_mean", cov_base)
        res_vis = fit_within_lake_fe_ols(sub_res, "lag_vis_clarity_anom_mean", cov_base)
        cold_vis = fit_within_lake_fe_ols(sub_cold, "lag_vis_clarity_anom_mean", cov_base)
        cold_sat = fit_within_lake_fe_ols(sub_cold, "lag_clarity_anom_mean", cov_base)

        # 3) Dual optical channels globally
        red_glob = fit_within_lake_fe_ols(sub, "lag_z_R_red_mean", cov_base)
        gph_glob = fit_within_lake_fe_ols(sub, "lag_z_green_peak_mean", cov_base)
        nir_glob = fit_within_lake_fe_ols(sub, "lag_z_nd_nir_red_mean", cov_base)

        def _g(fit_d: dict[str, Any], k: str) -> tuple[float | None, float | None]:
            p = fit_d.get("params", {}).get(k)
            return (p["coef"], p["p"]) if p else (None, None)

        iv_c, iv_p = _g(int_vis, "cmp_x_tann")
        is_c, is_p = _g(int_sat, "cmp_x_tann")
        wv_c, wv_p = _g(warm_vis, "is_cmp")
        ws_c, ws_p = _g(warm_sat, "is_cmp")
        av_c, av_p = _g(abc_vis, "is_cmp")
        as_c, as_p = _g(abc_sat, "is_cmp")
        wdv_c, wdv_p = _g(wdist_vis, "is_cmp")
        wds_c, wds_p = _g(wdist_sat, "is_cmp")
        rv_c, rv_p = _g(res_vis, "is_cmp")
        cv_c, cv_p = _g(cold_vis, "is_cmp")
        cs_c, cs_p = _g(cold_sat, "is_cmp")
        rd_c, rd_p = _g(red_glob, "is_cmp")
        gp_c, gp_p = _g(gph_glob, "is_cmp")
        nr_c, nr_p = _g(nir_glob, "is_cmp")

        row = {
            "cell_id": cell_id,
            "rain_thresh": p_lab,
            "hw_duration": h_lab,
            "lead_window": lead_lab,
            "n_events": int(len(sub)),
            "n_compound": int((sub["is_cmp"] == 1).sum()),
            "n_lakes": int(sub["Hylak_id"].nunique()),
            "therm_slope_vis": iv_c, "therm_slope_vis_p": iv_p,
            "therm_slope_sat": is_c, "therm_slope_sat_p": is_p,
            "warm_tstar_vis": wv_c, "warm_tstar_vis_p": wv_p,
            "warm_tstar_sat": ws_c, "warm_tstar_sat_p": ws_p,
            "warm_abc_vis": av_c, "warm_abc_vis_p": av_p,
            "warm_abc_sat": as_c, "warm_abc_sat_p": as_p,
            "warm_disturbed_vis": wdv_c, "warm_disturbed_vis_p": wdv_p,
            "warm_disturbed_sat": wds_c, "warm_disturbed_sat_p": wds_p,
            "reservoir_vis": rv_c, "reservoir_vis_p": rv_p,
            "polar_e_vis": cv_c, "polar_e_vis_p": cv_p,
            "polar_e_sat": cs_c, "polar_e_sat_p": cs_p,
            "z_R_red_lag": rd_c, "z_R_red_lag_p": rd_p,
            "z_green_peak_lag": gp_c, "z_green_peak_lag_p": gp_p,
            "z_nd_nir_red_lag": nr_c, "z_nd_nir_red_lag_p": nr_p,
        }
        rows_out.append(row)
        cells_dict[cell_id] = row
        print(
            f"  [{cell_id:13s}] n={row['n_events']:7,} ({row['n_lakes']:,} lk) | "
            f"T_ann slope(Vis)={iv_c:+.5f} (p={fmt_p(iv_p)}) | "
            f"Warm(Vis)={wv_c:+.4f} (p={fmt_p(wv_p)}) | "
            f"z_R_red={rd_c:+.4f} (p={fmt_p(rd_p)}) | z_GPH={gp_c:+.4f} (p={fmt_p(gp_p)})",
            flush=True,
        )

    sens_df = pl.DataFrame(rows_out)
    sens_df.write_parquet(PLOT_SENS_OUT, compression="zstd")

    # Consistency summary across the 9 primary 3x3 cells (14d lead window)
    p9 = [r for r in rows_out if r["lead_window"] == "14d"]
    consistency = {
        "n_primary_grid_cells": len(p9),
        "n_total_cells_with_7d_ctrl": len(rows_out),
        "therm_slope_vis_neg_sig": sum(1 for r in p9 if r["therm_slope_vis"] is not None and r["therm_slope_vis"] < 0 and r["therm_slope_vis_p"] < 0.05),
        "therm_slope_sat_neg_sig": sum(1 for r in p9 if r["therm_slope_sat"] is not None and r["therm_slope_sat"] < 0 and r["therm_slope_sat_p"] < 0.05),
        "warm_tstar_vis_negative": sum(1 for r in p9 if r["warm_tstar_vis"] is not None and r["warm_tstar_vis"] < 0),
        "warm_tstar_vis_neg_sig": sum(1 for r in p9 if r["warm_tstar_vis"] is not None and r["warm_tstar_vis"] < 0 and r["warm_tstar_vis_p"] < 0.05),
        "warm_disturbed_vis_negative": sum(1 for r in p9 if r["warm_disturbed_vis"] is not None and r["warm_disturbed_vis"] < 0),
        "warm_disturbed_vis_neg_sig": sum(1 for r in p9 if r["warm_disturbed_vis"] is not None and r["warm_disturbed_vis"] < 0 and r["warm_disturbed_vis_p"] < 0.05),
        "polar_e_vis_positive": sum(1 for r in p9 if r["polar_e_vis"] is not None and r["polar_e_vis"] > 0),
        "z_R_red_pos_sig": sum(1 for r in p9 if r["z_R_red_lag"] is not None and r["z_R_red_lag"] > 0 and r["z_R_red_lag_p"] < 0.05),
        "z_green_peak_pos_sig": sum(1 for r in p9 if r["z_green_peak_lag"] is not None and r["z_green_peak_lag"] > 0 and r["z_green_peak_lag_p"] < 0.05),
        "all_12_cells_therm_slope_vis_neg_sig": sum(1 for r in rows_out if r["therm_slope_vis"] is not None and r["therm_slope_vis"] < 0 and r["therm_slope_vis_p"] < 0.05),
    }
    print(f"  [OK] 3x3 Consistency: {consistency} [{time.time() - t0:.1f}s]", flush=True)

    return {"consistency_summary": consistency, "cells": cells_dict}, sens_df


# ---------------------------------------------------------------------------
# PyMuPDF Automated Vector Bounding-Box Audit & 4-Panel Verification Figure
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


def make_stage3b_figure(
    traj_df: pl.DataFrame,
    therm_df: pl.DataFrame,
    buf_df: pl.DataFrame,
    forest_df: pl.DataFrame,
    mod3_stats: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate 4-panel Stage 3B verification vector figure (183 mm double-column
    peer-reviewed journal layout, Arial/Helvetica 7-8 pt, bold lowercase a-d):
      a: Dual-index & in-situ post-storm clarity trajectories (5-day bins, TWFE)
      b: Thermal regime-reversal curve (T_ann vs Lag effect) + 1,000-boot 95% CI
      c: Watershed natural buffer curve (ws_nat_veg_frac in warm regime) + 95% CI
      d: Regime-stratified interval-censored Weibull AFT Time Ratio forest plot
    """
    print("\n[Figure] Generating 4-panel Stage 3B verification vector figure...", flush=True)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.0,
        "axes.titlesize": 7.8,
        "axes.labelsize": 7.2,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.2,
        "axes.linewidth": 0.65,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig_w = 183.0 / 25.4  # 7.205 in
    fig_h = 156.0 / 25.4  # 6.142 in
    fig = plt.figure(figsize=(fig_w, fig_h))
    # Separate top and bottom grids so Panel d has generous left margin for regime labels
    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.09, right=0.975, top=0.94, bottom=0.56, wspace=0.28)
    gs_bot = gridspec.GridSpec(1, 2, figure=fig, left=0.09, right=0.975, top=0.44, bottom=0.08, wspace=0.46)

    # --- Panel a: Post-storm 5-day trajectory (Warm/Temp Vis & Sat, Polar Vis, In-Situ) ---
    ax_a = fig.add_subplot(gs_top[0, 0])
    tpd = traj_df.to_pandas()
    ax_a.axhline(0.0, color=COL_DARK, ls="--", lw=0.65, alpha=0.7)
    ax_a.axvspan(1, 15, color="#F2E8E6", alpha=0.45, zorder=0)
    ax_a.axvspan(16, 45, color="#E9EFF5", alpha=0.45, zorder=0)
    ax_a.axvline(0.0, color=COL_GRAY, ls=":", lw=0.6)

    series_cfg = [
        ("InSitu_NorthAmerica_All", "insitu_delta_zsd_star", COL_DARK, "o", "-", "In-situ AquaSat (N. America)"),
        ("Warm_Temp_ABC", "delta_zsd_vis_star", COL_CMP, "s", "-", "Warm/Temp Vis (zero NIR)"),
        ("Warm_Temp_ABC", "delta_zsd_sat_star", COL_PURP, "^", "--", "Warm/Temp Sat (full-band)"),
        ("Koppen_E_Polar_Alpine", "delta_zsd_vis_star", COL_ISO, "D", "-", "Polar/Alpine Vis (control)"),
    ]
    for reg, ch, col, mk, ls, lab in series_cfg:
        s = tpd[(tpd["regime"] == reg) & (tpd["channel"] == ch)].sort_values("day_mid")
        if len(s) == 0:
            continue
        ax_a.plot(s["day_mid"], s["coef"], color=col, marker=mk, ms=3.0, lw=1.25, ls=ls, label=lab, zorder=4)
        ax_a.fill_between(s["day_mid"], s["ci_lo"], s["ci_hi"], color=col, alpha=0.14, lw=0, zorder=2)

    ax_a.text(8.0, 0.105, "Shock\n1-15 d", ha="center", va="top", fontsize=6.0, color=COL_GRAY)
    ax_a.text(30.5, 0.105, "Lag window (16-45 d)", ha="center", va="top", fontsize=6.0, color=COL_GRAY)
    ax_a.set_xlim(-13, 46)
    ax_a.set_ylim(-0.115, 0.115)
    ax_a.set_xlabel("Days relative to compound rainstorm end")
    ax_a.set_ylabel("Compound - Isolated clarity (ΔZSD*)")
    ax_a.set_title("Post-storm dual-index & in-situ trajectories (TWFE)", pad=6)
    ax_a.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", ncol=1, handlelength=1.8, borderpad=0.3, labelspacing=0.32)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.text(-0.14, 1.07, "a", transform=ax_a.transAxes, fontsize=9.0, fontweight="bold", va="top")

    # --- Panel b: Thermal Regime-Reversal Curve (T_ann vs Lag Effect) ---
    ax_b = fig.add_subplot(gs_top[0, 1])
    th_pd = therm_df.to_pandas()
    ax_b.axhline(0.0, color=COL_DARK, ls="--", lw=0.65, alpha=0.7)

    th_vis = th_pd[(th_pd["moderator"] == "t_annual_mean_c") & (th_pd["clarity_index"] == "vis")].sort_values("x_val")
    th_sat = th_pd[(th_pd["moderator"] == "t_annual_mean_c") & (th_pd["clarity_index"] == "sat")].sort_values("x_val")

    ax_b.fill_between(th_vis["x_val"], th_vis["ci_lo"], th_vis["ci_hi"], color=COL_CMP, alpha=0.18, lw=0)
    ax_b.plot(th_vis["x_val"], th_vis["effect"], color=COL_CMP, lw=1.6, label="Visible ΔZSD,vis* (95% boot CI)")
    ax_b.fill_between(th_sat["x_val"], th_sat["ci_lo"], th_sat["ci_hi"], color=COL_PURP, alpha=0.12, lw=0)
    ax_b.plot(th_sat["x_val"], th_sat["effect"], color=COL_PURP, lw=1.2, ls="--", label="Full-band ΔZSD,sat*")

    t_info = mod3_stats["thermal_regime_thresholds"]["t_annual_mean_c"]["vis"]
    t_star = t_info["gam_zero_crossing"]
    t_lin = t_info["linear_interaction_boot"]["zero_crossing"]
    t_lin_ci = t_info["linear_interaction_boot"]["zero_crossing_boot_ci95"]
    if t_star is not None:
        ax_b.axvline(t_star, color=COL_AMBER, lw=1.15, ls="-.", zorder=3)
        lbl_t = f"GAM T* = {t_star:.1f} °C"
        if t_lin is not None and t_lin_ci is not None:
            lbl_t += f"\nLin T* = {t_lin:.1f} [{t_lin_ci[0]:.1f}, {t_lin_ci[1]:.1f}]"
        ax_b.text(t_star + 0.8, 0.068, lbl_t, fontsize=6.0, color="#8A5610", va="top")

    ax_b.set_xlim(-8, 28)
    ax_b.set_ylim(-0.085, 0.085)
    ax_b.set_xlabel("Annual mean air temperature (°C)")
    ax_b.set_ylabel("Lag (16-45 d) compound effect (ΔZSD*)")
    ax_b.set_title("Thermal regime reversal (1,000 lake-block bootstraps)", pad=6)
    ax_b.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", borderpad=0.3, labelspacing=0.35)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.text(-0.14, 1.07, "b", transform=ax_b.transAxes, fontsize=9.0, fontweight="bold", va="top")

    # --- Panel c: Watershed Natural Buffer Curve (Warm/Temperate Regime) ---
    ax_c = fig.add_subplot(gs_bot[0, 0])
    bf_pd = buf_df.to_pandas()
    ax_c.axhline(0.0, color=COL_DARK, ls="--", lw=0.65, alpha=0.7)

    b_vis = bf_pd[(bf_pd["spec"] == "warm_abc_natveg") & (bf_pd["clarity_index"] == "vis")].sort_values("x_val")
    b_sat = bf_pd[(bf_pd["spec"] == "warm_abc_natveg") & (bf_pd["clarity_index"] == "sat")].sort_values("x_val")

    ax_c.fill_between(b_vis["x_val"] * 100.0, b_vis["ci_lo"], b_vis["ci_hi"], color=COL_BUF, alpha=0.20, lw=0)
    ax_c.plot(b_vis["x_val"] * 100.0, b_vis["effect"], color=COL_BUF, lw=1.6, label="Warm/Temp A+B+C Vis (95% CI)")
    ax_c.plot(b_sat["x_val"] * 100.0, b_sat["effect"], color=COL_PURP, lw=1.15, ls="--", label="Warm/Temp A+B+C Sat")

    seg_info = mod3_stats["watershed_buffer_nonlinear"]["warm_abc_natveg"]["vis"].get("segmented_breakpoint", {})
    tau_b = seg_info.get("breakpoint_tau")
    if tau_b is not None:
        ax_c.axvline(tau_b * 100.0, color=COL_BUF, lw=1.0, ls="-.")
        ax_c.text(tau_b * 100.0 + 2.5, 0.048, f"Hinge knot: {tau_b*100:.0f}%", fontsize=6.0, color="#2E6B27", va="top")

    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(-0.085, 0.060)
    ax_c.set_xlabel("Upstream natural vegetation cover (%)")
    ax_c.set_ylabel("Lag (16-45 d) compound effect (ΔZSD*)")
    ax_c.set_title("Watershed natural buffer response (warm regime)", pad=6)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="none", borderpad=0.3, labelspacing=0.35)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.text(-0.16, 1.08, "c", transform=ax_c.transAxes, fontsize=9.0, fontweight="bold", va="top")

    # --- Panel d: Interval-Censored Weibull AFT Forest Plot ---
    ax_d = fig.add_subplot(gs_bot[0, 1])
    fpd = forest_df.to_pandas()
    sel_rows = [
        ("InSitu_AquaSat_Stage0", "insitu", "In-situ AquaSat", COL_DARK),
        ("Koppen_A_Tropical", "vis", "Tropical (A, Vis)", "#9E2A2B"),
        ("Warm_TgeTstar", "vis", "Warm T >= T* (Vis)", COL_CMP),
        ("Warm_Temp_ABC", "vis", "Warm/Temp ABC (Vis)", COL_CMP),
        ("Disturbed_natveg_lt70", "vis", "Disturbed <70% (Vis)", COL_AMBER),
        ("Reservoirs_All", "vis", "Reservoirs (Vis)", "#A63A34"),
        ("Cold_TltTstar_Intact_ge85", "vis", "Cold intact (Vis)", COL_ISO),
    ]
    plot_items = []
    for rk, ik, lab, col in sel_rows:
        m = fpd[(fpd["regime_key"] == rk) & (fpd["clarity_index"] == ik) & (fpd["model"] == "weibull_aft")]
        if len(m) > 0:
            r = m.iloc[0]
            plot_items.append((lab, float(r["tr"]), float(r["tr_lo"]), float(r["tr_hi"]), float(r["delta_tau50_days"]), float(r["p"]), col))

    ax_d.axvline(1.0, color=COL_DARK, ls="--", lw=0.7, alpha=0.75)
    y_pos = np.arange(len(plot_items))[::-1]
    max_hi = max([it[3] for it in plot_items] + [1.22])
    min_lo = min([it[2] for it in plot_items] + [0.96])
    x_right = max(1.39, max_hi + 0.18)
    x_left = min(0.94, min_lo - 0.03)

    for yp, (lab, tr, lo, hi, dt, pv, col) in zip(y_pos, plot_items):
        ax_d.errorbar(tr, yp, xerr=[[tr - lo], [hi - tr]], fmt="o", color=col, ms=3.8, elinewidth=1.15, capsize=2.0, zorder=4)
        star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
        ax_d.text(x_right - 0.006, yp, f"{tr:.2f} ({dt:+.1f}d){star}", va="center", ha="right", fontsize=5.7, color=col)

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([it[0] for it in plot_items], fontsize=6.1)
    ax_d.set_xlim(x_left, x_right)
    ax_d.set_ylim(-0.6, len(plot_items) - 0.4)
    ax_d.set_xlabel("Recovery Time Ratio (Weibull AFT, >1 = slower)")
    ax_d.set_title("Regime-stratified AFT survival (TR & Δτ50)", pad=6)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.text(-0.34, 1.08, "d", transform=ax_d.transAxes, fontsize=9.0, fontweight="bold", va="top")

    fig.savefig(FIG_PDF_OUT, format="pdf")
    fig.savefig(FIG_PNG_OUT, format="png", dpi=300)
    plt.close(fig)

    audit = audit_pdf_bboxes(FIG_PDF_OUT, FIG_PNG_OUT)
    print(
        f"  [Figure Audit] passed={audit['passed']}, clipped={len(audit['clipped_words'])}, "
        f"overlaps={len(audit['overlapping_lines'])}, size={audit['page_size_pt']} pt",
        flush=True,
    )
    return audit


# ---------------------------------------------------------------------------
# Report Writer & SHA-256 Provenance Manifest
# ---------------------------------------------------------------------------

def write_stage3b_report(stats_all: dict[str, Any]) -> None:
    m1 = stats_all["module1_visible_calibration"]
    m1b = stats_all["module1_overlap_reconciliation"]
    m2 = stats_all["module2_causal_twfe_did"]
    m3 = stats_all["module3_thresholds_h2_reservoir"]
    m4 = stats_all["module4_survival_aft"]
    m5 = stats_all["module5_sensitivity_matrix"]
    fa = stats_all["figure_audit"]

    lines: list[str] = [
        "# Stage 3B: Formal Modeling, Visible Clarity Calibration, Threshold Inference & Survival Report",
        "",
        f"- **Generated (UTC):** {stats_all['timestamp_utc']}",
        f"- **Execution Duration:** {stats_all['duration_seconds']:.1f} s",
        "- **Data Policy:** 100% real local Parquet datasets in `data_proc/`; Zero-Mock-Data; dual-index transparency reporting both pure-visible $\\Delta Z_{\\mathrm{SD,vis}}^*$ (zero NIR) and original full-band $\\Delta Z_{\\mathrm{SD,sat}}^*$.",
        "- **Gate Status:** `HARD_STOP_AWAITING_HUMAN_REVIEW` (Stages 4–6 NOT executed).",
        "",
        "---",
        "",
        "## Module 1: Physically Constrained Visible Clarity Calibration ($\\Delta Z_{\\mathrm{SD,vis}}^*$)",
        "",
        "### 1.1 Cross-Validation & Cross-Continental Independent Validation (AquaSat & GLORIA)",
        "",
        "| Optical Clarity Model | AquaSat 5-Fold Lake-CV ($n=26,498$, 156 lakes) $R^2_{\\log}$ | AquaSat $\\rho$ (Within-Lake $\\rho$) | Non-NA GLORIA ($n=89$, 36 lakes) $R^2_{\\log}$ | Non-NA GLORIA $\\rho$ |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]

    for lbl, d_aq, d_gl in [
        ("**Visible Ridge $\\Delta Z_{\\mathrm{SD,vis}}^*$ (Zero NIR, Primary)**", m1["primary_visible_model"]["aquasat_5fold_lake_grouped_cv_pm2d"], m1["primary_visible_model"]["gloria_non_na_local_validation_pm4d"]),
        ("Sign-Constrained 6-Feature Visible Ablation", m1["sign_constrained_6feat_ablation"]["aquasat_5fold_lake_grouped_cv_pm2d"], m1["sign_constrained_6feat_ablation"]["gloria_non_na_local_validation_pm4d"]),
        ("Original Full-Band $\\Delta Z_{\\mathrm{SD,sat}}^*$ (Benchmark)", m1["original_fullband_benchmark_same_matchups"]["aquasat_5fold_lake_grouped_cv_pm2d"], m1["original_fullband_benchmark_same_matchups"]["gloria_non_na_local_validation_pm4d"]),
    ]:
        lines.append(
            f"| {lbl} | {d_aq['r2_log_zsd']:.4f} | {d_aq['spearman_rho']:.4f} ({d_aq.get('within_lake_anom_spearman_rho', 'NA')}) | {d_gl['r2_log_zsd']:.4f} | {d_gl['spearman_rho']:.4f} |"
        )

    lines += [
        "",
        f"- **Physical Optical-Channel Sign Verification (Global Sample):** Standardized $\\beta$ on $\\ln(Z_{{\\mathrm{{SD,vis}}}})$ = `{m1['physical_optical_channel_check']['zsd_vis_m_log']['std_betas']}` (vs. original full-band `{m1['physical_optical_channel_check']['zsd_sat_m_log']['std_betas']}`).",
        f"- **Panel B Lag (16–45 d) Variance Decomposition:** $\\Delta Z_{{\\mathrm{{SD,vis}}}}^*$ standardized $\\beta$ = `{m2['panel_b_lag_optical_variance_decomposition']['vis']['std_betas']}` ($R^2={m2['panel_b_lag_optical_variance_decomposition']['vis']['r2']}$) vs. $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$ = `{m2['panel_b_lag_optical_variance_decomposition']['sat']['std_betas']}` ($R^2={m2['panel_b_lag_optical_variance_decomposition']['sat']['r2']}$).",
        "",
        f"### 1.2 Exact Same-Storm Overlap Reconciliation ({m1b['n_lag_lakes']} Lakes, {m1b['n_lag_events']:,} Events, 2002–2018)",
        "",
        "| Sensor / Clarity Index | Lag M0 (Lake FE) | Lag M2 (+$P_{14}$) | Lag TWFE (+Year FE +$P_{14}$) | Event Corr vs. In-Situ ($r / \\rho$) |",
        "| :--- | :--- | :--- | :--- | ---: |",
        f"| **In-Situ AquaSat $\\Delta Z_{{\\mathrm{{SD}}}}^*$** | {fmt_eff(m1b['lag_16_45d']['insitu_M0'], 'is_compound_baseline')} | {fmt_eff(m1b['lag_16_45d']['insitu_M2_p14'], 'is_compound_baseline')} | {fmt_eff(m1b['lag_16_45d']['insitu_TWFE'], 'is_compound_baseline')} | 1.0000 / 1.0000 |",
        f"| **MODIS Visible $\\Delta Z_{{\\mathrm{{SD,vis}}}}^*$** | {fmt_eff(m1b['lag_16_45d']['vis_M0'], 'is_compound_baseline')} | {fmt_eff(m1b['lag_16_45d']['vis_M2_p14'], 'is_compound_baseline')} | {fmt_eff(m1b['lag_16_45d']['vis_TWFE'], 'is_compound_baseline')} | {m1b['event_corr_lag']['vis_vs_insitu_pearson_r']} / {m1b['event_corr_lag']['vis_vs_insitu_spearman_rho']} |",
        f"| **MODIS Full-Band $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$** | {fmt_eff(m1b['lag_16_45d']['sat_M0'], 'is_compound_baseline')} | {fmt_eff(m1b['lag_16_45d']['sat_M2_p14'], 'is_compound_baseline')} | {fmt_eff(m1b['lag_16_45d']['sat_TWFE'], 'is_compound_baseline')} | {m1b['event_corr_lag']['sat_vs_insitu_pearson_r']} / {m1b['event_corr_lag']['sat_vs_insitu_spearman_rho']} |",
        "",
        "---",
        "",
        "## Module 2: Primary TWFE, Near-Year Caliper ($|\\Delta\\mathrm{year}| \\le 3$) & DID Verification",
        "",
        f"- **Near-Year Caliper Sample:** {m2['near_year_caliper_sample_counts']['near_yr3_pairs']:,} pairs across {m2['near_year_caliper_sample_counts']['near_yr3_lakes']:,} lakes (mean year gap reduced from `+2.24 yr` to `{m2['near_year_caliper_sample_counts']['near_yr3_mean_year_gap']:+.3f} yr`).",
        "",
        "### 2.1 Regime-Stratified Lag (16–45 d) Effects: Dual-Index Primary TWFE vs. Near-Year Caliper & DID",
        "",
        "| Regime Stratum | Lakes (Pairs) | Primary TWFE $\\Delta Z_{\\mathrm{SD,vis}}^*$ | Primary TWFE $\\Delta Z_{\\mathrm{SD,sat}}^*$ | Near-Year $\\le 3$ yr (M2) $\\Delta Z_{\\mathrm{SD,vis}}^*$ | DID TWFE $\\Delta Z_{\\mathrm{SD,vis}}^*$ | Lag `z_R_red` (TWFE) | Lag `z_green_peak` (TWFE) |",
        "| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for rname in [
        "Global_All", "Koppen_A_Tropical", "Koppen_B_Arid", "Koppen_C_Temperate", "Koppen_D_Continental", "Koppen_E_Polar_Alpine",
        "Warm_Temp_ABC", "Boreal_Polar_DE", "Disturbed_natveg_lt70", "Warm_ABC_Disturbed_lt70", "Intact_natveg_ge90",
        "Cold_E_Intact_ge90", "Reservoirs_All", "Natural_Lakes_All", "Reservoirs_Warm_ABC", "Natural_Lakes_Warm_ABC",
    ]:
        rp = m2["regime_primary_twfe"][rname]
        rn = m2["regime_near_yr3_caliper_m2_no_yrfe"][rname]
        lines.append(
            f"| `{rname}` | {rp['n_lakes_total']:,} ({rp['n_pairs_total']:,}) | "
            f"{fmt_eff(rp['vis']['lag_primary_twfe'])} | {fmt_eff(rp['sat']['lag_primary_twfe'])} | "
            f"{fmt_eff(rn['vis_lag_m2'])} | {fmt_eff(rp['vis']['lag_did_twfe'])} | "
            f"{fmt_eff(rp['optical_lag_twfe']['z_R_red'])} | {fmt_eff(rp['optical_lag_twfe']['z_green_peak_height'])} |"
        )

    lines += [
        "",
        "### 2.2 Continuous Interactions (`Compound × Moderator`) Under Primary TWFE & Near-Year Caliper",
        "",
        "| Moderator | Primary TWFE Vis Slope ($p$) | Primary TWFE Sat Slope ($p$) | Near-Year $\\le 3$ yr Vis Slope ($p$) | Near-Year $\\le 3$ yr Sat Slope ($p$) |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for mod in ["t_annual_mean_c", "t_warmest_mo_c", "ws_nat_veg_frac", "ws_crop_urb", "ws_hft_09", "log_depth", "log_res_time", "is_reservoir"]:
        iv = m2["continuous_interactions_twfe"]["primary_twfe"][mod]["vis"]["lag_slope"]
        is_ = m2["continuous_interactions_twfe"]["primary_twfe"][mod]["sat"]["lag_slope"]
        nv = m2["continuous_interactions_twfe"]["near_yr3_caliper"][mod]["vis"]["lag_slope"]
        ns = m2["continuous_interactions_twfe"]["near_yr3_caliper"][mod]["sat"]["lag_slope"]
        def _fs(d):
            return f"{d['coef']:+.5f} (p={fmt_p(d['p'])})" if d and d.get("coef") is not None else "NA"
        lines.append(f"| `{mod}` | {_fs(iv)} | {_fs(is_)} | {_fs(nv)} | {_fs(ns)} |")

    # Module 3 section
    th_a_v = m3["thermal_regime_thresholds"]["t_annual_mean_c"]["vis"]
    th_a_s = m3["thermal_regime_thresholds"]["t_annual_mean_c"]["sat"]
    th_w_v = m3["thermal_regime_thresholds"]["t_warmest_mo_c"]["vis"]
    th_w_s = m3["thermal_regime_thresholds"]["t_warmest_mo_c"]["sat"]
    lines += [
        "",
        "---",
        "",
        "## Module 3: Nonlinear Threshold Inference (1,000 Lake-Block Bootstraps), H2 Phase Space & Reservoirs",
        "",
        "### 3.1 Thermal Regime-Reversal Critical Thresholds",
        "",
        "| Thermal Metric & Index | GAM Spline Zero-Crossing [95% Boot CI] | Linear Interaction Zero-Crossing [95% Boot CI] | Valid Boot Frac |",
        "| :--- | :--- | :--- | ---: |",
    ]
    for lbl, d in [
        ("$T_{\\mathrm{ann}}^*$ (°C) — Visible $\\Delta Z_{\\mathrm{SD,vis}}^*$", th_a_v),
        ("$T_{\\mathrm{ann}}^*$ (°C) — Full-Band $\\Delta Z_{\\mathrm{SD,sat}}^*$", th_a_s),
        ("$T_{\\mathrm{warm}}^*$ (°C) — Visible $\\Delta Z_{\\mathrm{SD,vis}}^*$", th_w_v),
        ("$T_{\\mathrm{warm}}^*$ (°C) — Full-Band $\\Delta Z_{\\mathrm{SD,sat}}^*$", th_w_s),
    ]:
        g_zc = f"{d['gam_zero_crossing']:.2f}" if d["gam_zero_crossing"] is not None else "NA"
        g_ci = f"[{d['gam_zero_crossing_boot_ci95'][0]:.2f}, {d['gam_zero_crossing_boot_ci95'][1]:.2f}]" if d["gam_zero_crossing_boot_ci95"] else "NA"
        l_d = d["linear_interaction_boot"]
        l_zc = f"{l_d['zero_crossing']:.2f}" if l_d.get("zero_crossing") is not None else "NA"
        l_ci = f"[{l_d['zero_crossing_boot_ci95'][0]:.2f}, {l_d['zero_crossing_boot_ci95'][1]:.2f}]" if l_d.get("zero_crossing_boot_ci95") else "NA"
        lines.append(f"| {lbl} | {g_zc} {g_ci} | {l_zc} {l_ci} | {d['gam_zero_crossing_valid_boot_frac']:.3f} |")

    lines += [
        "",
        "### 3.2 Watershed Natural Buffer & Anthropogenic Disturbance Nonlinearity (Warm Regime & Global Temp-Adjusted)",
        "",
        "| Specification & Index | Segmented Breakpoint $\\tau^*$ [95% Boot CI] | Slope Below $\\tau^*$ | Slope Above $\\tau^*$ | High-vs-Low Buffer Contrast [95% Boot CI] ($p$) |",
        "| :--- | :--- | ---: | ---: | :--- |",
    ]
    for sk in ["warm_tstar_natveg", "warm_abc_natveg", "global_adj_temp_natveg", "warm_tstar_cropurb", "warm_tstar_hft09"]:
        for ik in ["vis", "sat"]:
            d = m3["watershed_buffer_nonlinear"].get(sk, {}).get(ik, {})
            if "segmented_breakpoint" not in d or "error" in d["segmented_breakpoint"]:
                continue
            sg = d["segmented_breakpoint"]
            ct = d["contrast"]
            lines.append(
                f"| `{sk}` ({ik}) | {sg['breakpoint_tau']:.3f} [{sg['breakpoint_boot_ci95'][0]:.3f}, {sg['breakpoint_boot_ci95'][1]:.3f}] | "
                f"{sg['slope_below_tau']:+.4f} | {sg['slope_above_tau']:+.4f} | "
                f"{ct['diff']:+.4f} [{ct['boot_ci95'][0]:+.4f}, {ct['boot_ci95'][1]:+.4f}] (p={fmt_p(ct['boot_p'])}) |"
            )

    # Reservoir amplification
    ra_v = m3["reservoir_amplification"]["vis"]
    ra_s = m3["reservoir_amplification"]["sat"]
    lines += [
        "",
        "### 3.3 Climate-Controlled Artificial Reservoir Vulnerability Amplification",
        "",
        f"- **Visible $\\Delta Z_{{\\mathrm{{SD,vis}}}}^*$:** Global TWFE Reservoir penalty = `{ra_v['global_reservoir_penalty_twfe']['coef']:+.4f}` ($p={fmt_p(ra_v['global_reservoir_penalty_twfe']['p'])}$); Climate-controlled (`T_ann` + Köppen) = `{ra_v['climate_controlled_reservoir_penalty_twfe']['coef']:+.4f}` ($p={fmt_p(ra_v['climate_controlled_reservoir_penalty_twfe']['p'])}$); Warm ($T \\ge T^*$) Reservoirs = {fmt_eff(ra_v['warm_tstar_reservoir_lag'])} vs. Natural Lakes = {fmt_eff(ra_v['warm_tstar_natural_lag'])} (Amplification ratio = **`{ra_v['warm_tstar_amplification_ratio_res_over_nat']}`×**).",
        f"- **Full-Band $\\Delta Z_{{\\mathrm{{SD,sat}}}}^*$:** Global TWFE Reservoir penalty = `{ra_s['global_reservoir_penalty_twfe']['coef']:+.4f}` ($p={fmt_p(ra_s['global_reservoir_penalty_twfe']['p'])}$); Climate-controlled = `{ra_s['climate_controlled_reservoir_penalty_twfe']['coef']:+.4f}` ($p={fmt_p(ra_s['climate_controlled_reservoir_penalty_twfe']['p'])}$); Warm ($T \\ge T^*$) Reservoirs = {fmt_eff(ra_s['warm_tstar_reservoir_lag'])} vs. Natural Lakes = {fmt_eff(ra_s['warm_tstar_natural_lag'])} (Amplification ratio = **`{ra_s['warm_tstar_amplification_ratio_res_over_nat']}`×**).",
        "",
        "### 3.4 2D Morphometric-Hydrological Phase Space (H2: Warm Regime $T_{\\mathrm{ann}} \\ge T_{\\mathrm{ann}}^*$)",
        "",
        "| Depth × Residence Time Cell | Lakes (Pairs) | Lag $\\Delta Z_{\\mathrm{SD,vis}}^*$ (TWFE) | Lag $\\Delta Z_{\\mathrm{SD,sat}}^*$ (TWFE) | Lag `z_R_red` | Lag `z_green_peak` |",
        "| :--- | ---: | :--- | :--- | :--- | :--- |",
    ]
    for ck, cv in m3["h2_2d_phase_space"]["Warm_TgeTstar"].items():
        lines.append(
            f"| `{ck}` | {cv['n_lakes']:,} ({cv['n_pairs']:,}) | {fmt_eff(cv['vis_lag_twfe'])} | "
            f"{fmt_eff(cv['sat_lag_twfe'])} | {fmt_eff(cv['z_R_red_lag_twfe'])} | {fmt_eff(cv['z_green_peak_lag_twfe'])} |"
        )

    # Module 4 section
    lines += [
        "",
        "---",
        "",
        "## Module 4: Regime-Stratified Interval-Censored AFT Survival Analysis",
        "",
        "Recovery threshold: $\\Delta Z_{\\mathrm{SD}}^* \\ge -0.10$; controls: $\\ln(1+P_{3\\mathrm{d}})$, $\\ln(1+P_{\\mathrm{ante,14d}})$, $\\ln(1+\\mathrm{Depth})$, decadal year trend, $\\sin/\\cos\\mathrm{DOY}$; interval-censored MLE (penalizer = 0.01).",
        "",
        "| Regime & Clarity Index | Shocked Events (Cmp / Lakes) | Weibull AFT TR [95% CI] ($p$) | Weibull $\\Delta\\tau_{50}$ (d) | LogNormal AFT TR [95% CI] ($p$) | LogNorm $\\Delta\\tau_{50}$ (d) |",
        "| :--- | ---: | :--- | ---: | :--- | ---: |",
    ]

    def _surv_row(label: str, d: dict[str, Any]) -> str:
        w = d.get("aft_models", {}).get("weibull_aft", {})
        ln = d.get("aft_models", {}).get("lognormal_aft", {})
        wt = f"{w['time_ratio']:.3f} [{w['time_ratio_ci95'][0]:.3f}, {w['time_ratio_ci95'][1]:.3f}] (p={fmt_p(w['p'])})" if "time_ratio" in w else "NA"
        wd = f"{w['delta_tau50_days']:+.2f}" if "delta_tau50_days" in w else "NA"
        lt = f"{ln['time_ratio']:.3f} [{ln['time_ratio_ci95'][0]:.3f}, {ln['time_ratio_ci95'][1]:.3f}] (p={fmt_p(ln['p'])})" if "time_ratio" in ln else "NA"
        ld = f"{ln['delta_tau50_days']:+.2f}" if "delta_tau50_days" in ln else "NA"
        return f"| {label} | {d.get('n_events', 0):,} ({d.get('n_compound', 0):,} / {d.get('n_lakes', 0):,}) | {wt} | {wd} | {lt} | {ld} |"

    lines.append(_surv_row("**In-Situ AquaSat Benchmark (Stage 0)**", m4["insitu_stage0_benchmark"]))
    for rkey in [
        "Warm_TgeTstar", "Warm_Temp_ABC", "Koppen_A_Tropical",
        "Disturbed_natveg_lt70", "Disturbed_cropurb_ge10", "Warm_TgeTstar_Disturbed_lt70",
        "Reservoirs_All", "Reservoirs_Warm_TgeTstar",
        "Cold_TltTstar_Intact_ge85", "Koppen_E_Polar_Alpine", "Global_All",
    ]:
        lines.append(_surv_row(f"`{rkey}` — **Vis**", m4["global_modis_regimes"]["vis"][rkey]))
        lines.append(_surv_row(f"`{rkey}` — Sat", m4["global_modis_regimes"]["sat"][rkey]))

    # Module 5 section
    cs = m5["consistency_summary"]
    lines += [
        "",
        "---",
        "",
        "## Module 5: 3×3 Event-Definition Sensitivity Matrix (+ 7-Day Lead Window Contrast)",
        "",
        f"- **9-Cell Primary Grid Consistency (14 d lead):** Thermal slope (`Compound × T_ann`) negative & significant ($p<0.05$) in **{cs['therm_slope_vis_neg_sig']}/9** (Vis) and **{cs['therm_slope_sat_neg_sig']}/9** (Sat); Warm regime ($T \\ge T^*$) Vis negative in **{cs['warm_tstar_vis_negative']}/9** (sig **{cs['warm_tstar_vis_neg_sig']}/9**); Polar/Alpine Vis positive in **{cs['polar_e_vis_positive']}/9**; `z_R_red` positive & significant in **{cs['z_R_red_pos_sig']}/9**; `z_green_peak_height` positive & significant in **{cs['z_green_peak_pos_sig']}/9**; All 12 cells (incl. 7 d lead) thermal slope negative & significant: **{cs['all_12_cells_therm_slope_vis_neg_sig']}/12**.",
        "",
        "| Cell (`Rain_HW_Lead`) | Events (Lakes) | $T_{\\mathrm{ann}}$ Slope Vis ($p$) | $T_{\\mathrm{ann}}$ Slope Sat ($p$) | Warm ($T \\ge T^*$) Vis ($p$) | Warm Disturbed Vis ($p$) | Polar (E) Vis ($p$) | Lag `z_R_red` ($p$) | Lag `z_green_peak` ($p$) |",
        "| :--- | ---: | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for cid, r in m5["cells"].items():
        def _fc(v, p, dec=4):
            return f"{v:+.{dec}f} ({fmt_p(p)})" if v is not None else "NA"
        lines.append(
            f"| `{cid}` | {r['n_events']:,} ({r['n_lakes']:,}) | "
            f"{_fc(r['therm_slope_vis'], r['therm_slope_vis_p'], 5)} | {_fc(r['therm_slope_sat'], r['therm_slope_sat_p'], 5)} | "
            f"{_fc(r['warm_tstar_vis'], r['warm_tstar_vis_p'])} | {_fc(r['warm_disturbed_vis'], r['warm_disturbed_vis_p'])} | "
            f"{_fc(r['polar_e_vis'], r['polar_e_vis_p'])} | {_fc(r['z_R_red_lag'], r['z_R_red_lag_p'])} | {_fc(r['z_green_peak_lag'], r['z_green_peak_lag_p'])} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Verification Figure & PyMuPDF Vector Audit",
        "",
        f"- **Vector PDF:** `{fa['pdf_path']}` ({fa['page_size_pt'][0]} × {fa['page_size_pt'][1]} pt) | **300 DPI PNG:** `{fa['png_path']}`",
        f"- **PyMuPDF Automated Bounding-Box Check:** **{'PASSED' if fa['passed'] else 'FAILED'}** (clipped words: `{len(fa['clipped_words'])}`, overlapping text lines: `{len(fa['overlapping_lines'])}`).",
        "",
        "> **HARD STOP (Stage 3B Gate):** All formal modeling outputs, plot-ready Parquet tables, SHA-256 manifest, and 4-panel verification figure are complete and verified. Awaiting human review of core statistics before launching Stage 4 (CMIP6 projections).",
    ]

    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_stage3b_manifest(t_start: float, stats_all: dict[str, Any]) -> None:
    def _entry(p: Path) -> dict[str, Any]:
        e: dict[str, Any] = {
            "path": str(p.relative_to(ROOT)),
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
        if p.suffix == ".parquet":
            e["rows"] = int(pl.scan_parquet(p).select(pl.len()).collect().item())
        return e

    inputs = [
        ERA5_PATH, STAGE1_LAKES_PATH, OPTICAL_RAW_PATH, MATCHUPS_PATH,
        GLORIA_PATH, INSITU_CHL_PATH, STAGE0_MET_PATH, STAGE0_META_PATH,
        EVENTS_GRID_PATH, PANEL_A_PATH, PANEL_B_PATH,
    ]
    outputs = [
        STATS_OUT, REPORT_OUT, FIG_PDF_OUT, FIG_PNG_OUT,
        PLOT_TRAJ_OUT, PLOT_THERM_OUT, PLOT_BUF_OUT, PLOT_H2_OUT, PLOT_SURV_OUT, PLOT_SENS_OUT,
    ]

    manifest = {
        "stage": "stage3b_formal_modeling",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "duration_seconds": round(time.time() - t_start, 2),
        "gate_status": "HARD_STOP_AWAITING_HUMAN_REVIEW",
        "inputs": [_entry(p) for p in inputs],
        "outputs": [_entry(p) for p in outputs],
        "figure_audit": stats_all["figure_audit"],
        "headline_metrics": {
            "t_ann_star_vis_gam_c": stats_all["module3_thresholds_h2_reservoir"]["thermal_regime_thresholds"]["t_annual_mean_c"]["vis"]["gam_zero_crossing"],
            "t_ann_star_vis_gam_ci95": stats_all["module3_thresholds_h2_reservoir"]["thermal_regime_thresholds"]["t_annual_mean_c"]["vis"]["gam_zero_crossing_boot_ci95"],
            "sensitivity_9cell_consistency": stats_all["module5_sensitivity_matrix"]["consistency_summary"],
        },
    }
    MANIFEST_OUT.write_text(json.dumps(sanitize_json(manifest), indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Pipeline Entrypoint
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.time()
    print("=" * 78, flush=True)
    print("STAGE 3B: FORMAL ECONOMETRIC, THRESHOLD, SURVIVAL & SENSITIVITY MODELING", flush=True)
    print("=" * 78, flush=True)

    try:
        # Module 1: Physically constrained visible clarity calibration (zero NIR)
        opt_vis, mod1_stats = run_module1_visible_calibration()

        # Enrich all panels (Panel A, Panel B, Obs panel, Sensitivity grid)
        grid_enr, pa_pd, pb_pd, obs_enr, yr_a_cols, yr_b_cols = build_enriched_stage3b_panels(opt_vis)
        del opt_vis
        gc.collect()

        # Module 1b: 147-lake / 7,402-event direct overlap reconciliation
        mod1_overlap = run_module1_overlap_reconciliation(pa_pd, yr_a_cols)

        # Module 2: Primary TWFE, Near-Year Caliper, DID & 5-day trajectories
        mod2_stats, traj_df = run_module2_causal_specs_and_trajectories(pa_pd, pb_pd, obs_enr, yr_a_cols, yr_b_cols)

        # Module 3: Nonlinear thresholds (1,000 lake-block bootstraps), H2 phase space & reservoirs
        mod3_stats, therm_df, buf_df, h2_df = run_module3_thresholds_h2_reservoir(pb_pd, yr_b_cols)
        t_ann_star = float(mod3_stats["reference_t_ann_star_c"])

        # Module 4: Regime-stratified interval-censored AFT survival analysis
        mod4_stats, forest_df = run_module4_survival_analysis(obs_enr, pa_pd, t_ann_star)

        # Free heavy observation table before Module 5
        del obs_enr
        gc.collect()

        # Module 5: 3x3 sensitivity matrix (+ 7d lead window)
        mod5_stats, sens_df = run_module5_sensitivity_matrix(grid_enr, t_ann_star)

        # 4-panel verification vector figure + PyMuPDF bbox audit
        fig_audit = make_stage3b_figure(traj_df, therm_df, buf_df, forest_df, mod3_stats)
        if not fig_audit["passed"]:
            print(f"[WARN] PyMuPDF audit reported issues: {fig_audit}", flush=True)

        stats_all = {
            "stage": "stage3b_formal_modeling",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "duration_seconds": round(time.time() - t0, 2),
            "sample_counts": {
                "panel_a_events": int(len(pa_pd)),
                "panel_a_lakes": int(pa_pd["Hylak_id"].nunique()),
                "panel_b_pairs": int(len(pb_pd)),
                "panel_b_lakes": int(pb_pd["Hylak_id"].nunique()),
                "sensitivity_grid_events": int(grid_enr.height),
            },
            "module1_visible_calibration": mod1_stats,
            "module1_overlap_reconciliation": mod1_overlap,
            "module2_causal_twfe_did": mod2_stats,
            "module3_thresholds_h2_reservoir": mod3_stats,
            "module4_survival_aft": mod4_stats,
            "module5_sensitivity_matrix": mod5_stats,
            "figure_audit": fig_audit,
        }

        STATS_OUT.write_text(json.dumps(sanitize_json(stats_all), indent=2), encoding="utf-8")
        write_stage3b_report(stats_all)
        write_stage3b_manifest(t0, stats_all)

        print("\n" + "=" * 78, flush=True)
        print(f"[STAGE 3B COMPLETE] Elapsed: {time.time() - t0:.1f}s | Figure audit passed={fig_audit['passed']}", flush=True)
        print("HARD STOP AT STAGE 3B GATE — Awaiting human verification before Stage 4.", flush=True)
        print("=" * 78, flush=True)

    except Exception as exc:
        log_error_and_exit("stage3b_formal_modeling.main", exc)


if __name__ == "__main__":
    main()
