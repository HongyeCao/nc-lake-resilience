#!/usr/bin/env python3
"""
Shared utilities and deterministic enriched-panel cache for Stage R1
(peer-reviewed journal Peer-Review Rectification Suite).

Zero-Mock-Data Policy: 100% real local Parquet / GEE data; every cached table is
derived directly from Stage 1-4 processed Parquet artifacts via exact Stage 3B
calibration routines.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

ROOT = Path(".")
DATA_RAW = ROOT / "data_raw"
DATA_PROC = ROOT / "data_proc"
OUTPUTS = ROOT / "outputs"
OUT_R1 = OUTPUTS / "review_rectification"
CACHE_R1 = OUT_R1 / "cache"
MANIFESTS = ROOT / "manifests"

OUT_R1.mkdir(parents=True, exist_ok=True)
CACHE_R1.mkdir(parents=True, exist_ok=True)

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        )
        return out.decode().strip()
    except Exception:
        return None


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(sanitize_json(payload), f, indent=2, ensure_ascii=False)


def bh_fdr(pvals: list[float] | np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR adjusted q-values."""
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return np.array([], dtype=np.float64)
    q = np.full(m, np.nan, dtype=np.float64)
    valid = np.isfinite(p)
    pv = p[valid]
    mv = len(pv)
    if mv == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order]
    adj = ranked * mv / np.arange(1, mv + 1, dtype=np.float64)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    qv = np.empty(mv, dtype=np.float64)
    qv[order] = adj
    q[valid] = qv
    return q


def ols_cluster_se(
    y: np.ndarray,
    X: np.ndarray,
    clusters: np.ndarray,
    clusters2: np.ndarray | None = None,
    col_names: list[str] | None = None,
) -> dict[str, Any]:
    """
    Exact OLS with one-way (Liang-Zeger / CR1) or two-way (Cameron-Gelbach-Miller 2011)
    cluster-robust variance-covariance estimator.
    """
    y = np.asarray(y, dtype=np.float64)
    X = np.asarray(X, dtype=np.float64)
    n, k = X.shape
    if n <= k + 1:
        raise ValueError(f"Insufficient observations: n={n}, k={k}")

    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    def _meat_and_scale(cl: np.ndarray) -> tuple[np.ndarray, int]:
        cl_codes, _ = pd.factorize(cl, sort=False)
        G = int(cl_codes.max()) + 1
        # Aggregate score S_g = sum_{i in g} X_i * resid_i using bincount/add.at
        scores = X * resid[:, None]
        S = np.zeros((G, k), dtype=np.float64)
        np.add.at(S, cl_codes, scores)
        meat = S.T @ S
        scale = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
        return scale * meat, G

    meat1, G1 = _meat_and_scale(clusters)
    if clusters2 is None:
        V = XtX_inv @ meat1 @ XtX_inv
        df_t = max(G1 - 1, 1)
        G_info = {"G1": G1}
    else:
        meat2, G2 = _meat_and_scale(clusters2)
        c1_str = pd.Series(clusters).astype(str)
        c2_str = pd.Series(clusters2).astype(str)
        inter = (c1_str + "__" + c2_str).to_numpy()
        meat12, G12 = _meat_and_scale(inter)
        V_raw = XtX_inv @ (meat1 + meat2 - meat12) @ XtX_inv
        # CGM PSD eigenvalue floor if negative eigenvalues occur
        eigvals, eigvecs = np.linalg.eigh(V_raw)
        V = (eigvecs * np.maximum(eigvals, 1e-18)) @ eigvecs.T
        df_t = max(min(G1, G2) - 1, 1)
        G_info = {"G1": G1, "G2": G2, "G12": G12}

    se = np.sqrt(np.maximum(np.diag(V), 1e-18))
    t_stat = beta / se
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=df_t)
    t_crit = float(stats.t.ppf(0.975, df=df_t))
    ci_lo = beta - t_crit * se
    ci_hi = beta + t_crit * se

    names = col_names if col_names is not None else [f"x{i}" for i in range(k)]
    params = {}
    for i, nm in enumerate(names):
        params[nm] = {
            "coef": float(beta[i]),
            "se": float(se[i]),
            "t": float(t_stat[i]),
            "p": float(p_val[i]),
            "ci95": [float(ci_lo[i]), float(ci_hi[i])],
        }

    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - rss / max(tss, 1e-18)
    sigma2 = rss / max(n, 1)
    llf = -0.5 * n * (math.log(2.0 * math.pi * max(sigma2, 1e-18)) + 1.0)
    aic = 2.0 * (k + 1) - 2.0 * llf
    bic = math.log(max(n, 1)) * (k + 1) - 2.0 * llf

    return {
        "n": int(n),
        "k": int(k),
        "df_t": int(df_t),
        "r2": float(r2),
        "rss": rss,
        "llf": float(llf),
        "aic": float(aic),
        "bic": float(bic),
        "clusters": G_info,
        "params": params,
        "beta": beta,
        "V": V,
        "resid": resid,
    }


def within_lake_fe_ols_clustered(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    lake_col: str = "Hylak_id",
    cluster_col: str = "Hylak_id",
    cluster_col2: str | None = None,
) -> dict[str, Any]:
    """
    Within-lake fixed-effects OLS (exact Mundlak/Frisch-Waugh lake demeaning)
    with one-way or two-way cluster-robust SEs.
    """
    cols = [y_col, lake_col] + x_cols
    if cluster_col not in cols:
        cols.append(cluster_col)
    if cluster_col2 is not None and cluster_col2 not in cols:
        cols.append(cluster_col2)
    sub = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    # Drop singleton lakes
    vc = sub[lake_col].value_counts()
    keep = vc[vc >= 2].index
    sub = sub[sub[lake_col].isin(keep)].copy()
    n_lakes = int(sub[lake_col].nunique())

    # Demean y and X by lake
    grp = sub.groupby(lake_col)
    y_dm = (sub[y_col] - grp[y_col].transform("mean")).to_numpy(dtype=np.float64)
    X_dm = np.column_stack([
        (sub[c] - grp[c].transform("mean")).to_numpy(dtype=np.float64)
        for c in x_cols
    ])
    # Drop zero-variance demeaned columns if any
    keep_cols = [i for i in range(X_dm.shape[1]) if np.std(X_dm[:, i]) > 1e-12]
    X_use = X_dm[:, keep_cols]
    names_use = [x_cols[i] for i in keep_cols]

    cl1 = sub[cluster_col].to_numpy()
    cl2 = sub[cluster_col2].to_numpy() if cluster_col2 is not None else None
    res = ols_cluster_se(y_dm, X_use, cl1, clusters2=cl2, col_names=names_use)
    res["n_lakes"] = n_lakes
    return res


def ensure_stage3b_enriched_cache() -> dict[str, Path]:
    """
    Build (once) and cache exact Stage 3B visible-clarity enriched tables in
    outputs/review_rectification/cache/ so R1.2-R1.5 all operate on identical
    machine-verified panels without redundant 29.9M-row ERA5 scans.
    """
    paths = {
        "opt_vis": CACHE_R1 / "r1_opt_vis.parquet",
        "pa": CACHE_R1 / "r1_panel_a_enriched.parquet",
        "pb": CACHE_R1 / "r1_panel_b_enriched.parquet",
        "obs": CACHE_R1 / "r1_obs_enriched.parquet",
        "meta": CACHE_R1 / "r1_cache_meta.json",
    }
    if all(p.exists() for p in paths.values()):
        return paths

    print("[R1 Common] Building deterministic Stage 3B enriched panel cache (one-time)...", flush=True)
    t0 = time.time()
    import stage3b_formal_modeling as s3b

    opt_vis, mod1_stats = s3b.run_module1_visible_calibration()
    _grid_enr, pa_pd, pb_pd, obs_enr, yr_a_cols, yr_b_cols = s3b.build_enriched_stage3b_panels(opt_vis)

    # Attach HYBAS_L12 and spatial 5x5 deg cell id from stage1_global_lakes.parquet
    lakes_extra = pl.read_parquet(DATA_PROC / "stage1_global_lakes.parquet").select([
        "Hylak_id", "HYBAS_L12", "Pour_lat", "Pour_long"
    ]).to_pandas()
    lakes_extra["hybas_prefix4"] = (lakes_extra["HYBAS_L12"].fillna(0).astype(np.int64) // 10**6).astype(np.int64)

    for df in (pa_pd, pb_pd):
        df["grid5_lat"] = (np.floor(df["core_lat"].astype(float) / 5.0) * 5).astype(int)
        df["grid5_lon"] = (np.floor(df["core_lon"].astype(float) / 5.0) * 5).astype(int)
        df["spatial_cell_5deg"] = df["grid5_lat"].astype(str) + "_" + df["grid5_lon"].astype(str)

    pa_pd = pa_pd.merge(lakes_extra[["Hylak_id", "HYBAS_L12", "hybas_prefix4"]], on="Hylak_id", how="left")
    pb_pd = pb_pd.merge(lakes_extra[["Hylak_id", "HYBAS_L12", "hybas_prefix4"]], on="Hylak_id", how="left")

    opt_vis.write_parquet(paths["opt_vis"], compression="zstd")
    pl.from_pandas(pa_pd).write_parquet(paths["pa"], compression="zstd")
    pl.from_pandas(pb_pd).write_parquet(paths["pb"], compression="zstd")
    obs_enr.write_parquet(paths["obs"], compression="zstd")
    save_json(paths["meta"], {
        "yr_a_cols": yr_a_cols,
        "yr_b_cols": yr_b_cols,
        "n_pa": len(pa_pd),
        "n_pb": len(pb_pd),
        "n_obs": obs_enr.height,
        "n_opt_vis": opt_vis.height,
        "mod1_stats": mod1_stats,
        "elapsed_sec": round(time.time() - t0, 2),
    })

    del opt_vis, _grid_enr, pa_pd, pb_pd, obs_enr
    gc.collect()
    print(f"[R1 Common] Cache saved in {time.time() - t0:.1f}s.", flush=True)
    return paths
