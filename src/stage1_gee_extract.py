#!/usr/bin/env python3
"""
Stage 1 Step 2: GEE Batch Extraction of Global Lake Pure-Water Core Optical Clarity
(MODIS/061/MOD09A1, 2002-2024), Satellite-to-In-Situ Cross-Calibration (AquaSat + GLORIA),
and Daily Watershed Meteorology (ECMWF/ERA5_LAND/DAILY_AGGR, 2002-2024).

Strict Engineering Discipline:
  - Unified GEE project initialization: ee.Initialize(project=__import__('os').environ.get('EARTHENGINE_PROJECT', 'YOUR_GEE_PROJECT_ID'))
  - Strict -500 m inward-buffered pure-water core + JRC permanent water (occurrence >= 80)
    + MODIS StateQA & 500 m QA bitmasking + physical reflectance sanity bounds.
  - Per-batch Parquet checkpointing & fault-tolerant resume under data_proc/.
  - Zero mock data; fails fast after 3 retries and logs to manifests/error_log.json.

Outputs:
  - data_proc/stage1_global_optical_clarity.parquet
  - data_proc/stage1_calibration_matchups.parquet
  - data_proc/stage1_global_era5_daily.parquet
  - outputs/stage1_calibration_stats.json
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import sys
import time
import traceback
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import ee
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA_PROC = ROOT / "data_proc"
MANIFESTS_DIR = ROOT / "manifests"
OUTPUTS_DIR = ROOT / "outputs"
ERROR_LOG = MANIFESTS_DIR / "error_log.json"

GEE_PROJECT = "YOUR_GEE_PROJECT_ID"
START_YEAR = 2002
END_YEAR = 2024  # Inclusive -> 23 years (2002-2024)

STAGE1_LAKES_PATH = DATA_PROC / "stage1_global_lakes.parquet"
STAGE0_PANEL_PATH = DATA_PROC / "stage0_lake_met_clarity.parquet"
GLORIA_MATCHED_PATH = DATA_PROC / "stage1_gloria_insitu_hydrolakes.parquet"

MODIS_CKPT_DIR = DATA_PROC / "stage1_modis_checkpoints"
ERA5_CKPT_DIR = DATA_PROC / "stage1_era5_checkpoints"
MODIS_CKPT_DIR.mkdir(parents=True, exist_ok=True)
ERA5_CKPT_DIR.mkdir(parents=True, exist_ok=True)

OPTICAL_OUT = DATA_PROC / "stage1_global_optical_clarity.parquet"
MATCHUPS_OUT = DATA_PROC / "stage1_calibration_matchups.parquet"
ERA5_OUT = DATA_PROC / "stage1_global_era5_daily.parquet"
CALIB_STATS_OUT = OUTPUTS_DIR / "stage1_calibration_stats.json"


def log_error_and_exit(context: str, exc: BaseException) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "stage1_gee_extract",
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


def gee_retry(fn, context: str, max_attempts: int = 3) -> Any:
    last_exc: BaseException | None = None
    attempt = 0
    rate_limit_hits = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            is_429 = ("Too Many Requests" in msg) or ("429" in msg) or ("concurrency" in msg.lower())
            if is_429 and rate_limit_hits < 6:
                rate_limit_hits += 1
                wait_s = min(30.0, 2.5 * rate_limit_hits + (hash(context) % 10) * 0.25)
                print(f"[WARN] GEE {context} rate-limited ({rate_limit_hits}/6). Backing off {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                attempt -= 1  # Don't exhaust real-error retry budget on transient concurrency 429
                continue
            if attempt >= max_attempts:
                break
            wait_s = min(30, 2 ** attempt)
            print(f"[WARN] GEE {context} attempt {attempt}/{max_attempts} failed: {exc}. Retrying in {wait_s}s...", flush=True)
            time.sleep(wait_s)
    assert last_exc is not None
    raise RuntimeError(f"GEE {context} failed after {max_attempts} attempts: {last_exc}") from last_exc


def build_modis_lake_batches(
    lakes_df: pl.DataFrame,
    extra_gloria_rows: list[dict[str, Any]],
    batch_size: int = 120,
) -> list[tuple[str, int, list[dict[str, Any]]]]:
    """
    Create geographically compact batches split by hemisphere (NH vs SH) carrying
    pre-computed compact pure-water core GeoJSON polygons.
    Extra non-NA GLORIA validation lakes are placed in dedicated batch index 900+
    so main global lake batch indices remain 100% deterministic across resumes.
    """
    base = lakes_df.select(["Hylak_id", "hemisphere", "core_lon", "core_lat", "core_geojson"])
    batches: list[tuple[str, int, list[dict[str, Any]]]] = []
    for hemi in ["NH", "SH"]:
        sub = (
            base.filter(pl.col("hemisphere") == hemi)
            .with_columns(
                (pl.col("core_lon") / 5.0).floor().cast(pl.Int32).alias("_gx"),
                (pl.col("core_lat") / 5.0).floor().cast(pl.Int32).alias("_gy"),
            )
            .sort(["_gx", "_gy", "core_lon", "core_lat", "Hylak_id"])
        )
        rows = sub.select(["Hylak_id", "core_geojson"]).to_dicts()
        for b_idx, i in enumerate(range(0, len(rows), batch_size)):
            batches.append((hemi, b_idx, rows[i : i + batch_size]))

    if extra_gloria_rows:
        existing_ids = set(base["Hylak_id"].to_list())
        for hemi in ["NH", "SH"]:
            g_rows = [
                {"Hylak_id": r["Hylak_id"], "core_geojson": r["core_geojson"]}
                for r in extra_gloria_rows
                if r["hemisphere"] == hemi and r["Hylak_id"] not in existing_ids
            ]
            if g_rows:
                batches.append((hemi, 900, g_rows))
    return batches


def extract_modis_pure_water_cores(batches: list[tuple[str, int, list[dict[str, Any]]]]) -> pl.DataFrame:
    """
    Extract MODIS/061/MOD09A1 8-day pure-water core surface reflectance (Red, NIR, Blue, Green)
    and exact acquisition DayOfYear across 2002-2024 warm seasons (+ pre/post margins).
    Uses pre-computed `-500 m` inward-buffered pure-water core polygons directly for maximum GEE speed.
    NH: Apr 1 - Dec 15; SH: Jan 1 - Jun 15 & Oct 1 - Dec 31.
    """
    years = list(range(START_YEAR, END_YEAR + 1))
    tasks = [(hemi, b_idx, yr, batch_rows) for (hemi, b_idx, batch_rows) in batches for yr in years]
    n_done_init = sum(
        1 for (hemi, b_idx, yr, _) in tasks if (MODIS_CKPT_DIR / f"modis_{hemi}_b{b_idx:03d}_y{yr}.parquet").exists()
    )
    print(
        f"[INFO] MODIS/061/MOD09A1 pure-water core extraction: {len(tasks)} jobs "
        f"({n_done_init} already checkpointed, {len(tasks) - n_done_init} remaining)...",
        flush=True,
    )

    hl = ee.FeatureCollection("projects/sat-io/open-datasets/HydroLakes/lake_poly_v10")
    jrc_water = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gte(80)

    def _mask_mod09a1(img):
        qa = img.select("StateQA")
        clear = (
            qa.bitwiseAnd(3).eq(0)
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 10).eq(0))
            .And(qa.bitwiseAnd(1 << 12).eq(0))
            .And(qa.bitwiseAnd(1 << 15).eq(0))
        )
        hq = img.select("QA").bitwiseAnd(3).eq(0)
        refl = img.select(["sur_refl_b01", "sur_refl_b02", "sur_refl_b03", "sur_refl_b04"]).multiply(0.0001)
        phys = (
            refl.select("sur_refl_b01").gt(0.0).And(refl.select("sur_refl_b01").lt(0.40))
            .And(refl.select("sur_refl_b03").gt(0.0).And(refl.select("sur_refl_b03").lt(0.40)))
            .And(refl.select("sur_refl_b04").gt(0.0).And(refl.select("sur_refl_b04").lt(0.40)))
            .And(refl.select("sur_refl_b02").gte(0.0).And(refl.select("sur_refl_b02").lt(0.35)))
        )
        return refl.addBands(img.select("DayOfYear")).updateMask(clear.And(hq).And(jrc_water).And(phys))

    def _make_pure_core_fallback(f):
        g_simp = f.geometry().simplify(200)
        core = g_simp.buffer(-500, 200)
        area_m2 = core.area(200)
        c_pt = core.centroid(200)
        capped = ee.Geometry(
            ee.Algorithms.If(area_m2.gt(20e6), core.intersection(c_pt.buffer(3000, 200), 200), core)
        )
        final_geom = ee.Geometry(ee.Algorithms.If(capped.area(200).gt(200000), capped, core))
        return ee.Feature(final_geom, {"Hylak_id": f.get("Hylak_id")})

    schema = {
        "Hylak_id": pl.Int64,
        "comp_date": pl.Date,
        "obs_date": pl.Date,
        "year": pl.Int16,
        "doy_exact": pl.Int16,
        "R_red": pl.Float32,
        "R_nir": pl.Float32,
        "R_blue": pl.Float32,
        "R_green": pl.Float32,
    }

    def run_job(task: tuple[str, int, int, list[dict[str, Any]]]) -> Path:
        hemi, b_idx, yr, batch_rows = task
        ckpt = MODIS_CKPT_DIR / f"modis_{hemi}_b{b_idx:03d}_y{yr}.parquet"
        if ckpt.exists():
            return ckpt

        def _run() -> dict[str, Any]:
            pre_feats = []
            fallback_ids = []
            for r in batch_rows:
                gj = r.get("core_geojson")
                if gj:
                    pre_feats.append(ee.Feature(ee.Geometry(json.loads(gj)), {"Hylak_id": int(r["Hylak_id"])}))
                else:
                    fallback_ids.append(int(r["Hylak_id"]))

            if pre_feats and fallback_ids:
                cores = ee.FeatureCollection(pre_feats).merge(
                    hl.filter(ee.Filter.inList("Hylak_id", fallback_ids)).map(_make_pure_core_fallback)
                )
            elif pre_feats:
                cores = ee.FeatureCollection(pre_feats)
            else:
                cores = hl.filter(ee.Filter.inList("Hylak_id", fallback_ids)).map(_make_pure_core_fallback)

            base_ic = ee.ImageCollection("MODIS/061/MOD09A1")
            if hemi == "NH":
                ic = base_ic.filterDate(f"{yr}-04-01", f"{yr}-12-16").map(_mask_mod09a1)
            else:
                ic1 = base_ic.filterDate(f"{yr}-01-01", f"{yr}-06-16")
                ic2 = base_ic.filterDate(f"{yr}-10-01", f"{yr + 1}-01-01")
                ic = ic1.merge(ic2).map(_mask_mod09a1)

            stacked = ic.toBands()
            res = stacked.reduceRegions(collection=cores, reducer=ee.Reducer.median(), scale=500, tileScale=4)
            return res.select(res.first().propertyNames(), retainGeometry=False).getInfo()

        info = gee_retry(_run, f"modis_{hemi}_b{b_idx}_y{yr}")

        hids: list[int] = []
        comp_dates: list[date] = []
        obs_dates: list[date] = []
        yrs_out: list[int] = []
        doys_out: list[int] = []
        r_red: list[float] = []
        r_nir: list[float] = []
        r_blue: list[float] = []
        r_green: list[float] = []

        for feat in info.get("features", []):
            props = feat["properties"]
            hid_raw = props.get("Hylak_id")
            if hid_raw is None:
                continue
            hid = int(hid_raw)

            # Group properties by composite prefix (e.g., '2020_05_01_sur_refl_b01' or '1_2020_05_01_sur_refl_b01')
            comp_map: dict[str, dict[str, float | None]] = {}
            for k, v in props.items():
                if k == "Hylak_id" or v is None:
                    continue
                for suffix, bkey in (
                    ("_sur_refl_b01", "b01"),
                    ("_sur_refl_b02", "b02"),
                    ("_sur_refl_b03", "b03"),
                    ("_sur_refl_b04", "b04"),
                    ("_DayOfYear", "doy"),
                ):
                    if k.endswith(suffix):
                        prefix = k[: -len(suffix)]
                        comp_map.setdefault(prefix, {})[bkey] = float(v)
                        break

            for prefix, vals in comp_map.items():
                if not ("b01" in vals and "b02" in vals and "b03" in vals and "b04" in vals):
                    continue
                # Extract YYYY_MM_DD from end of prefix (merge() may prepend '1_' or '2_')
                parts_p = prefix.split("_")
                if len(parts_p) < 3:
                    continue
                try:
                    c_yr, c_mo, c_dy = int(parts_p[-3]), int(parts_p[-2]), int(parts_p[-1])
                    c_date = date(c_yr, c_mo, c_dy)
                except ValueError:
                    continue

                # Reconstruct exact acquisition date from median DayOfYear
                doy_v = vals.get("doy")
                if doy_v is not None and 1 <= round(doy_v) <= 366:
                    doy_int = int(round(doy_v))
                    cand_date = date(c_yr, 1, 1) + timedelta(days=doy_int - 1)
                    # Handle late-December composites wrapping into Jan of next year
                    diff_days = (cand_date - c_date).days
                    if diff_days < -350:
                        cand_date = date(c_yr + 1, 1, 1) + timedelta(days=doy_int - 1)
                    elif diff_days > 350:
                        cand_date = date(c_yr - 1, 1, 1) + timedelta(days=doy_int - 1)
                    # Guard within composite window [-1, +8] days
                    if -1 <= (cand_date - c_date).days <= 8:
                        o_date = cand_date
                    else:
                        o_date = c_date + timedelta(days=3)
                else:
                    o_date = c_date + timedelta(days=3)
                    doy_int = o_date.timetuple().tm_yday

                hids.append(hid)
                comp_dates.append(c_date)
                obs_dates.append(o_date)
                yrs_out.append(o_date.year)
                doys_out.append(doy_int)
                r_red.append(float(vals["b01"]))
                r_nir.append(float(vals["b02"]))
                r_blue.append(float(vals["b03"]))
                r_green.append(float(vals["b04"]))

        df_chunk = pl.DataFrame(
            {
                "Hylak_id": hids,
                "comp_date": comp_dates,
                "obs_date": obs_dates,
                "year": yrs_out,
                "doy_exact": doys_out,
                "R_red": r_red,
                "R_nir": r_nir,
                "R_blue": r_blue,
                "R_green": r_green,
            },
            schema=schema,
        )
        df_chunk.write_parquet(ckpt, compression="zstd")
        return ckpt

    t0 = time.time()
    ckpt_paths: list[Path] = []
    # Run pending jobs with 2 concurrent GEE workers (strictly respects Restricted Mode concurrency)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for i, p in enumerate(pool.map(run_job, tasks), start=1):
            ckpt_paths.append(p)
            if i % 15 == 0 or i == len(tasks):
                elapsed = time.time() - t0
                rate = i / max(elapsed, 0.1)
                eta = (len(tasks) - i) / max(rate, 1e-6)
                print(
                    f"  -> MODIS progress: {i}/{len(tasks)} jobs ({elapsed:.1f}s elapsed, ETA ~{eta / 60:.1f} min)",
                    flush=True,
                )

    print("[INFO] Merging MODIS checkpoints and computing dual-channel optical proxies...", flush=True)
    # Lazy scan & compute dual-channel optical proxies cleanly
    eps = 1e-4
    opt_df = (
        pl.scan_parquet(str(MODIS_CKPT_DIR / "modis_*.parquet"))
        .filter(
            (pl.col("R_red") > 0.0005)
            & (pl.col("R_blue") > 0.0005)
            & (pl.col("R_green") > 0.0005)
            & (pl.col("R_nir") >= 0.0)
        )
        .with_columns(
            pl.col("obs_date").dt.month().cast(pl.Int8).alias("month"),
            # Inorganic sediment / turbidity optical proxies
            (pl.col("R_red") / pl.col("R_blue")).cast(pl.Float32).alias("red_blue_ratio"),
            (pl.col("R_red") / pl.col("R_green")).cast(pl.Float32).alias("red_green_ratio"),
            # Chlorophyll / algal bloom optical proxies
            (pl.col("R_green") / pl.col("R_red")).cast(pl.Float32).alias("green_red_ratio"),
            ((pl.col("R_nir") + eps) / (pl.col("R_red") + eps)).cast(pl.Float32).alias("nir_red_ratio"),
            ((pl.col("R_nir") - pl.col("R_red")) / (pl.col("R_nir") + pl.col("R_red") + eps))
            .cast(pl.Float32)
            .alias("nd_nir_red"),
            ((pl.col("R_green") - pl.col("R_red")) / (pl.col("R_green") + pl.col("R_red") + eps))
            .cast(pl.Float32)
            .alias("nd_green_red"),
            (pl.col("R_green") - 0.5 * (pl.col("R_blue") + pl.col("R_red")))
            .cast(pl.Float32)
            .alias("green_peak_height"),
        )
        .unique(subset=["Hylak_id", "comp_date"])
        .sort(["Hylak_id", "obs_date"])
        .collect()
    )
    print(
        f"[OK] Merged MODIS optical table: {opt_df.height:,} pure-water observations across "
        f"{opt_df['Hylak_id'].n_unique():,} lakes.",
        flush=True,
    )
    return opt_df


def build_optical_feature_matrix(df: pd.DataFrame) -> np.ndarray:
    """
    Physically grounded, smooth optical feature design matrix (log reflectances, band ratios,
    and quadratic interactions) for regularized Ridge retrieval of ln(Z_SD).
    """
    eps = 1e-4
    r_r = np.clip(df["R_red"].to_numpy(dtype=np.float64), 5e-4, 0.4)
    r_n = np.clip(df["R_nir"].to_numpy(dtype=np.float64), 0.0, 0.35)
    r_b = np.clip(df["R_blue"].to_numpy(dtype=np.float64), 5e-4, 0.4)
    r_g = np.clip(df["R_green"].to_numpy(dtype=np.float64), 5e-4, 0.4)

    lr = np.log(r_r)
    ln_ = np.log(r_n + eps)
    lb = np.log(r_b)
    lg = np.log(r_g)
    l_rb = lr - lb
    l_rg = lr - lg
    l_nr = ln_ - lr
    l_gb = lg - lb
    nd_gr = (r_g - r_r) / (r_g + r_r + eps)
    nd_nr = (r_n - r_r) / (r_n + r_r + eps)
    gph = r_g - 0.5 * (r_b + r_r)
    # Hue-angle proxy (chromaticity x, y from R, G, B)
    s_rgb = r_r + r_g + r_b + eps
    chr_r = r_r / s_rgb
    chr_g = r_g / s_rgb
    chr_b = r_b / s_rgb

    base = np.column_stack([
        lr, ln_, lb, lg, l_rb, l_rg, l_nr, l_gb, nd_gr, nd_nr, gph, chr_r, chr_g, chr_b,
        lr ** 2, lb ** 2, lg ** 2, l_rb ** 2, l_rg ** 2, nd_gr ** 2,
        lr * l_rb, lg * l_rg, lr * nd_nr, chr_r * chr_g,
    ])
    return base


def fit_ridge_standardized(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    Xs = (X_tr - mu) / sd
    y_mu = float(y_tr.mean())
    yc = y_tr - y_mu
    A = Xs.T @ Xs + alpha * np.eye(Xs.shape[1])
    w = np.linalg.solve(A, Xs.T @ yc)
    return mu, sd, y_mu, w


def predict_ridge(X: np.ndarray, params: tuple[np.ndarray, np.ndarray, float, np.ndarray]) -> np.ndarray:
    mu, sd, y_mu, w = params
    return y_mu + ((X - mu) / sd) @ w


def eval_metrics(y_true_log: np.ndarray, y_pred_log: np.ndarray, hylak_ids: np.ndarray | None = None) -> dict[str, Any]:
    y_true = np.exp(y_true_log)
    y_pred = np.exp(y_pred_log)

    ss_res = float(np.sum((y_true_log - y_pred_log) ** 2))
    ss_tot = float(np.sum((y_true_log - y_true_log.mean()) ** 2))
    r2_log = 1.0 - ss_res / max(ss_tot, 1e-12)
    rmse_log = float(np.sqrt(np.mean((y_true_log - y_pred_log) ** 2)))
    mae_log = float(np.mean(np.abs(y_true_log - y_pred_log)))
    bias_log = float(np.mean(y_pred_log - y_true_log))

    ss_res_m = float(np.sum((y_true - y_pred) ** 2))
    ss_tot_m = float(np.sum((y_true - y_true.mean()) ** 2))
    r2_m = 1.0 - ss_res_m / max(ss_tot_m, 1e-12)
    rmse_m = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    bias_m = float(np.mean(y_pred - y_true))

    rho, p_rho = stats.spearmanr(y_true, y_pred)
    r_log, _ = stats.pearsonr(y_true_log, y_pred_log)

    out: dict[str, Any] = {
        "n_pairs": int(len(y_true)),
        "r2_log_zsd": round(r2_log, 4),
        "pearson_r_log_zsd": round(float(r_log), 4),
        "rmse_log_zsd": round(rmse_log, 4),
        "mae_log_zsd": round(mae_log, 4),
        "bias_log_zsd": round(bias_log, 4),
        "r2_linear_m": round(r2_m, 4),
        "rmse_linear_m": round(rmse_m, 4),
        "bias_linear_m": round(bias_m, 4),
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(p_rho),
    }

    if hylak_ids is not None:
        out["n_lakes"] = int(len(np.unique(hylak_ids)))
        # Compute within-lake temporal anomaly correlation for lakes with >= 10 matchups
        tmp = pd.DataFrame({"hid": hylak_ids, "yt": y_true_log, "yp": y_pred_log})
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

            # Lake-mean cross-sectional correlation
            lm = tmp.groupby("hid")[["yt", "yp"]].mean()
            rho_b, _ = stats.spearmanr(lm["yt"], lm["yp"])
            out["between_lake_mean_spearman_rho"] = round(float(rho_b), 4)

    return out


def calibrate_optical_clarity(opt_df: pl.DataFrame) -> tuple[pl.DataFrame, dict[str, Any]]:
    """
    Cross-calibrate MODIS pure-water reflectance to Secchi depth (Z_SD,sat) against
    Stage 0 AquaSat in-situ Z_SD (5-fold lake-grouped CV) and validate independently
    against non-North-American GLORIA in-situ Z_SD.
    """
    print("[INFO] Running satellite-to-in-situ optical clarity cross-calibration...", flush=True)

    # 1. Load AquaSat in-situ Secchi observations (2002-2018 overlap)
    aq = (
        pl.scan_parquet(STAGE0_PANEL_PATH)
        .filter(pl.col("secchi_m").is_not_null() & (pl.col("year") >= START_YEAR))
        .select(["Hylak_id", pl.col("date").alias("insitu_date"), "secchi_m"])
        .collect()
    )
    aq_ids = set(aq["Hylak_id"].unique().to_list())
    opt_aq = opt_df.filter(pl.col("Hylak_id").is_in(list(aq_ids)))

    # Match within +/- 2 days using exact MODIS DayOfYear obs_date
    # As-of join forward & backward or exact join on day offsets -2..+2
    def match_sat_insitu(sat_df: pl.DataFrame, ins_df: pl.DataFrame, max_day_diff: int) -> pd.DataFrame:
        sat_pd = sat_df.select(["Hylak_id", "obs_date", "R_red", "R_nir", "R_blue", "R_green", "red_blue_ratio", "green_red_ratio", "nir_red_ratio"]).to_pandas()
        ins_pd = ins_df.to_pandas()
        sat_pd["obs_date"] = pd.to_datetime(sat_pd["obs_date"])
        ins_pd["insitu_date"] = pd.to_datetime(ins_pd["insitu_date"])
        sat_pd = sat_pd.sort_values("obs_date")
        ins_pd = ins_pd.sort_values("insitu_date")
        m = pd.merge_asof(
            ins_pd,
            sat_pd,
            left_on="insitu_date",
            right_on="obs_date",
            by="Hylak_id",
            tolerance=pd.Timedelta(days=max_day_diff),
            direction="nearest",
        )
        m = m.dropna(subset=["R_red", "secchi_m"]).copy()
        m["day_diff"] = (m["obs_date"] - m["insitu_date"]).dt.days.abs()
        return m

    aq_match = match_sat_insitu(opt_aq, aq, max_day_diff=2)
    print(
        f"[INFO] AquaSat +/-2 d matchups: {len(aq_match):,} pairs across {aq_match['Hylak_id'].nunique()} lakes "
        f"(same-day: {(aq_match['day_diff'] == 0).sum():,})",
        flush=True,
    )
    if len(aq_match) < 200:
        raise RuntimeError(f"Insufficient AquaSat-MODIS matchups for calibration: {len(aq_match)}")

    X_aq = build_optical_feature_matrix(aq_match)
    y_aq_log = np.log(aq_match["secchi_m"].to_numpy(dtype=np.float64))
    lakes_aq = aq_match["Hylak_id"].to_numpy()

    # Deterministic 5-fold GroupKFold by Hylak_id
    uniq_lakes = np.sort(np.unique(lakes_aq))
    fold_map = {lid: int((lid * 2654435761) % 5) for lid in uniq_lakes}
    folds = np.array([fold_map[lid] for lid in lakes_aq])

    best_alpha = 10.0
    best_rmse = 1e9
    best_oof_pred = np.zeros_like(y_aq_log)

    for alpha in [0.5, 2.0, 5.0, 15.0, 50.0, 150.0, 500.0]:
        oof = np.zeros_like(y_aq_log)
        for k in range(5):
            tr = folds != k
            va = folds == k
            params = fit_ridge_standardized(X_aq[tr], y_aq_log[tr], alpha)
            oof[va] = predict_ridge(X_aq[va], params)
        rmse = float(np.sqrt(np.mean((y_aq_log - oof) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_alpha = alpha
            best_oof_pred = oof.copy()

    cv_metrics = eval_metrics(y_aq_log, best_oof_pred, lakes_aq)
    same_day_mask = aq_match["day_diff"].to_numpy() == 0
    cv_same_day = eval_metrics(y_aq_log[same_day_mask], best_oof_pred[same_day_mask], lakes_aq[same_day_mask]) if same_day_mask.sum() >= 30 else {}

    # Fit final model on all AquaSat matchups with CV-selected alpha
    final_params = fit_ridge_standardized(X_aq, y_aq_log, best_alpha)

    # 2. Independent cross-continental validation on GLORIA non-North-American lakes
    gloria_val_metrics: dict[str, Any] = {"status": "not_available"}
    gloria_match_save = pd.DataFrame()
    if GLORIA_MATCHED_PATH.exists():
        gl = (
            pl.read_parquet(GLORIA_MATCHED_PATH)
            .filter(pl.col("is_non_north_america") & (pl.col("Lake_area") >= 2.0))
            .group_by(["Hylak_id", "date", "hl_continent", "Country"])
            .agg(pl.col("secchi_m").median().alias("secchi_m"))
            .rename({"date": "insitu_date"})
        )
        gl_ids = set(gl["Hylak_id"].unique().to_list())
        opt_gl = opt_df.filter(pl.col("Hylak_id").is_in(list(gl_ids)))
        gl_match = match_sat_insitu(opt_gl, gl, max_day_diff=4)
        if len(gl_match) >= 15:
            X_gl = build_optical_feature_matrix(gl_match)
            y_gl_log = np.log(gl_match["secchi_m"].to_numpy(dtype=np.float64))
            y_gl_pred_log = predict_ridge(X_gl, final_params)
            gloria_val_metrics = eval_metrics(y_gl_log, y_gl_pred_log, gl_match["Hylak_id"].to_numpy())
            gloria_val_metrics["continents"] = gl_match["hl_continent"].value_counts().to_dict()
            gloria_val_metrics["countries"] = gl_match["Country"].value_counts().head(10).to_dict()
            gl_match["zsd_sat_m"] = np.clip(np.exp(y_gl_pred_log), 0.08, 35.0)
            gl_match["dataset"] = "GLORIA_non_NA"
            gloria_match_save = gl_match[["Hylak_id", "insitu_date", "obs_date", "day_diff", "secchi_m", "zsd_sat_m", "dataset", "hl_continent"]].copy()
        else:
            gloria_val_metrics = {"status": "too_few_matchups", "n_pairs": int(len(gl_match))}

    # Save calibration matchups table for Step 4 figure
    aq_match_save = aq_match[["Hylak_id", "insitu_date", "obs_date", "day_diff", "secchi_m"]].copy()
    aq_match_save["zsd_sat_m"] = np.clip(np.exp(best_oof_pred), 0.08, 35.0)
    aq_match_save["dataset"] = "AquaSat_OOF_CV"
    aq_match_save["hl_continent"] = "North America"
    all_match = pd.concat([aq_match_save, gloria_match_save], ignore_index=True) if len(gloria_match_save) > 0 else aq_match_save
    pl.from_pandas(all_match).write_parquet(MATCHUPS_OUT, compression="zstd")

    # 3. Apply calibrated model to ALL global MODIS pure-water observations (chunked for low RAM)
    print(f"[INFO] Predicting calibrated Z_SD,sat for {opt_df.height:,} global pure-water observations...", flush=True)
    n_tot = opt_df.height
    zsd_pred_all = np.empty(n_tot, dtype=np.float32)
    chunk_sz = 250_000
    for i0 in range(0, n_tot, chunk_sz):
        i1 = min(n_tot, i0 + chunk_sz)
        sub_pd = opt_df.slice(i0, i1 - i0).select(["R_red", "R_nir", "R_blue", "R_green"]).to_pandas()
        X_ch = build_optical_feature_matrix(sub_pd)
        log_z = predict_ridge(X_ch, final_params)
        zsd_pred_all[i0:i1] = np.clip(np.exp(log_z), 0.08, 35.0).astype(np.float32)

    opt_cal = opt_df.with_columns(pl.Series("zsd_sat_m", zsd_pred_all, dtype=pl.Float32))

    # Compute deseasonalized lake-month clarity anomaly & dual-channel optical anomalies
    # (lake-month baseline, fallback to lake mean if month has < 5 obs)
    lk_mean = opt_cal.group_by("Hylak_id").agg(
        pl.col("zsd_sat_m").mean().alias("_mu_z_all"),
        pl.col("R_red").mean().alias("_mu_red_all"),
        pl.col("green_red_ratio").mean().alias("_mu_gr_all"),
        pl.col("nir_red_ratio").mean().alias("_mu_nr_all"),
    )
    lm_mean = opt_cal.group_by(["Hylak_id", "month"]).agg(
        pl.col("zsd_sat_m").mean().alias("_mu_z_mo"),
        pl.col("R_red").mean().alias("_mu_red_mo"),
        pl.col("green_red_ratio").mean().alias("_mu_gr_mo"),
        pl.col("nir_red_ratio").mean().alias("_mu_nr_mo"),
        pl.len().alias("_n_mo"),
    )

    opt_cal = (
        opt_cal.join(lm_mean, on=["Hylak_id", "month"], how="left")
        .join(lk_mean, on="Hylak_id", how="left")
        .with_columns(
            pl.when(pl.col("_n_mo") >= 5).then(pl.col("_mu_z_mo")).otherwise(pl.col("_mu_z_all")).cast(pl.Float32).alias("mu_zsd_sat_mo"),
            pl.when(pl.col("_n_mo") >= 5).then(pl.col("_mu_red_mo")).otherwise(pl.col("_mu_red_all")).cast(pl.Float32).alias("_mu_red"),
            pl.when(pl.col("_n_mo") >= 5).then(pl.col("_mu_gr_mo")).otherwise(pl.col("_mu_gr_all")).cast(pl.Float32).alias("_mu_gr"),
            pl.when(pl.col("_n_mo") >= 5).then(pl.col("_mu_nr_mo")).otherwise(pl.col("_mu_nr_all")).cast(pl.Float32).alias("_mu_nr"),
        )
        .with_columns(
            ((pl.col("zsd_sat_m") - pl.col("mu_zsd_sat_mo")) / pl.col("mu_zsd_sat_mo")).cast(pl.Float32).alias("delta_zsd_sat_star"),
            (pl.col("zsd_sat_m") / pl.col("mu_zsd_sat_mo")).log().cast(pl.Float32).alias("log_zsd_sat_anom"),
            (pl.col("R_red") / pl.col("_mu_red")).log().cast(pl.Float32).alias("log_sediment_red_anom"),
            (pl.col("green_red_ratio") / pl.col("_mu_gr")).log().cast(pl.Float32).alias("log_algal_gr_anom"),
            (pl.col("nir_red_ratio") / pl.col("_mu_nr")).log().cast(pl.Float32).alias("log_algal_nr_anom"),
        )
        .drop(["_mu_z_all", "_mu_red_all", "_mu_gr_all", "_mu_nr_all", "_mu_z_mo", "_mu_red_mo", "_mu_gr_mo", "_mu_nr_mo", "_n_mo", "_mu_red", "_mu_gr", "_mu_nr"])
        .sort(["Hylak_id", "obs_date"])
    )

    calib_summary = {
        "model_type": "Regularized Ridge Regression on MODIS B1-B4 log-reflectances, band ratios & chromaticity (5-fold lake-grouped CV)",
        "selected_ridge_alpha": best_alpha,
        "aquasat_5fold_lake_grouped_cv_pm2d": cv_metrics,
        "aquasat_5fold_cv_same_day": cv_same_day,
        "gloria_non_north_america_independent_validation_pm4d": gloria_val_metrics,
        "global_optical_table": {
            "total_obs": int(opt_cal.height),
            "unique_lakes": int(opt_cal["Hylak_id"].n_unique()),
            "median_obs_per_lake": float(opt_cal.group_by("Hylak_id").agg(pl.len().alias("n"))["n"].median()),
            "zsd_sat_m_quantiles": {
                f"p{q:02d}": round(float(opt_cal["zsd_sat_m"].quantile(q / 100.0)), 3)
                for q in [5, 25, 50, 75, 95]
            },
        },
    }
    print(
        f"[OK] Calibration CV (AquaSat +/-2 d): n={cv_metrics['n_pairs']:,} pairs ({cv_metrics['n_lakes']} lakes), "
        f"R2(log)={cv_metrics['r2_log_zsd']}, RMSE(log)={cv_metrics['rmse_log_zsd']}, "
        f"Spearman rho={cv_metrics['spearman_rho']}, within-lake rho={cv_metrics.get('within_lake_anom_spearman_rho')}",
        flush=True,
    )
    print(f"[OK] Cross-continental GLORIA validation: {json.dumps(gloria_val_metrics)}", flush=True)
    return opt_cal, calib_summary


def extract_era5_land_global_daily(lakes_df: pl.DataFrame) -> dict[str, Any]:
    """
    Extract daily Tmax (degC) and total Precipitation (mm) from ECMWF/ERA5_LAND/DAILY_AGGR
    across full years 2002-2024 (8,401 days/lake) for all selected global lakes.
    Groups lakes into tight 10-degree geographic batches of 300 lakes x 1 full year
    with tileScale=4 (~8s/job, zero memory limit issues). Checkpointed per (batch, year).
    """
    sorted_df = lakes_df.select(["Hylak_id", "core_lon", "core_lat"]).with_columns(
        (pl.col("core_lon") / 10.0).floor().cast(pl.Int32).alias("_gx"),
        (pl.col("core_lat") / 10.0).floor().cast(pl.Int32).alias("_gy"),
    ).sort(["_gx", "_gy", "core_lon", "core_lat", "Hylak_id"])

    rows = sorted_df.select(["Hylak_id", "core_lon", "core_lat"]).to_dicts()
    batch_size = 300
    lake_batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    years = list(range(START_YEAR, END_YEAR + 1))
    tasks = [(b_idx, yr, batch) for b_idx, batch in enumerate(lake_batches) for yr in years]

    n_done_init = sum(
        1 for (b_idx, yr, _) in tasks if (ERA5_CKPT_DIR / f"era5_b{b_idx:03d}_y{yr}.parquet").exists()
    )
    print(
        f"[INFO] ERA5-Land daily extraction ({START_YEAR}-{END_YEAR}, full-year 300-lake batches): "
        f"{len(rows):,} lakes x {len(years)} years = {len(tasks)} jobs "
        f"({n_done_init} checkpointed, {len(tasks) - n_done_init} remaining)...",
        flush=True,
    )

    def run_job(task: tuple[int, int, list[dict[str, Any]]]) -> Path:
        b_idx, yr, batch = task
        ckpt = ERA5_CKPT_DIR / f"era5_b{b_idx:03d}_y{yr}.parquet"
        if ckpt.exists():
            return ckpt

        start_str = f"{yr}-01-01"
        end_str = f"{yr + 1}-01-01"

        def _run() -> dict[str, Any]:
            feats = [
                ee.Feature(
                    ee.Geometry.Point([r["core_lon"], r["core_lat"]]).buffer(8000),
                    {"Hylak_id": int(r["Hylak_id"])},
                )
                for r in batch
            ]
            fc = ee.FeatureCollection(feats)
            ic = (
                ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
                .filterDate(start_str, end_str)
                .select(["temperature_2m_max", "total_precipitation_sum"])
            )
            stacked = ic.toBands()
            res = stacked.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=11132, tileScale=4)
            return res.select(res.first().propertyNames(), retainGeometry=False).getInfo()

        info = gee_retry(_run, f"era5_b{b_idx}_y{yr}")

        hids: list[int] = []
        dates_str: list[str] = []
        tmax_vals: list[float | None] = []
        precip_vals: list[float | None] = []

        for feat in info.get("features", []):
            props = feat["properties"]
            hid = int(props["Hylak_id"])
            day_map: dict[str, list[float | None]] = {}
            for k, v in props.items():
                if k.endswith("_temperature_2m_max"):
                    ds = k[:8]
                    e = day_map.setdefault(ds, [None, None])
                    e[0] = (float(v) - 273.15) if v is not None else None
                elif k.endswith("_total_precipitation_sum"):
                    ds = k[:8]
                    e = day_map.setdefault(ds, [None, None])
                    e[1] = max(0.0, float(v) * 1000.0) if v is not None else None

            for ds, (tm, pr) in sorted(day_map.items()):
                hids.append(hid)
                dates_str.append(f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}")
                tmax_vals.append(tm)
                precip_vals.append(pr)

        df_part = pl.DataFrame(
            {
                "Hylak_id": pl.Series(hids, dtype=pl.Int64),
                "date": pl.Series(dates_str, dtype=pl.Utf8).str.to_date("%Y-%m-%d"),
                "tmax_c": pl.Series(tmax_vals, dtype=pl.Float32),
                "precip_mm": pl.Series(precip_vals, dtype=pl.Float32),
            }
        )
        df_part.write_parquet(ckpt, compression="zstd")
        return ckpt

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for i, _ in enumerate(pool.map(run_job, tasks), start=1):
            if i % 15 == 0 or i == len(tasks):
                elapsed = time.time() - t0
                rate = i / max(elapsed, 0.1)
                eta = (len(tasks) - i) / max(rate, 1e-6)
                print(
                    f"  -> ERA5-Land progress: {i}/{len(tasks)} jobs ({elapsed:.1f}s elapsed, ETA ~{eta / 60:.1f} min)",
                    flush=True,
                )

    print("[INFO] Merging ERA5-Land checkpoints and auditing zero-missing daily coverage...", flush=True)
    # Out-of-core lazy aggregation to check completeness per lake
    expected_days = (date(END_YEAR, 12, 31) - date(START_YEAR, 1, 1)).days + 1
    cov = (
        pl.scan_parquet(str(ERA5_CKPT_DIR / "era5_*.parquet"))
        .group_by("Hylak_id")
        .agg(
            pl.len().alias("n_days"),
            pl.col("tmax_c").is_not_null().sum().alias("n_valid_tmax"),
            pl.col("precip_mm").is_not_null().sum().alias("n_valid_precip"),
        )
        .collect()
    )
    complete_ids = cov.filter(
        (pl.col("n_days") == expected_days)
        & (pl.col("n_valid_tmax") == expected_days)
        & (pl.col("n_valid_precip") == expected_days)
    )["Hylak_id"].to_list()
    incomplete_lakes = int(cov.height - len(complete_ids))
    print(
        f"[INFO] ERA5-Land coverage audit: {len(complete_ids):,}/{cov.height:,} lakes have 100% zero-missing "
        f"coverage ({expected_days} days each; {incomplete_lakes} incomplete/off-land-mask lakes excluded).",
        flush=True,
    )

    # Stream-sink merged zero-missing ERA5-Land Parquet sorted by Hylak_id, date
    # Do in chunks by Hylak_id partition to keep RAM < 4 GB
    complete_set = set(complete_ids)
    # Use DuckDB to sort and write cleanly out-of-core!
    import duckdb
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB';")
    con.execute("SET threads=4;")
    con.register("valid_lakes", pl.DataFrame({"Hylak_id": complete_ids}).to_arrow())
    con.execute(
        f"""
        COPY (
            SELECT e.Hylak_id, e.date, e.tmax_c, e.precip_mm
            FROM read_parquet('{(ERA5_CKPT_DIR / "era5_*.parquet").as_posix()}') e
            INNER JOIN valid_lakes v ON e.Hylak_id = v.Hylak_id
            ORDER BY e.Hylak_id, e.date
        ) TO '{ERA5_OUT.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    n_rows_era5 = int(con.execute(f"SELECT COUNT(*) FROM read_parquet('{ERA5_OUT.as_posix()}')").fetchone()[0])
    n_nulls_era5 = int(
        con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{ERA5_OUT.as_posix()}') WHERE tmax_c IS NULL OR precip_mm IS NULL"
        ).fetchone()[0]
    )
    con.close()

    if n_nulls_era5 != 0:
        raise RuntimeError(f"ERA5-Land zero-missing check failed: found {n_nulls_era5} null values!")

    print(
        f"[OK] Wrote {ERA5_OUT} ({n_rows_era5:,} rows, {ERA5_OUT.stat().st_size / 1e6:.1f} MB, 0 nulls).",
        flush=True,
    )
    return {
        "expected_days_per_lake": expected_days,
        "date_range": f"{START_YEAR}-01-01 to {END_YEAR}-12-31",
        "lakes_queried": int(cov.height),
        "lakes_100pct_complete": len(complete_ids),
        "lakes_excluded_incomplete": incomplete_lakes,
        "total_rows": n_rows_era5,
        "null_cells": n_nulls_era5,
        "complete_hylak_ids": complete_ids,
    }


def main() -> None:
    t0 = time.time()
    print("=== Stage 1 Step 2: Global MODIS Pure-Water Core Extraction, Cross-Calibration & ERA5-Land Daily ===", flush=True)
    ee.Initialize(project=GEE_PROJECT)

    if not STAGE1_LAKES_PATH.exists():
        raise FileNotFoundError(f"Missing Step 1 lake table: {STAGE1_LAKES_PATH}")
    lakes_df = pl.read_parquet(STAGE1_LAKES_PATH)
    print(f"[INFO] Loaded {lakes_df.height:,} global pure-water-core lakes from {STAGE1_LAKES_PATH}", flush=True)

    # Optionally include any non-North-American GLORIA lakes (2-10,000 km^2) for cross-continental validation.
    # Pre-compute & cache their compact -500 m pure-water core GeoJSON ONCE so MODIS extraction never falls back
    # to slow per-year HydroLAKES buffering.
    extra_gloria: list[dict[str, Any]] = []
    gloria_cores_cache = DATA_PROC / "stage1_gloria_extra_cores.parquet"
    if GLORIA_MATCHED_PATH.exists():
        existing_ids = set(lakes_df["Hylak_id"].to_list())
        gl_df = (
            pl.read_parquet(GLORIA_MATCHED_PATH)
            .filter(
                pl.col("is_non_north_america")
                & (pl.col("Lake_area") >= 2.0)
                & (pl.col("Lake_area") <= 10000.0)
                & (~pl.col("Hylak_id").is_in(list(existing_ids)))
            )
            .group_by("Hylak_id")
            .agg(pl.col("lat").mean().alias("lat"), pl.col("lon").mean().alias("lon"))
        )
        if gl_df.height > 0:
            if gloria_cores_cache.exists():
                gc_df = pl.read_parquet(gloria_cores_cache)
            else:
                print(f"[INFO] Pre-computing -500 m pure-water cores ONCE for {gl_df.height} extra non-NA GLORIA lakes...", flush=True)
                hl = ee.FeatureCollection("projects/sat-io/open-datasets/HydroLakes/lake_poly_v10")
                gl_ids = gl_df["Hylak_id"].to_list()
                gc_rows = []
                for i in range(0, len(gl_ids), 75):
                    chunk_ids = gl_ids[i : i + 75]

                    def _fetch_gc(cids=chunk_ids):
                        def _mc(f):
                            g_s = f.geometry().simplify(200)
                            core = g_s.buffer(-500, 200)
                            am2 = core.area(200)
                            cpt = core.centroid(200)
                            cap = ee.Geometry(ee.Algorithms.If(am2.gt(20e6), core.intersection(cpt.buffer(3000, 200), 200), core))
                            fg = ee.Geometry(ee.Algorithms.If(cap.area(200).gt(200000), cap, core)).simplify(200)
                            return ee.Feature(fg, {"Hylak_id": f.get("Hylak_id"), "core_area_km2": am2.divide(1e6)})

                        fc = hl.filter(ee.Filter.inList("Hylak_id", cids)).map(_mc).filter(ee.Filter.gte("core_area_km2", 0.20))
                        return fc.select(["Hylak_id", "core_area_km2"], retainGeometry=True).getInfo()

                    info_gc = gee_retry(_fetch_gc, f"gloria_extra_cores_{i}")
                    for feat in info_gc.get("features", []):
                        p = feat["properties"]
                        geom = feat.get("geometry")
                        if p.get("Hylak_id") is not None and geom is not None:
                            gc_rows.append(
                                {
                                    "Hylak_id": int(p["Hylak_id"]),
                                    "core_geojson": json.dumps(geom, separators=(",", ":")),
                                }
                            )
                gc_df = pl.DataFrame(gc_rows, schema={"Hylak_id": pl.Int64, "core_geojson": pl.Utf8})
                gc_df.write_parquet(gloria_cores_cache, compression="zstd")
                print(f"[OK] Cached {gc_df.height} valid -500 m pure-water cores for extra non-NA GLORIA lakes.", flush=True)

            gl_joined = gl_df.join(gc_df, on="Hylak_id", how="inner")
            for r in gl_joined.to_dicts():
                hemi = "NH" if r["lat"] >= 0 else "SH"
                extra_gloria.append(
                    {
                        "Hylak_id": int(r["Hylak_id"]),
                        "hemisphere": hemi,
                        "core_lon": float(r["lon"]),
                        "core_lat": float(r["lat"]),
                        "core_geojson": r["core_geojson"],
                    }
                )
        print(f"[INFO] Including {len(extra_gloria)} pre-cached non-NA GLORIA lakes for independent optical validation.", flush=True)

    # 1. Extract MODIS/061/MOD09A1 pure-water core time series (2002-2024)
    modis_batches = build_modis_lake_batches(lakes_df, extra_gloria, batch_size=300)
    opt_raw = extract_modis_pure_water_cores(modis_batches)

    # 2. Cross-calibrate optical clarity against AquaSat (+ independent GLORIA non-NA check)
    opt_cal, calib_summary = calibrate_optical_clarity(opt_raw)

    # Restrict main global optical table to Stage 1 global lakes with valid ERA5-Land meteorology
    era5_audit = extract_era5_land_global_daily(lakes_df)
    valid_era5_ids = set(era5_audit.pop("complete_hylak_ids"))

    # Recompute exact Peel et al. (2007) Koppen-Geiger climate zones from 2002-2024 ERA5-Land
    # + LakeATLAS aridity/temperature (correcting the earlier p_thresh*10 factor cleanly)
    import duckdb as _ddb
    _con = _ddb.connect()
    _con.execute("SET memory_limit='4GB';")
    clim_mo = _con.execute(
        f"""
        SELECT
            Hylak_id,
            EXTRACT(MONTH FROM date)::INT AS mo,
            AVG(tmax_c) - 5.0 AS tmean_est_c,
            SUM(precip_mm) / {END_YEAR - START_YEAR + 1}.0 AS p_mo_mm
        FROM read_parquet('{ERA5_OUT.as_posix()}')
        GROUP BY Hylak_id, mo
        """
    ).fetchdf()
    _con.close()
    piv_t = clim_mo.pivot(index="Hylak_id", columns="mo", values="tmean_est_c")
    piv_p = clim_mo.pivot(index="Hylak_id", columns="mo", values="p_mo_mm")
    lat_map = dict(zip(lakes_df["Hylak_id"].to_list(), lakes_df["core_lat"].to_list()))
    # Also use LakeATLAS exact t_annual_mean_c and p_annual_mm (WorldClim) to anchor exact Tmean
    tann_map = dict(zip(lakes_df["Hylak_id"].to_list(), lakes_df["t_annual_mean_c"].to_list()))
    tmax_mo_map = dict(zip(lakes_df["Hylak_id"].to_list(), lakes_df["t_warmest_mo_c"].to_list()))
    pann_map = dict(zip(lakes_df["Hylak_id"].to_list(), lakes_df["p_annual_mm"].to_list()))

    kp_rows = []
    for hid in piv_t.index:
        hid_i = int(hid)
        p_row = piv_p.loc[hid].to_numpy(dtype=float)
        t_row = piv_t.loc[hid].to_numpy(dtype=float)
        # Shift ERA5 Tmax-derived monthly curve so its annual mean matches LakeATLAS WorldClim Tmean exactly
        t_ann = float(tann_map.get(hid_i, np.nanmean(t_row)))
        if not np.isfinite(t_ann):
            t_ann = float(np.nanmean(t_row))
        t_row_cal = t_row - np.nanmean(t_row) + t_ann
        t_max_m = float(tmax_mo_map.get(hid_i, np.nanmax(t_row_cal)))
        if not np.isfinite(t_max_m):
            t_max_m = float(np.nanmax(t_row_cal))
        t_min_m = float(np.nanmin(t_row_cal))
        p_ann = float(pann_map.get(hid_i, np.nansum(p_row)))
        if not np.isfinite(p_ann) or p_ann <= 0:
            p_ann = float(np.nansum(p_row))
        lat_v = float(lat_map.get(hid_i, 0.0))
        p_sum_tot = float(np.nansum(p_row))
        p_apr_sep = float(np.nansum(p_row[3:9]))
        p_summer_frac = (p_apr_sep / max(p_sum_tot, 1e-6)) if lat_v >= 0 else (1.0 - p_apr_sep / max(p_sum_tot, 1e-6))
        p_winter_frac = 1.0 - p_summer_frac
        if p_winter_frac >= 0.7:
            p_thr = 20.0 * t_ann
        elif p_summer_frac >= 0.7:
            p_thr = 20.0 * t_ann + 280.0
        else:
            p_thr = 20.0 * t_ann + 140.0
        p_thr = max(0.0, p_thr)
        if t_max_m < 10.0:
            kp = "E_Polar_Alpine"
        elif p_ann < p_thr:
            kp = "B_Arid"
        elif t_min_m >= 18.0:
            kp = "A_Tropical"
        elif t_min_m <= 0.0:
            kp = "D_Continental"
        else:
            kp = "C_Temperate"
        kp_rows.append({"Hylak_id": hid_i, "koppen_major_cal": kp})
    kp_df = pl.DataFrame(kp_rows, schema={"Hylak_id": pl.Int64, "koppen_major_cal": pl.Utf8})

    # Filter optical table strictly to valid global lakes (keeping all global lakes with complete ERA5 + MODIS)
    opt_global = opt_cal.filter(pl.col("Hylak_id").is_in(list(valid_era5_ids)))
    opt_global.write_parquet(OPTICAL_OUT, compression="zstd")
    print(
        f"[OK] Wrote {OPTICAL_OUT} ({opt_global.height:,} obs across {opt_global['Hylak_id'].n_unique():,} lakes, "
        f"{OPTICAL_OUT.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )

    # Update stage1_global_lakes.parquet with exact per-lake MODIS & ERA5 counts and verified Koppen-Geiger
    modis_cnt = opt_global.group_by("Hylak_id").agg(
        pl.len().alias("n_modis_obs"),
        pl.col("year").n_unique().alias("n_modis_years"),
        pl.col("zsd_sat_m").mean().cast(pl.Float32).alias("mean_zsd_sat_m"),
        pl.col("zsd_sat_m").median().cast(pl.Float32).alias("median_zsd_sat_m"),
    )
    lakes_updated = (
        lakes_df.drop([c for c in ["n_modis_obs", "n_modis_years", "mean_zsd_sat_m", "median_zsd_sat_m", "has_complete_era5"] if c in lakes_df.columns])
        .with_columns(pl.col("Hylak_id").is_in(list(valid_era5_ids)).alias("has_complete_era5"))
        .join(kp_df, on="Hylak_id", how="left")
        .with_columns(
            pl.coalesce([pl.col("koppen_major_cal"), pl.col("koppen_major")]).alias("koppen_major")
        )
        .drop("koppen_major_cal")
        .join(modis_cnt, on="Hylak_id", how="left")
        .with_columns(
            pl.col("n_modis_obs").fill_null(0),
            pl.col("n_modis_years").fill_null(0),
        )
    )
    lakes_updated.write_parquet(STAGE1_LAKES_PATH, compression="zstd")

    summary = {
        "stage": "stage1_gee_extract",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - t0, 2),
        "gee_project": GEE_PROJECT,
        "optical_source": "MODIS/061/MOD09A1 (8-day 500 m SR + DayOfYear, -500 m inward pure-water core + JRC GSW occurrence>=80 + StateQA/QA strict cloud/shadow/snow mask)",
        "meteorology_source": "ECMWF/ERA5_LAND/DAILY_AGGR (2002-2024 full daily Tmax & Precip, 10 km buffer around core centroid)",
        "calibration": calib_summary,
        "era5_audit": era5_audit,
        "global_pool_with_optical_and_era5": {
            "lakes_with_complete_era5": int(lakes_updated.filter(pl.col("has_complete_era5")).height),
            "lakes_with_era5_and_modis_ge50obs": int(
                lakes_updated.filter(pl.col("has_complete_era5") & (pl.col("n_modis_obs") >= 50)).height
            ),
            "lakes_with_era5_and_modis_ge100obs": int(
                lakes_updated.filter(pl.col("has_complete_era5") & (pl.col("n_modis_obs") >= 100)).height
            ),
            "median_modis_obs_per_lake": float(lakes_updated.filter(pl.col("has_complete_era5"))["n_modis_obs"].median()),
        },
        "outputs": [
            {
                "path": str(OPTICAL_OUT.relative_to(ROOT)),
                "bytes": OPTICAL_OUT.stat().st_size,
                "rows": int(opt_global.height),
                "sha256": sha256_file(OPTICAL_OUT),
            },
            {
                "path": str(MATCHUPS_OUT.relative_to(ROOT)),
                "bytes": MATCHUPS_OUT.stat().st_size,
                "rows": int(pl.scan_parquet(MATCHUPS_OUT).select(pl.len()).collect().item()),
                "sha256": sha256_file(MATCHUPS_OUT),
            },
            {
                "path": str(ERA5_OUT.relative_to(ROOT)),
                "bytes": ERA5_OUT.stat().st_size,
                "rows": int(era5_audit["total_rows"]),
                "sha256": sha256_file(ERA5_OUT),
            },
        ],
    }
    CALIB_STATS_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Stage 1 Step 2 Complete in {(time.time() - t0) / 60:.1f} min ===", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log_error_and_exit("main", exc)
