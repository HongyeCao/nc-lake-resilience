#!/usr/bin/env python3
"""
Stage 4: CMIP6 Multi-Model Projections (SSP2-4.5 & SSP5-8.5), Global Thermal
Regime-Crossing Hotspots, Cumulative Clarity-Lag Burden & Bounded Watershed
Ecological Buffer Restoration Offset.

Strict Engineering & Scientific Guardrails (SPEC.md):
  - Unified GEE project initialization: ee.Initialize(project=__import__('os').environ.get('EARTHENGINE_PROJECT', 'YOUR_GEE_PROJECT_ID'))
  - Zero-Mock-Data & Fail-Fast policy: 100% real NASA/GDDP-CMIP6 (GEE) + real Stage 1-3B
    local Parquet panels; logs exact traceback to manifests/error_log.json on fatal error.
  - 100% GEE server-side aggregation on 3,315 unique 0.25-deg NEX-GDDP grid cells covering
    all 3,559 global lakes (ZERO raw daily CMIP6 time series transferred locally).
  - Fault-tolerant per-(GCM, scenario, period, 5-yr chunk) zstd Parquet checkpointing.
  - Dual uncertainty propagation: 10-GCM CMIP6 ensemble spread x 1,000 Stage 3B
    parameter bootstrap/covariance draws.
  - HARD STOP at Stage 4 gate (Stages 5-6 NOT executed).

Outputs:
  - data_proc/stage4_cmip6_ensemble_metrics.parquet
  - data_proc/stage4_plot_ready_lake_hotspots.parquet
  - data_proc/stage4_plot_ready_lat_elev_migration.parquet
  - data_proc/stage4_plot_ready_burden_timeseries.parquet
  - data_proc/stage4_plot_ready_restoration_offset.parquet
  - outputs/stage4_cmip6_stats.json
  - outputs/stage4_cmip6_projection_report.md
  - outputs/figures/stage4_cmip6_hotspots_mitigation.pdf (+ .png)
  - manifests/stage4_manifest.json
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import subprocess
import sys
import time
import traceback
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import ee
import matplotlib
import numpy as np
import pandas as pd
import polars as pl
import pymupdf
from lifelines import WeibullAFTFitter
from scipy import stats

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
DATA_PROC = ROOT / "data_proc"
OUTPUTS = ROOT / "outputs"
FIGURES = OUTPUTS / "figures"
MANIFESTS = ROOT / "manifests"
CKPT_DIR = DATA_PROC / "stage4_cmip6_checkpoints"
ERROR_LOG = MANIFESTS / "error_log.json"

for _d in (DATA_PROC, OUTPUTS, FIGURES, MANIFESTS, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SRC_DIR))
import stage3b_formal_modeling as s3b

GEE_PROJECT = "YOUR_GEE_PROJECT_ID"
CMIP6_COLLECTION = "NASA/GDDP-CMIP6"

# Inputs
STAGE1_LAKES_PATH = DATA_PROC / "stage1_global_lakes.parquet"
STAGE2_GRID_PATH = DATA_PROC / "stage2_events_sensitivity_grid.parquet"
STAGE3B_STATS_PATH = OUTPUTS / "stage3b_formal_stats.json"
STAGE3B_THERM_CURVE_PATH = DATA_PROC / "stage3b_plot_ready_thermal_curve.parquet"

# Outputs
ENSEMBLE_OUT = DATA_PROC / "stage4_cmip6_ensemble_metrics.parquet"
PLOT_HOTSPOTS_OUT = DATA_PROC / "stage4_plot_ready_lake_hotspots.parquet"
PLOT_MIGRATION_OUT = DATA_PROC / "stage4_plot_ready_lat_elev_migration.parquet"
PLOT_TIMESERIES_OUT = DATA_PROC / "stage4_plot_ready_burden_timeseries.parquet"
PLOT_OFFSET_OUT = DATA_PROC / "stage4_plot_ready_restoration_offset.parquet"
STATS_OUT = OUTPUTS / "stage4_cmip6_stats.json"
REPORT_OUT = OUTPUTS / "stage4_cmip6_projection_report.md"
MANIFEST_OUT = MANIFESTS / "stage4_manifest.json"
FIG_PDF_OUT = FIGURES / "stage4_cmip6_hotspots_mitigation.pdf"
FIG_PNG_OUT = FIGURES / "stage4_cmip6_hotspots_mitigation.png"

# Priority independent CMIP6 GCMs (distinct modeling centers, broad ECS range)
PRIORITY_GCMS = [
    ("GFDL-ESM4", "NOAA-GFDL (USA)"),
    ("UKESM1-0-LL", "MOHC (UK)"),
    ("MPI-ESM1-2-HR", "MPI-M (Germany)"),
    ("MRI-ESM2-0", "MRI (Japan)"),
    ("IPSL-CM6A-LR", "IPSL (France)"),
    ("EC-Earth3", "EC-Earth-Consortium (Europe)"),
    ("NorESM2-MM", "NCC (Norway)"),
    ("MIROC6", "MIROC (Japan)"),
    ("CanESM5", "CCCma (Canada)"),
    ("ACCESS-CM2", "CSIRO-ARCCSS (Australia)"),
]
FALLBACK_GCMS = [
    ("CNRM-ESM2-1", "CNRM-CERFACS (France)"),
    ("BCC-CSM2-MR", "BCC (China)"),
]
TARGET_N_GCMS = 10

# 20-year periods & 5-year server-side chunks
PERIOD_SPECS: list[tuple[str, str, int, int, int]] = [
    ("historical", "historical", 1995, 2014, 7305),
    ("ssp245_mid", "ssp245", 2041, 2060, 7305),
    ("ssp245_end", "ssp245", 2081, 2100, 7304),
    ("ssp585_mid", "ssp585", 2041, 2060, 7305),
    ("ssp585_end", "ssp585", 2081, 2100, 7304),
]

MIN_STORM_P3D_MM = 5.0
REFRACTORY_GAP_DAYS = 17  # Validated on ERA5-Land vs Stage 2 (r=0.791 cmp, r=0.877 storms)
N_PARAM_DRAWS = 1000
PARAM_SEED = 202604

# Colorblind-safe publication-grade palette (SPEC.md Section 2.6)
COL_COLD = "#4E79A7"     # Muted slate blue (Cold-buffered / SSP2-4.5)
COL_WARM = "#C85A53"     # Warm terracotta (Persistent vulnerable / SSP5-8.5)
COL_FLIP = "#E69F00"     # Warm amber-ochre (Newly flipped regime-crossing hotspots)
COL_BUF = "#59A14F"      # Sage green (Watershed natural buffer restoration)
COL_BUF_DARK = "#2E6B3E" # Deep forest green (Scenario R2)
COL_GRAY = "#6E757C"
COL_LIGHT = "#D9DEE3"


# ---------------------------------------------------------------------------
# Utilities & Error Logging
# ---------------------------------------------------------------------------
def log_error_and_exit(context: str, exc: BaseException) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "stage4_cmip6_proj",
        "context": context,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
        "traceback": traceback.format_exc(),
    }
    existing: list[Any] = []
    if ERROR_LOG.exists():
        try:
            loaded = json.loads(ERROR_LOG.read_text(encoding="utf-8"))
            existing = loaded if isinstance(loaded, list) else [loaded]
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


def sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def gee_retry(fn, context: str, max_attempts: int = 3) -> Any:
    last_exc: BaseException | None = None
    attempt = 0
    rate_hits = 0
    while True:
        attempt += 1
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            msg = str(exc)
            is_transient = any(
                tok in msg.lower()
                for tok in ("too many requests", "429", "concurrency", "503", "502", "500", "deadline", "timed out", "connection reset", "eof")
            )
            if is_transient and rate_hits < 8:
                rate_hits += 1
                wait_s = min(45.0, 3.0 * rate_hits + (abs(hash(context)) % 7) * 0.5)
                print(f"  [WARN] GEE {context} transient/rate error ({rate_hits}/8): {msg[:120]}. Backing off {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                attempt -= 1
                continue
            if attempt >= max_attempts:
                break
            wait_s = min(30.0, float(2 ** attempt) * 2.0)
            print(f"  [WARN] GEE {context} attempt {attempt}/{max_attempts} failed: {msg[:150]}. Retrying in {wait_s:.1f}s...", flush=True)
            time.sleep(wait_s)
    assert last_exc is not None
    raise RuntimeError(f"GEE {context} failed after {max_attempts} attempts: {last_exc}") from last_exc


# ---------------------------------------------------------------------------
# STEP 1: Dynamic CMIP6 Screening & 100% GEE Server-Side Aggregation
# ---------------------------------------------------------------------------
def load_valid_global_lakes_and_cells() -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Load the exact 3,559 valid global lakes (complete ERA5-Land + MODIS pure-water series)
    and map them to unique 0.25-deg NASA/GDDP-CMIP6 grid cells (transform: [0.25, 0, -180, 0, -0.25, 90]).
    """
    lakes = (
        pl.read_parquet(STAGE1_LAKES_PATH)
        .filter((pl.col("has_complete_era5") == True) & (pl.col("n_modis_obs") > 0))
        .with_columns([
            ((pl.col("core_lon") + 180.0) / 0.25).floor().cast(pl.Int32).alias("gx"),
            ((90.0 - pl.col("core_lat")) / 0.25).floor().cast(pl.Int32).alias("gy"),
            (pl.col("ws_crop_frac").fill_null(0.0) + pl.col("ws_urban_frac").fill_null(0.0)).clip(0.0, 1.0).alias("ws_crop_urb"),
            (pl.col("Lake_type") == 2).cast(pl.Int8).alias("is_reservoir"),
            pl.col("Depth_avg").clip(0.1, 10000.0).log1p().alias("log_depth"),
            pl.col("Res_time").clip(0.0, 1e7).log1p().alias("log_res_time"),
        ])
        .with_columns([
            (pl.col("gx") * 10000 + pl.col("gy")).alias("cell_id"),
            (-180.0 + (pl.col("gx") + 0.5) * 0.25).alias("cell_lon"),
            (90.0 - (pl.col("gy") + 0.5) * 0.25).alias("cell_lat"),
        ])
        .sort("Hylak_id")
    )
    if lakes.height != 3559:
        raise RuntimeError(f"Expected 3,559 valid global lakes, got {lakes.height}")

    cells = (
        lakes.group_by(["cell_id", "gx", "gy", "cell_lon", "cell_lat"])
        .agg(pl.len().alias("n_lakes_in_cell"))
        .sort("cell_id")
    )
    print(f"[Step 1] Mapped {lakes.height:,} global lakes -> {cells.height:,} unique 0.25-deg NEX-GDDP cells.", flush=True)
    return lakes, cells


def probe_available_cmip6_models() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Dynamically probe NASA/GDDP-CMIP6 in GEE to verify exact daily image counts and
    band completeness (tas, tasmax, pr) across historical (1995-2014), ssp245 & ssp585
    (2041-2060, 2081-2100).
    """
    ckpt_probe = CKPT_DIR / "cmip6_model_probe.json"
    if ckpt_probe.exists():
        data = json.loads(ckpt_probe.read_text(encoding="utf-8"))
        print(f"[Step 1] Loaded verified CMIP6 model probe ({len(data['selected_models'])} GCMs) from cache.", flush=True)
        return data["selected_models"], data

    print("[Step 1] Dynamically probing NASA/GDDP-CMIP6 model completeness in GEE...", flush=True)
    ic = ee.ImageCollection(CMIP6_COLLECTION)
    all_candidates = PRIORITY_GCMS + FALLBACK_GCMS

    def _run_probe() -> dict[str, Any]:
        checks = {}
        for m, _inst in all_candidates:
            sub = ic.filter(ee.Filter.eq("model", m))
            d = {}
            for pkey, scen, y0, y1, _exp in PERIOD_SPECS:
                d[f"cnt_{pkey}"] = sub.filter(ee.Filter.eq("scenario", scen)).filterDate(f"{y0}-01-01", f"{y1+1}-01-01").size()
            b_hist = sub.filter(ee.Filter.eq("scenario", "historical")).filterDate("2014-07-01", "2014-07-02").first().bandNames()
            b_245 = sub.filter(ee.Filter.eq("scenario", "ssp245")).filterDate("2090-07-01", "2090-07-02").first().bandNames()
            b_585 = sub.filter(ee.Filter.eq("scenario", "ssp585")).filterDate("2090-07-01", "2090-07-02").first().bandNames()
            d["bands_hist"] = b_hist.containsAll(["tas", "tasmax", "pr"])
            d["bands_245"] = b_245.containsAll(["tas", "tasmax", "pr"])
            d["bands_585"] = b_585.containsAll(["tas", "tasmax", "pr"])
            checks[m] = ee.Dictionary(d)
        return ee.Dictionary(checks).getInfo()

    res = gee_retry(_run_probe, "probe_cmip6_models")
    selected: list[dict[str, Any]] = []
    audit_rows: dict[str, Any] = {}
    for m, inst in all_candidates:
        info = res[m]
        ok_counts = all(int(info.get(f"cnt_{pkey}", 0)) >= exp - 5 for pkey, _, _, _, exp in PERIOD_SPECS)
        ok_bands = bool(info.get("bands_hist")) and bool(info.get("bands_245")) and bool(info.get("bands_585"))
        audit_rows[m] = {**info, "institution": inst, "passed": ok_counts and ok_bands}
        if ok_counts and ok_bands and len(selected) < TARGET_N_GCMS:
            selected.append({"model": m, "institution": inst, **{f"cnt_{pkey}": int(info[f"cnt_{pkey}"]) for pkey, _, _, _, _ in PERIOD_SPECS}})

    if len(selected) < 8:
        raise RuntimeError(f"Insufficient verified CMIP6 models available: {len(selected)} < 8")

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "collection": CMIP6_COLLECTION,
        "selected_models": selected,
        "all_probed": audit_rows,
    }
    ckpt_probe.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"  [OK] Selected {len(selected)} verified independent CMIP6 GCMs: {[x['model'] for x in selected]}", flush=True)
    return selected, payload


def _pack3(t1: float, t2: float, t3: float) -> int:
    q1 = max(0, min(65535, int(round((float(t1) + 100.0) * 100.0))))
    q2 = max(0, min(65535, int(round((float(t2) + 100.0) * 100.0))))
    q3 = max(0, min(65535, int(round((float(t3) + 100.0) * 100.0))))
    return q1 + q2 * 65536 + q3 * 4294967296


def _unpack3_ee(img: ee.Image) -> list[ee.Image]:
    q1 = img.mod(65536).divide(100.0).subtract(100.0).toFloat()
    q2 = img.divide(65536).floor().mod(65536).divide(100.0).subtract(100.0).toFloat()
    q3 = img.divide(4294967296).floor().mod(65536).divide(100.0).subtract(100.0).toFloat()
    return [q1, q2, q3]


def _build_point_fc(cells: pl.DataFrame) -> ee.FeatureCollection:
    feats = [
        ee.Feature(
            ee.Geometry.Point([float(r["cell_lon"]), float(r["cell_lat"])]),
            {"cell_id": int(r["cell_id"])},
        )
        for r in cells.iter_rows(named=True)
    ]
    return ee.FeatureCollection(feats)


def _get_nex_proj(model: str) -> ee.Projection:
    return (
        ee.ImageCollection(CMIP6_COLLECTION)
        .filter(ee.Filter.eq("model", model))
        .filter(ee.Filter.eq("scenario", "historical"))
        .filterDate("2014-07-01", "2014-07-02")
        .first()
        .select("tas")
        .projection()
    )


def run_gee_pass1a_climatology(
    selected_models: list[dict[str, Any]],
    cells: pl.DataFrame,
    max_workers: int = 3,
) -> None:
    """
    Pass 1A: 1-pass 20-year GEE server-side reduction per (GCM, scenario-period)
    extracting t_ann_c, t_warm_c, pr_ann_mm, 12 monthly txm_m01..12, and 12 monthly txp90_m01..12
    across all 3,315 unique 0.25-deg cells.
    """
    tasks = [(m["model"], pkey, scen, y0, y1) for m in selected_models for (pkey, scen, y0, y1, _) in PERIOD_SPECS]
    n_done = sum(1 for (m, pkey, _, _, _) in tasks if (CKPT_DIR / f"clim_{m}_{pkey}.parquet").exists())
    print(f"[Step 1A] Climatology & monthly Tmax P90: {len(tasks)} jobs ({n_done} cached, {len(tasks) - n_done} remaining)...", flush=True)
    if n_done == len(tasks):
        return

    cell_rows = cells.select(["cell_id", "cell_lon", "cell_lat"]).to_dicts()
    t0 = time.time()

    def _job(task: tuple[str, str, str, int, int]) -> Path:
        model, pkey, scen, y0, y1 = task
        out_p = CKPT_DIR / f"clim_{model}_{pkey}.parquet"
        if out_p.exists():
            return out_p

        def _call() -> dict[str, Any]:
            fc_pts = ee.FeatureCollection([
                ee.Feature(ee.Geometry.Point([float(r["cell_lon"]), float(r["cell_lat"])]), {"cell_id": int(r["cell_id"])})
                for r in cell_rows
            ])
            ic_all = ee.ImageCollection(CMIP6_COLLECTION)
            sub = (
                ic_all.filter(ee.Filter.eq("model", model))
                .filter(ee.Filter.eq("scenario", scen))
                .filterDate(f"{y0}-01-01", f"{y1 + 1}-01-01")
                .select(["tas", "tasmax", "pr"])
            )
            proj = _get_nex_proj(model)
            red = ee.Reducer.mean().combine(ee.Reducer.percentile([90]), sharedInputs=True)
            mo_imgs = []
            for m in range(1, 13):
                msub = sub.filter(ee.Filter.calendarRange(m, m, "month"))
                r = msub.reduce(red)
                tas_m = r.select("tas_mean").subtract(273.15).rename(f"tas_m{m:02d}")
                txm_m = r.select("tasmax_mean").subtract(273.15).rename(f"txm_m{m:02d}")
                txp90_m = r.select("tasmax_p90").subtract(273.15).rename(f"txp90_m{m:02d}")
                pr_m = r.select("pr_mean").multiply(86400.0 * 30.4375).rename(f"pr_m{m:02d}")
                mo_imgs.append(ee.Image.cat([tas_m, txm_m, txp90_m, pr_m]))
            cat_img = ee.Image.cat(mo_imgs)
            t_ann = cat_img.select([f"tas_m{m:02d}" for m in range(1, 13)]).reduce(ee.Reducer.mean()).rename("t_ann_c")
            t_warm = cat_img.select([f"tas_m{m:02d}" for m in range(1, 13)]).reduce(ee.Reducer.max()).rename("t_warm_c")
            pr_ann = cat_img.select([f"pr_m{m:02d}" for m in range(1, 13)]).reduce(ee.Reducer.sum()).rename("pr_ann_mm")
            keep_bands = (
                ["t_ann_c", "t_warm_c", "pr_ann_mm"]
                + [f"txm_m{m:02d}" for m in range(1, 13)]
                + [f"txp90_m{m:02d}" for m in range(1, 13)]
            )
            out_img = ee.Image.cat([t_ann, t_warm, pr_ann, cat_img.select([f"txm_m{m:02d}" for m in range(1, 13)] + [f"txp90_m{m:02d}" for m in range(1, 13)])])
            return (
                out_img.reduceRegions(collection=fc_pts, reducer=ee.Reducer.first(), scale=27830, crs=proj, tileScale=4)
                .select(["cell_id"] + keep_bands, retainGeometry=False)
                .getInfo()
            )

        res = gee_retry(_call, f"clim_{model}_{pkey}")
        rows = []
        for f in res.get("features", []):
            p = f["properties"]
            row = {"model": model, "period_key": pkey, "scenario": scen, "cell_id": int(p["cell_id"])}
            for k in ["t_ann_c", "t_warm_c", "pr_ann_mm"] + [f"txm_m{m:02d}" for m in range(1, 13)] + [f"txp90_m{m:02d}" for m in range(1, 13)]:
                v = p.get(k)
                row[k] = float(v) if v is not None else np.nan
            rows.append(row)
        df = pl.DataFrame(rows).sort("cell_id")
        if df.height != len(cell_rows):
            raise RuntimeError(f"clim_{model}_{pkey} returned {df.height} rows, expected {len(cell_rows)}")
        if int(df["t_warm_c"].is_nan().sum()) > 0 or int(df["t_ann_c"].is_nan().sum()) > 0:
            raise RuntimeError(f"clim_{model}_{pkey} has NaN temperature values!")
        df.write_parquet(out_p, compression="zstd")
        return out_p

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for i, p in enumerate(pool.map(_job, tasks), 1):
            if i % 5 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"  -> Pass 1A progress: {i}/{len(tasks)} ({p.name}) [{el:.1f}s elapsed]", flush=True)


def run_gee_pass1b_hist_p3d_p90(
    selected_models: list[dict[str, Any]],
    cells: pl.DataFrame,
    max_workers: int = 3,
) -> None:
    """
    Pass 1B: Historical (1995-2014) warm-season 3-day cumulative precipitation P90 threshold
    per GCM across all 3,315 unique cells, computed via 4 x 5-year server-side pooled
    toArray() chunks (tileScale=16), with unconditional warm-season fallback for ultra-cold
    high-Arctic/Alpine cells that had 0 historical ice-free days.
    """
    hist_chunks = [(1995, 1999), (2000, 2004), (2005, 2009), (2010, 2014)]
    tasks = [(m["model"], y0, y1) for m in selected_models for (y0, y1) in hist_chunks]
    n_done = sum(1 for (m, y0, y1) in tasks if (CKPT_DIR / f"p3d90_{m}_{y0}_{y1}.parquet").exists())
    print(f"[Step 1B] Historical warm-season P3d P90 thresholds: {len(tasks)} jobs ({n_done} cached, {len(tasks) - n_done} remaining)...", flush=True)
    if n_done == len(tasks):
        return

    cell_rows = cells.select(["cell_id", "cell_lon", "cell_lat"]).to_dicts()
    t0 = time.time()

    def _job(task: tuple[str, int, int]) -> Path:
        model, y0, y1 = task
        out_p = CKPT_DIR / f"p3d90_{model}_{y0}_{y1}.parquet"
        if out_p.exists():
            return out_p

        def _call() -> dict[str, Any]:
            d0 = date(y0, 1, 1)
            d1 = date(y1 + 1, 1, 1)
            n = (d1 - d0).days
            nh_m = [1.0 if 5 <= (d0 + timedelta(days=i)).month <= 10 else 0.0 for i in range(n)]
            fc_pts = ee.FeatureCollection([
                ee.Feature(ee.Geometry.Point([float(r["cell_lon"]), float(r["cell_lat"])]), {"cell_id": int(r["cell_id"])})
                for r in cell_rows
            ])
            proj = _get_nex_proj(model)
            sub = (
                ee.ImageCollection(CMIP6_COLLECTION)
                .filter(ee.Filter.eq("model", model))
                .filter(ee.Filter.eq("scenario", "historical"))
                .filterDate(d0.isoformat(), d1.isoformat())
                .select(["tasmax", "pr"])
            )
            arr = sub.toArray().toFloat()
            tx = arr.arraySlice(1, 0, 1).arrayProject([0]).subtract(273.15)
            pr = arr.arraySlice(1, 1, 2).arrayProject([0]).multiply(86400.0).max(0.0)

            z1 = ee.Image(ee.Array([0.0])).toFloat()
            z2 = ee.Image(ee.Array([0.0] * 2)).toFloat()
            z7 = ee.Image(ee.Array([0.0] * 7)).toFloat()
            pr_cs = z1.arrayCat(pr.arrayAccum(0, ee.Reducer.sum()), 0)
            tx_cs = z1.arrayCat(tx.arrayAccum(0, ee.Reducer.sum()), 0)
            p3d = z2.arrayCat(pr_cs.arraySlice(0, 3, n + 1).subtract(pr_cs.arraySlice(0, 0, n - 2)), 0)
            tx3d = z2.arrayCat(tx_cs.arraySlice(0, 3, n + 1).subtract(tx_cs.arraySlice(0, 0, n - 2)).divide(3.0), 0)
            txpre7 = z7.arrayCat(tx_cs.arraySlice(0, 7, n).subtract(tx_cs.arraySlice(0, 0, n - 7)).divide(7.0), 0)

            lat_img = ee.Image.pixelLonLat().select("latitude")
            is_nh_px = lat_img.gte(-23.5).toFloat()
            is_sh_px = lat_img.lte(23.5).toFloat()
            nh_arr = ee.Image(ee.Array(nh_m)).toFloat()
            in_lat_ws = nh_arr.multiply(is_nh_px).add(nh_arr.multiply(-1.0).add(1.0).multiply(is_sh_px))
            act = in_lat_ws.multiply(txpre7.gte(5.0)).multiply(tx3d.gte(5.0))

            n_act = act.arrayReduce(ee.Reducer.sum(), [0]).arrayGet([0]).rename("n_act_5yr")
            # Active ice-free P3d P90 (crash-proof when n_act == 0 via arrayCat fallback [-1.0])
            z_neg1 = ee.Image(ee.Array([-1.0])).toFloat()
            z_floor = ee.Image(ee.Array([MIN_STORM_P3D_MM])).toFloat()
            p3d_p90_act = (
                p3d.arrayMask(act)
                .arrayReduce(ee.Reducer.percentile([90]), [0])
                .arrayCat(z_neg1, 0)
                .arrayGet([0])
                .rename("p3d_p90_act")
            )
            p3d_p90_ws = (
                p3d.arrayMask(in_lat_ws)
                .arrayReduce(ee.Reducer.percentile([90]), [0])
                .arrayCat(z_floor, 0)
                .arrayGet([0])
                .rename("p3d_p90_ws")
            )
            out_img = ee.Image.cat([p3d_p90_act.unmask(-1.0), p3d_p90_ws.unmask(MIN_STORM_P3D_MM), n_act])
            return (
                out_img.reduceRegions(collection=fc_pts, reducer=ee.Reducer.first(), scale=27830, crs=proj, tileScale=16)
                .select(["cell_id", "p3d_p90_act", "p3d_p90_ws", "n_act_5yr"], retainGeometry=False)
                .getInfo()
            )

        res = gee_retry(_call, f"p3d90_{model}_{y0}_{y1}")
        rows = []
        for f in res.get("features", []):
            p = f["properties"]
            v_act = float(p.get("p3d_p90_act", -1.0))
            v_ws = float(p.get("p3d_p90_ws", MIN_STORM_P3D_MM))
            n_act = float(p.get("n_act_5yr", 0.0))
            rows.append({
                "model": model,
                "y0": y0,
                "y1": y1,
                "cell_id": int(p["cell_id"]),
                "p3d_p90_act": v_act if (v_act >= 0.0 and n_act >= 15.0) else np.nan,
                "p3d_p90_ws": max(v_ws, MIN_STORM_P3D_MM),
                "n_act_5yr": n_act,
            })
        df = pl.DataFrame(rows).sort("cell_id")
        if df.height != len(cell_rows):
            raise RuntimeError(f"p3d90_{model}_{y0}_{y1} returned {df.height} rows, expected {len(cell_rows)}")
        df.write_parquet(out_p, compression="zstd")
        return out_p

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for i, p in enumerate(pool.map(_job, tasks), 1):
            if i % 5 == 0 or i == len(tasks):
                print(f"  -> Pass 1B progress: {i}/{len(tasks)} ({p.name}) [{time.time() - t0:.1f}s elapsed]", flush=True)


def _build_span_calendar_mats(y0: int, y1: int, period_start_y: int, period_end_y: int) -> tuple[str, str, list, list, list, list, int]:
    d0 = date(y0 - 1, 12, 10) if y0 > period_start_y else date(y0, 1, 1)
    d1 = date(y1 + 1, 1, 2) if y1 < period_end_y else date(y1 + 1, 1, 1)
    n = (d1 - d0).days
    Wi = np.zeros((n, 12), dtype=np.float32)
    Wm = np.zeros((n, 12), dtype=np.float32)
    nh_m = np.zeros(n, dtype=np.float32)
    iy_l = np.zeros(n, dtype=np.float32)
    for i in range(n):
        d = d0 + timedelta(days=i)
        mi = d.month - 1
        dom = d.day
        Wm[i, mi] = 1.0
        if dom < 16:
            oi = (mi + 11) % 12
            wo = (15.5 - dom) / 30.4375
        else:
            oi = (mi + 1) % 12
            wo = (dom - 15.5) / 30.4375
        Wi[i, mi] = 1.0 - wo
        Wi[i, oi] = wo
        if 5 <= d.month <= 10:
            nh_m[i] = 1.0
        if y0 <= d.year <= y1:
            iy_l[i] = 1.0
    return d0.isoformat(), d1.isoformat(), Wi.tolist(), Wm.tolist(), nh_m.tolist(), iy_l.tolist(), n


def run_gee_pass2_compound_events(
    selected_models: list[dict[str, Any]],
    cells: pl.DataFrame,
    max_workers: int = 3,
) -> None:
    """
    Pass 2: 100% GEE server-side bit-packed 5-year compound heatwave-rainstorm event kernel
    across all 3,315 unique 0.25-deg cells for 10 GCMs x 5 periods x 4 five-year chunks.
    Computes BOTH:
      - Fixed Historical Baseline Thresholds (txp90_hist + p3d_p90_hist): total climate-driven surge
      - Moving Temperature Baseline Thresholds (txp90_period + p3d_p90_hist): variability + storm-only shift
    """
    # Build per-(model, pkey) threshold lookup tables from Pass 1A & 1B caches
    thr_cache: dict[tuple[str, str], list[dict[str, Any]]] = {}
    cell_geo = cells.select(["cell_id", "cell_lon", "cell_lat"])

    for m_info in selected_models:
        model = m_info["model"]
        # Aggregate historical P3d P90 across the 4 five-year chunks (median of valid active chunks, else ws fallback)
        p3d_parts = [pl.read_parquet(CKPT_DIR / f"p3d90_{model}_{y0}_{y1}.parquet") for y0, y1 in [(1995, 1999), (2000, 2004), (2005, 2009), (2010, 2014)]]
        p3d_df = (
            pl.concat(p3d_parts)
            .group_by("cell_id")
            .agg([
                pl.col("p3d_p90_act").drop_nans().median().alias("p3d_act_med"),
                pl.col("p3d_p90_ws").median().alias("p3d_ws_med"),
            ])
            .with_columns(
                pl.when(pl.col("p3d_act_med").is_not_null() & pl.col("p3d_act_med").is_finite())
                .then(pl.col("p3d_act_med"))
                .otherwise(pl.col("p3d_ws_med"))
                .clip(MIN_STORM_P3D_MM, 5000.0)
                .alias("p3d_thr")
            )
            .select(["cell_id", "p3d_thr"])
        )

        clim_hist = pl.read_parquet(CKPT_DIR / f"clim_{model}_historical.parquet")
        hist_rename = {f"txp90_m{m:02d}": f"h_m{m:02d}" for m in range(1, 13)}
        clim_hist_sel = clim_hist.select(["cell_id"] + list(hist_rename.keys())).rename(hist_rename)

        for pkey, _scen, _y0, _y1, _exp in PERIOD_SPECS:
            clim_per = pl.read_parquet(CKPT_DIR / f"clim_{model}_{pkey}.parquet")
            joined = (
                cell_geo.join(p3d_df, on="cell_id", how="left")
                .join(clim_hist_sel, on="cell_id", how="left")
                .join(clim_per.select(["cell_id"] + [f"txm_m{m:02d}" for m in range(1, 13)] + [f"txp90_m{m:02d}" for m in range(1, 13)]), on="cell_id", how="left")
                .sort("cell_id")
            )
            packed_rows: list[dict[str, Any]] = []
            for r in joined.iter_rows(named=True):
                hv = [float(r[f"h_m{m:02d}"]) for m in range(1, 13)]
                fv = [float(r[f"txp90_m{m:02d}"]) for m in range(1, 13)]
                bits = sum((1 << (m - 1)) for m in range(1, 13) if float(r[f"txm_m{m:02d}"]) >= 5.0)
                packed_rows.append({
                    "cell_id": int(r["cell_id"]),
                    "lon": float(r["cell_lon"]),
                    "lat": float(r["cell_lat"]),
                    "p3d": float(r["p3d_thr"]),
                    "mb": int(bits),
                    "h0": _pack3(hv[0], hv[1], hv[2]),
                    "h1": _pack3(hv[3], hv[4], hv[5]),
                    "h2": _pack3(hv[6], hv[7], hv[8]),
                    "h3": _pack3(hv[9], hv[10], hv[11]),
                    "f0": _pack3(fv[0], fv[1], fv[2]),
                    "f1": _pack3(fv[3], fv[4], fv[5]),
                    "f2": _pack3(fv[6], fv[7], fv[8]),
                    "f3": _pack3(fv[9], fv[10], fv[11]),
                })
            thr_cache[(model, pkey)] = packed_rows

    tasks: list[tuple[str, str, str, int, int, int, int]] = []
    for m_info in selected_models:
        model = m_info["model"]
        for pkey, scen, p_y0, p_y1, _ in PERIOD_SPECS:
            for c0 in range(p_y0, p_y1 + 1, 5):
                c1 = min(p_y1, c0 + 4)
                tasks.append((model, pkey, scen, c0, c1, p_y0, p_y1))

    n_done = sum(1 for (m, pkey, _, c0, c1, _, _) in tasks if (CKPT_DIR / f"cmp_{m}_{pkey}_{c0}_{c1}.parquet").exists())
    print(f"[Step 1C] Server-side compound event kernel (5-yr chunks): {len(tasks)} jobs ({n_done} cached, {len(tasks) - n_done} remaining)...", flush=True)
    if n_done == len(tasks):
        return

    t0 = time.time()
    cal_cache: dict[tuple[int, int, int, int], tuple[str, str, list, list, list, list, int]] = {}
    for _, _, _, c0, c1, p_y0, p_y1 in tasks:
        key = (c0, c1, p_y0, p_y1)
        if key not in cal_cache:
            cal_cache[key] = _build_span_calendar_mats(c0, c1, p_y0, p_y1)

    def _job(task: tuple[str, str, str, int, int, int, int]) -> Path:
        model, pkey, scen, c0, c1, p_y0, p_y1 = task
        out_p = CKPT_DIR / f"cmp_{model}_{pkey}_{c0}_{c1}.parquet"
        if out_p.exists():
            return out_p

        is_hist = (pkey == "historical")
        packed_rows = thr_cache[(model, pkey)]
        s_str, e_str, Wi, Wm, nh_m, iy_l, n = cal_cache[(c0, c1, p_y0, p_y1)]

        def _call() -> dict[str, Any]:
            feats_rect = []
            feats_pts = []
            for r in packed_rows:
                lon, lat = r["lon"], r["lat"]
                feats_pts.append(ee.Feature(ee.Geometry.Point([lon, lat]), {"cell_id": r["cell_id"]}))
                props = {"p3d": r["p3d"], "mb": r["mb"], "h0": r["h0"], "h1": r["h1"], "h2": r["h2"], "h3": r["h3"]}
                if not is_hist:
                    props.update({"f0": r["f0"], "f1": r["f1"], "f2": r["f2"], "f3": r["f3"]})
                feats_rect.append(
                    ee.Feature(ee.Geometry.Rectangle([lon - 0.12, lat - 0.12, lon + 0.12, lat + 0.12], None, False), props)
                )
            fc_thr = ee.FeatureCollection(feats_rect)
            fc_pts = ee.FeatureCollection(feats_pts)
            proj = _get_nex_proj(model)

            h_bands = []
            for k in range(4):
                h_bands.extend(_unpack3_ee(fc_thr.reduceToImage([f"h{k}"], ee.Reducer.first())))
            H_vec = ee.Image.cat(h_bands).toArray().toArray(1)

            if not is_hist:
                f_bands = []
                for k in range(4):
                    f_bands.extend(_unpack3_ee(fc_thr.reduceToImage([f"f{k}"], ee.Reducer.first())))
                F_vec = ee.Image.cat(f_bands).toArray().toArray(1)

            mb_img = fc_thr.reduceToImage(["mb"], ee.Reducer.first())
            M_vec = ee.Image.cat([mb_img.divide(1 << m).floor().mod(2).toFloat() for m in range(12)]).toArray().toArray(1)
            P3D_thr = fc_thr.reduceToImage(["p3d"], ee.Reducer.first()).max(MIN_STORM_P3D_MM)

            sub = (
                ee.ImageCollection(CMIP6_COLLECTION)
                .filter(ee.Filter.eq("model", model))
                .filter(ee.Filter.eq("scenario", scen))
                .filterDate(s_str, e_str)
                .select(["tasmax", "pr"])
            )
            arr = sub.toArray().toFloat()
            tx = arr.arraySlice(1, 0, 1).arrayProject([0]).subtract(273.15)
            pr = arr.arraySlice(1, 1, 2).arrayProject([0]).multiply(86400.0).max(0.0)

            Wi_ee = ee.Image(ee.Array(Wi)).toFloat()
            Wm_ee = ee.Image(ee.Array(Wm)).toFloat()
            nh_arr = ee.Image(ee.Array(nh_m)).toFloat()
            iy_arr = ee.Image(ee.Array(iy_l)).toFloat()

            lat_img = ee.Image.pixelLonLat().select("latitude")
            is_nh_px = lat_img.gte(-23.5).toFloat()
            is_sh_px = lat_img.lte(23.5).toFloat()
            in_lat_ws = nh_arr.multiply(is_nh_px).add(nh_arr.multiply(-1.0).add(1.0).multiply(is_sh_px))
            txm_ok = Wm_ee.matrixMultiply(M_vec).arrayProject([0])
            ws = in_lat_ws.multiply(txm_ok.gt(0.5))

            z1 = ee.Image(ee.Array([0.0])).toFloat()
            z2 = ee.Image(ee.Array([0.0] * 2)).toFloat()
            z4 = ee.Image(ee.Array([0.0] * 4)).toFloat()
            z7 = ee.Image(ee.Array([0.0] * 7)).toFloat()
            z16 = ee.Image(ee.Array([0.0] * 16)).toFloat()
            G = REFRACTORY_GAP_DAYS
            zG = ee.Image(ee.Array([0.0] * G)).toFloat()

            pr_cs = z1.arrayCat(pr.arrayAccum(0, ee.Reducer.sum()), 0)
            tx_cs = z1.arrayCat(tx.arrayAccum(0, ee.Reducer.sum()), 0)
            p3d = z2.arrayCat(pr_cs.arraySlice(0, 3, n + 1).subtract(pr_cs.arraySlice(0, 0, n - 2)), 0)
            tx3d = z2.arrayCat(tx_cs.arraySlice(0, 3, n + 1).subtract(tx_cs.arraySlice(0, 0, n - 2)).divide(3.0), 0)
            txpre7 = z7.arrayCat(tx_cs.arraySlice(0, 7, n).subtract(tx_cs.arraySlice(0, 0, n - 7)).divide(7.0), 0)

            act = ws.multiply(txpre7.gte(5.0)).multiply(tx3d.gte(5.0))
            ex = act.multiply(p3d.gte(P3D_thr)).toFloat()
            ex_cs = z1.arrayCat(zG.arrayCat(ex, 0).arrayAccum(0, ee.Reducer.sum()), 0)
            is_pk = ex.multiply(ex_cs.arraySlice(0, G, n + G).subtract(ex_cs.arraySlice(0, 0, n)).lt(0.5))

            def _hw5_ant14(hot_bool: ee.Image) -> tuple[ee.Image, ee.Image]:
                hot = hot_bool.toFloat()
                hcs = z1.arrayCat(hot.arrayAccum(0, ee.Reducer.sum()), 0)
                r5 = z4.arrayCat(hcs.arraySlice(0, 5, n + 1).subtract(hcs.arraySlice(0, 0, n - 4)).gte(4.5), 0).toFloat()
                r5cs = z1.arrayCat(r5.arrayAccum(0, ee.Reducer.sum()), 0)
                hw5 = (
                    r5cs.arraySlice(0, 5, n + 1).subtract(r5cs.arraySlice(0, 0, n - 4)).gt(0.5)
                    .arrayCat(r5cs.arraySlice(0, n, n + 1).arrayRepeat(0, 4).subtract(r5cs.arraySlice(0, n - 4, n)).gt(0.5), 0)
                    .toFloat()
                )
                hw5cs = z1.arrayCat(hw5.arrayAccum(0, ee.Reducer.sum()), 0)
                ant14 = z16.arrayCat(hw5cs.arraySlice(0, 14, n - 2).subtract(hw5cs.arraySlice(0, 0, n - 16)).gt(0.5), 0).toFloat()
                return hw5, ant14

            h_thr = Wi_ee.matrixMultiply(H_vec).arrayProject([0])
            hw5_f, ant14_f = _hw5_ant14(tx.gt(h_thr))
            if is_hist:
                hw5_m, ant14_m = hw5_f, ant14_f
            else:
                f_thr = Wi_ee.matrixMultiply(F_vec).arrayProject([0])
                hw5_m, ant14_m = _hw5_ant14(tx.gt(f_thr))

            pk_yr = is_pk.multiply(iy_arr)
            def _asum(a: ee.Image, name: str) -> ee.Image:
                return a.arrayReduce(ee.Reducer.sum(), [0]).arrayGet([0]).rename(name)

            out_img = ee.Image.cat([
                _asum(pk_yr, "n_storms"),
                _asum(pk_yr.multiply(ant14_f), "n_cmp_fix"),
                _asum(pk_yr.multiply(ant14_m), "n_cmp_mov"),
                _asum(hw5_f.multiply(ws).multiply(iy_arr), "n_hw5_fix"),
                _asum(hw5_m.multiply(ws).multiply(iy_arr), "n_hw5_mov"),
                _asum(act.multiply(iy_arr), "n_act_days"),
            ])
            return (
                out_img.reduceRegions(collection=fc_pts, reducer=ee.Reducer.first(), scale=27830, crs=proj, tileScale=16)
                .select(["cell_id", "n_storms", "n_cmp_fix", "n_cmp_mov", "n_hw5_fix", "n_hw5_mov", "n_act_days"], retainGeometry=False)
                .getInfo()
            )

        res = gee_retry(_call, f"cmp_{model}_{pkey}_{c0}_{c1}")
        rows = []
        for f in res.get("features", []):
            p = f["properties"]
            rows.append({
                "model": model,
                "period_key": pkey,
                "scenario": scen,
                "c0": c0,
                "c1": c1,
                "cell_id": int(p["cell_id"]),
                "n_storms": float(p.get("n_storms") or 0.0),
                "n_cmp_fix": float(p.get("n_cmp_fix") or 0.0),
                "n_cmp_mov": float(p.get("n_cmp_mov") or 0.0),
                "n_hw5_fix": float(p.get("n_hw5_fix") or 0.0),
                "n_hw5_mov": float(p.get("n_hw5_mov") or 0.0),
                "n_act_days": float(p.get("n_act_days") or 0.0),
            })
        df = pl.DataFrame(rows).sort("cell_id")
        if df.height != len(packed_rows):
            raise RuntimeError(f"cmp_{model}_{pkey}_{c0}_{c1} returned {df.height} rows, expected {len(packed_rows)}")
        df.write_parquet(out_p, compression="zstd")
        return out_p

    done_counter = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for p in pool.map(_job, tasks):
            done_counter += 1
            if done_counter % 10 == 0 or done_counter == len(tasks):
                el = time.time() - t0
                rem = len(tasks) - done_counter
                rate = done_counter / max(el, 0.1)
                print(
                    f"  -> Pass 2 progress: {done_counter}/{len(tasks)} ({p.name}) "
                    f"[{el/60:.1f} min elapsed, ETA ~{(rem/max(rate,1e-6))/60:.1f} min]",
                    flush=True,
                )


def assemble_cmip6_lake_ensemble(
    selected_models: list[dict[str, Any]],
    lakes: pl.DataFrame,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """
    Merge all Pass 1A/1B/2 checkpoints at 0.25-deg cell level, apply Delta-Change bias
    correction onto Stage 1 ERA5-Land thermal baselines (T_proj = T_ERA5 + dT_GCM),
    compute decadal compound event frequencies & multipliers, map back to all 3,559 lakes,
    and validate historical CMIP6 frequency against observed ERA5-Land (2002-2024).
    """
    print("[Step 1D] Merging GEE CMIP6 checkpoints -> 3,559 global lakes + ERA5-Land validation...", flush=True)
    clim_parts = []
    cmp_parts = []
    p3d_parts = []

    for m_info in selected_models:
        model = m_info["model"]
        # P3d threshold
        p3d_m = (
            pl.concat([pl.read_parquet(CKPT_DIR / f"p3d90_{model}_{y0}_{y1}.parquet") for y0, y1 in [(1995, 1999), (2000, 2004), (2005, 2009), (2010, 2014)]])
            .group_by("cell_id")
            .agg([
                pl.col("p3d_p90_act").drop_nans().median().alias("p3d_act_med"),
                pl.col("p3d_p90_ws").median().alias("p3d_ws_med"),
            ])
            .with_columns([
                pl.lit(model).alias("model"),
                pl.when(pl.col("p3d_act_med").is_not_null() & pl.col("p3d_act_med").is_finite())
                .then(pl.col("p3d_act_med"))
                .otherwise(pl.col("p3d_ws_med"))
                .clip(MIN_STORM_P3D_MM, 5000.0)
                .alias("p3d_p90_hist_mm"),
            ])
            .select(["model", "cell_id", "p3d_p90_hist_mm"])
        )
        p3d_parts.append(p3d_m)

        for pkey, scen, p_y0, p_y1, _ in PERIOD_SPECS:
            c_df = pl.read_parquet(CKPT_DIR / f"clim_{model}_{pkey}.parquet").select([
                "model", "period_key", "scenario", "cell_id", "t_ann_c", "t_warm_c", "pr_ann_mm"
            ])
            clim_parts.append(c_df)

            ev_chunks = [
                pl.read_parquet(CKPT_DIR / f"cmp_{model}_{pkey}_{c0}_{min(p_y1, c0 + 4)}.parquet")
                for c0 in range(p_y0, p_y1 + 1, 5)
            ]
            ev_sum = (
                pl.concat(ev_chunks)
                .group_by(["model", "period_key", "scenario", "cell_id"])
                .agg([
                    pl.col("n_storms").sum().alias("n_storms_20yr"),
                    pl.col("n_cmp_fix").sum().alias("n_cmp_fix_20yr"),
                    pl.col("n_cmp_mov").sum().alias("n_cmp_mov_20yr"),
                    pl.col("n_hw5_fix").sum().alias("n_hw5_fix_20yr"),
                    pl.col("n_hw5_mov").sum().alias("n_hw5_mov_20yr"),
                    pl.col("n_act_days").sum().alias("n_act_days_20yr"),
                ])
                .with_columns([
                    (pl.col("n_storms_20yr") / 2.0).alias("f_storm_dec"),
                    (pl.col("n_cmp_fix_20yr") / 2.0).alias("f_cmp_fix_dec"),
                    (pl.col("n_cmp_mov_20yr") / 2.0).alias("f_cmp_mov_dec"),
                    (pl.col("n_hw5_fix_20yr") / 20.0).alias("hw5_days_fix_yr"),
                    (pl.col("n_hw5_mov_20yr") / 20.0).alias("hw5_days_mov_yr"),
                    (pl.col("n_act_days_20yr") / 20.0).alias("act_days_yr"),
                ])
            )
            cmp_parts.append(ev_sum)

    clim_all = pl.concat(clim_parts)
    cmp_all = pl.concat(cmp_parts)
    p3d_all = pl.concat(p3d_parts)

    cell_panel = clim_all.join(cmp_all, on=["model", "period_key", "scenario", "cell_id"], how="inner").join(
        p3d_all, on=["model", "cell_id"], how="left"
    )

    # Extract each GCM's historical baseline for Delta-Change and frequency ratio
    hist_base = (
        cell_panel.filter(pl.col("period_key") == "historical")
        .select([
            "model", "cell_id",
            pl.col("t_ann_c").alias("gcm_t_ann_hist_c"),
            pl.col("t_warm_c").alias("gcm_t_warm_hist_c"),
            pl.col("pr_ann_mm").alias("gcm_pr_ann_hist_mm"),
            pl.col("f_storm_dec").alias("gcm_f_storm_hist_dec"),
            pl.col("f_cmp_fix_dec").alias("gcm_f_cmp_hist_dec"),
            pl.col("hw5_days_fix_yr").alias("gcm_hw5_hist_yr"),
        ])
    )
    cell_panel = cell_panel.join(hist_base, on=["model", "cell_id"], how="left").with_columns([
        (pl.col("t_ann_c") - pl.col("gcm_t_ann_hist_c")).alias("delta_t_ann_c"),
        (pl.col("t_warm_c") - pl.col("gcm_t_warm_hist_c")).alias("delta_t_warm_c"),
        ((pl.col("pr_ann_mm") - pl.col("gcm_pr_ann_hist_mm")) / pl.col("gcm_pr_ann_hist_mm").clip(1.0, 1e9) * 100.0).alias("delta_pr_pct"),
        (pl.col("f_cmp_fix_dec") / pl.col("gcm_f_cmp_hist_dec").clip(0.5, 1e6)).alias("cmp_mult_fix_reg"),
        (pl.col("f_cmp_mov_dec") / pl.col("gcm_f_cmp_hist_dec").clip(0.5, 1e6)).alias("cmp_mult_mov_reg"),
    ])

    # Load observed ERA5-Land (2002-2024, 23 yr) historical event frequencies per lake from Stage 2
    era5_ev = (
        pl.scan_parquet(STAGE2_GRID_PATH)
        .filter(pl.col("in_p90_grid") == True)
        .group_by("Hylak_id")
        .agg([
            (pl.len().cast(pl.Float64) / 2.3).alias("era5_f_storm_dec"),
            (pl.col("is_compound_baseline").sum().cast(pl.Float64) / 2.3).alias("era5_f_cmp_dec"),
        ])
        .collect()
    )

    lakes_meta = lakes.select([
        "Hylak_id", "cell_id", "Lake_name", "Country", "Continent", "koppen_major",
        "Lake_type", "is_reservoir", "Lake_area", "Vol_total", "Depth_avg", "Res_time",
        "Elevation", "core_lon", "core_lat", "t_annual_mean_c", "t_warmest_mo_c", "p_annual_mm",
        "ws_nat_veg_frac", "ws_crop_frac", "ws_urban_frac", "ws_crop_urb", "ws_hft_09",
        "log_depth", "log_res_time",
    ]).join(era5_ev, on="Hylak_id", how="left").with_columns([
        pl.col("era5_f_storm_dec").fill_null(0.0),
        pl.col("era5_f_cmp_dec").fill_null(0.0),
    ])

    # Map unique 0.25-deg cells back to all 3,559 Hylak_id and apply Delta-Change bias correction
    lake_ens = (
        lakes_meta.join(cell_panel, on="cell_id", how="inner")
        .with_columns([
            (pl.col("t_annual_mean_c") + pl.col("delta_t_ann_c")).alias("t_ann_proj_c"),
            (pl.col("t_warmest_mo_c") + pl.col("delta_t_warm_c")).alias("t_warm_proj_c"),
        ])
        .sort(["model", "period_key", "Hylak_id"])
    )

    expected_rows = len(selected_models) * len(PERIOD_SPECS) * lakes.height
    if lake_ens.height != expected_rows:
        raise RuntimeError(f"Ensemble row mismatch: got {lake_ens.height:,}, expected {expected_rows:,}")

    lake_ens.write_parquet(ENSEMBLE_OUT, compression="zstd")
    print(f"  [OK] Saved {ENSEMBLE_OUT} ({lake_ens.height:,} rows, {ENSEMBLE_OUT.stat().st_size / 1e6:.2f} MB).", flush=True)

    # Validate CMIP6 historical (1995-2014) multi-model median vs ERA5-Land (2002-2024)
    hist_mmm = (
        lake_ens.filter(pl.col("period_key") == "historical")
        .group_by("Hylak_id")
        .agg([
            pl.col("f_storm_dec").median().alias("cmip6_f_storm_med"),
            pl.col("f_cmp_fix_dec").median().alias("cmip6_f_cmp_med"),
            pl.col("t_warm_c").median().alias("cmip6_twarm_raw_med"),
            pl.col("t_ann_c").median().alias("cmip6_tann_raw_med"),
            pl.col("era5_f_storm_dec").first(),
            pl.col("era5_f_cmp_dec").first(),
            pl.col("t_warmest_mo_c").first(),
            pl.col("t_annual_mean_c").first(),
        ])
    )
    val_stats = {
        "n_lakes": int(hist_mmm.height),
        "era5_mean_f_storm_dec": round(float(hist_mmm["era5_f_storm_dec"].mean()), 3),
        "cmip6_mmm_mean_f_storm_dec": round(float(hist_mmm["cmip6_f_storm_med"].mean()), 3),
        "era5_mean_f_cmp_dec": round(float(hist_mmm["era5_f_cmp_dec"].mean()), 3),
        "cmip6_mmm_mean_f_cmp_dec": round(float(hist_mmm["cmip6_f_cmp_med"].mean()), 3),
        "era5_median_f_cmp_dec": round(float(hist_mmm["era5_f_cmp_dec"].median()), 3),
        "cmip6_mmm_median_f_cmp_dec": round(float(hist_mmm["cmip6_f_cmp_med"].median()), 3),
        "f_storm_spatial_pearson_r": round(float(stats.pearsonr(hist_mmm["era5_f_storm_dec"], hist_mmm["cmip6_f_storm_med"]).statistic), 4),
        "f_storm_spatial_spearman_rho": round(float(stats.spearmanr(hist_mmm["era5_f_storm_dec"], hist_mmm["cmip6_f_storm_med"]).statistic), 4),
        "f_cmp_spatial_pearson_r": round(float(stats.pearsonr(hist_mmm["era5_f_cmp_dec"], hist_mmm["cmip6_f_cmp_med"]).statistic), 4),
        "f_cmp_spatial_spearman_rho": round(float(stats.spearmanr(hist_mmm["era5_f_cmp_dec"], hist_mmm["cmip6_f_cmp_med"]).statistic), 4),
        "t_warm_raw_pearson_r": round(float(stats.pearsonr(hist_mmm["t_warmest_mo_c"], hist_mmm["cmip6_twarm_raw_med"]).statistic), 4),
        "t_warm_raw_bias_c": round(float((hist_mmm["cmip6_twarm_raw_med"] - hist_mmm["t_warmest_mo_c"]).mean()), 3),
        "t_ann_raw_pearson_r": round(float(stats.pearsonr(hist_mmm["t_annual_mean_c"], hist_mmm["cmip6_tann_raw_med"]).statistic), 4),
        "t_ann_raw_bias_c": round(float((hist_mmm["cmip6_tann_raw_med"] - hist_mmm["t_annual_mean_c"]).mean()), 3),
    }
    print(
        f"  [Validation] Historical CMIP6 MMM vs ERA5-Land: f_storm mean={val_stats['cmip6_mmm_mean_f_storm_dec']} vs "
        f"{val_stats['era5_mean_f_storm_dec']}/dec (r={val_stats['f_storm_spatial_pearson_r']}); "
        f"f_cmp mean={val_stats['cmip6_mmm_mean_f_cmp_dec']} vs {val_stats['era5_mean_f_cmp_dec']}/dec "
        f"(rho={val_stats['f_cmp_spatial_spearman_rho']}); T_warm r={val_stats['t_warm_raw_pearson_r']}",
        flush=True,
    )
    return lake_ens, val_stats


# ---------------------------------------------------------------------------
# STEP 2 & 3: Coupled Stage 3B Response Models, Regime Crossing & Restoration
# ---------------------------------------------------------------------------
def fit_stage3b_coupled_response_models(
    t_warm_star: float,
) -> dict[str, Any]:
    """
    Fit the two coupled empirical response models directly on Stage 3B's exact pure-visible
    data (zero mock data) and extract 1,000 parameter draws for joint uncertainty propagation:
      1) Interval-censored Weibull AFT survival model (n=102,248 shocked storm events):
         Predicts lake-specific isolated recovery duration tau50_iso, compound duration
         tau50_cmp, and extra compound lag days Delta_tau50 = tau50_cmp - tau50_iso
         as a function of (T_warm, ws_nat_veg_frac, ws_crop_urb, is_reservoir, log_depth).
         Draws 1,000 parameter vectors from the fitted MLE covariance matrix.
      2) Panel B TWFE nonlinear thermal spline + anthropogenic buffer response (1,000 lake-block
         bootstraps): predicts single-event clarity lag deficit d_lag(T_warm, ws_nat_veg, ws_crop_urb).
    """
    print("\n[Step 2A] Fitting coupled Stage 3B Weibull AFT & Panel B response models (1,000 parameter draws)...", flush=True)
    t0 = time.time()
    rng = np.random.default_rng(PARAM_SEED)

    opt_enr, _ = s3b.run_module1_visible_calibration()
    _ev_grid, pa_pd, pb_pd, obs_enr, _yr_a_cols, yr_b_cols = s3b.build_enriched_stage3b_panels(opt_enr)
    lakes_meta = pl.read_parquet(STAGE1_LAKES_PATH).select(["Hylak_id", "t_warmest_mo_c", "ws_hft_09"]).to_pandas()

    # --- Model 1: Continuous Weibull AFT Survival Model (exact MLE + covariance) ---
    gdf = s3b.build_global_survival_table(obs_enr, pa_pd, "delta_zsd_vis_star")
    for col in ("t_warmest_mo_c", "ws_hft_09"):
        if col not in gdf.columns:
            gdf = gdf.merge(lakes_meta[["Hylak_id", col]], on="Hylak_id", how="left")
    gdf["twarm_c"] = gdf["t_warmest_mo_c"] - t_warm_star
    gdf["is_reservoir"] = (gdf["Lake_type"] == 2).astype(float)
    gdf["cmp_x_twarm"] = gdf["compound"] * gdf["twarm_c"]
    gdf["cmp_x_cropurb"] = gdf["compound"] * gdf["ws_crop_urb"]

    aft_covs = [
        "compound", "twarm_c", "ws_nat_veg_frac", "ws_crop_urb", "is_reservoir",
        "cmp_x_twarm", "cmp_x_cropurb",
        "log_p3d", "log_p_ante14", "log_depth", "year_c", "sin_doy", "cos_doy",
    ]
    sub_aft = gdf[["Hylak_id", "t_lower", "t_upper"] + aft_covs].replace([np.inf, -np.inf], np.nan).dropna(subset=["t_lower"] + aft_covs).copy()
    sub_aft["t_upper"] = gdf.loc[sub_aft.index, "t_upper"].to_numpy(dtype=np.float64)

    wf = WeibullAFTFitter(penalizer=0.01)
    wf.fit_interval_censoring(
        sub_aft[["t_lower", "t_upper"] + aft_covs],
        lower_bound_col="t_lower",
        upper_bound_col="t_upper",
        robust=False,
    )
    # Extract parameter vector and variance-covariance matrix (lambda_ covariates + Intercept + rho_ Intercept)
    aft_params = wf.params_
    aft_cov = wf.variance_matrix_
    param_names = list(aft_params.index)
    mu_vec = aft_params.to_numpy(dtype=np.float64)
    cov_mat = aft_cov.to_numpy(dtype=np.float64)
    # Ensure PSD for multivariate normal sampling
    eigvals, eigvecs = np.linalg.eigh(cov_mat)
    eigvals = np.maximum(eigvals, 1e-12)
    cov_psd = (eigvecs * eigvals) @ eigvecs.T
    aft_draws = rng.multivariate_normal(mu_vec, cov_psd, size=N_PARAM_DRAWS)  # (1000, P)

    # Nuissance covariate sample means (held fixed when projecting lake-specific recovery times)
    nuis_means = {c: float(sub_aft[c].mean()) for c in ["log_p3d", "log_p_ante14", "year_c", "sin_doy", "cos_doy"]}

    aft_summary_dict = {}
    for c in ["compound", "twarm_c", "ws_nat_veg_frac", "ws_crop_urb", "is_reservoir", "cmp_x_twarm", "cmp_x_cropurb", "log_depth"]:
        r = wf.summary.loc[("lambda_", c)]
        aft_summary_dict[c] = {
            "coef": round(float(r["coef"]), 6),
            "se": round(float(r["se(coef)"]), 6),
            "p": float(r["p"]),
            "exp_coef": round(float(r["exp(coef)"]), 5),
        }
    aft_summary_dict["rho_intercept"] = round(float(aft_params.loc[("rho_", "Intercept")]), 6)
    aft_summary_dict["lambda_intercept"] = round(float(aft_params.loc[("lambda_", "Intercept")]), 6)
    aft_summary_dict["n_events"] = int(len(sub_aft))
    aft_summary_dict["n_lakes"] = int(sub_aft["Hylak_id"].nunique())
    aft_summary_dict["aic"] = round(float(wf.AIC_), 2)

    print(
        f"  [OK] Weibull AFT (n={len(sub_aft):,}, {sub_aft['Hylak_id'].nunique():,} lakes): "
        f"cmp={aft_summary_dict['compound']['coef']:+.4f}, cmp*Tw={aft_summary_dict['cmp_x_twarm']['coef']:+.5f} (p={aft_summary_dict['cmp_x_twarm']['p']:.2e}), "
        f"veg={aft_summary_dict['ws_nat_veg_frac']['coef']:+.4f} (p={aft_summary_dict['ws_nat_veg_frac']['p']:.2e}), "
        f"cmp*cu={aft_summary_dict['cmp_x_cropurb']['coef']:+.4f}",
        flush=True,
    )

    # --- Model 2: Panel B Lake-Block Bootstrap Thermal Spline (1,000 draws) ---
    twfe_b = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols
    t_warm_grid = np.linspace(4.0, 38.0, 171)
    sp_tw = s3b._lake_block_bootstrap_spline(
        pb_pd, "d_lag_delta_zsd_vis_star", "t_warmest_mo_c", twfe_b, t_warm_grid, df_spline=4, n_boot=N_PARAM_DRAWS, seed=PARAM_SEED + 1
    )
    # Also compute lake-block bootstrap of Stage 3B watershed buffer contrast in warm regime
    pb_w = pb_pd[pb_pd["t_warmest_mo_c"] >= t_warm_star].copy()
    # Fit Panel A warm-regime buffer interaction (n=177k events, higher precision) for cross-check
    pa_w = pa_pd[pa_pd["t_warmest_mo_c"] >= t_warm_star].copy()
    pa_w["cmp"] = pa_w["is_compound_baseline"].astype(float)
    pa_w["tw_exc"] = pa_w["t_warmest_mo_c"] - t_warm_star
    pa_w["cmp_x_tw"] = pa_w["cmp"] * pa_w["tw_exc"]
    pa_w["cmp_x_veg"] = pa_w["cmp"] * pa_w["ws_nat_veg_frac"]
    pa_w["cmp_x_cu"] = pa_w["cmp"] * pa_w["ws_crop_urb"]
    twfe_a = ["log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + _yr_a_cols
    pa_buf_res = s3b.fit_within_lake_fe_ols(pa_w, "lag_vis_clarity_anom_mean", ["cmp", "cmp_x_tw", "cmp_x_veg", "cmp_x_cu"] + twfe_a)
    # 1,000 normal draws for Panel B/A buffer slope uncertainty
    cu_slope_hat = float(pa_buf_res["params"]["cmp_x_cu"]["coef"])
    cu_slope_se = float(pa_buf_res["params"]["cmp_x_cu"]["se"])
    veg_slope_hat = float(pa_buf_res["params"]["cmp_x_veg"]["coef"])
    veg_slope_se = float(pa_buf_res["params"]["cmp_x_veg"]["se"])
    pa_cu_draws = rng.normal(cu_slope_hat, cu_slope_se, size=N_PARAM_DRAWS)
    pa_veg_draws = rng.normal(veg_slope_hat, veg_slope_se, size=N_PARAM_DRAWS)

    print(f"  [OK] Panel B thermal spline (1,000 lake-block bootstraps) & Panel A buffer check ready [{time.time() - t0:.1f}s].", flush=True)

    return {
        "t_warm_star": t_warm_star,
        "aft_param_names": param_names,
        "aft_mu": mu_vec,
        "aft_draws": aft_draws,
        "aft_nuis_means": nuis_means,
        "aft_summary": aft_summary_dict,
        "tw_grid": t_warm_grid,
        "tw_curve_hat": sp_tw["curve_hat"],       # (171,)
        "tw_curves_boot": sp_tw["curves_boot"],   # (1000, 171)
        "pa_veg_hat": veg_slope_hat,
        "pa_veg_draws": pa_veg_draws,
        "pa_cu_hat": cu_slope_hat,
        "pa_cu_draws": pa_cu_draws,
        "pa_buf_summary": {
            "cmp_x_veg": pa_buf_res["params"]["cmp_x_veg"],
            "cmp_x_cu": pa_buf_res["params"]["cmp_x_cu"],
        },
    }


def predict_aft_tau50(
    param_mat: np.ndarray,
    param_names: list[tuple[str, str]],
    nuis_means: dict[str, float],
    t_warm: np.ndarray,
    ws_veg: np.ndarray,
    ws_cu: np.ndarray,
    is_res: np.ndarray,
    log_depth: np.ndarray,
    t_warm_star: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized Weibull AFT median recovery time prediction across D parameter draws x N lakes.
    param_mat: (D, P) or (1, P)
    lake arrays: (N,)
    Returns: (tau50_iso, tau50_cmp, delta_tau50) each of shape (D, N) in days.
    """
    idx = {name: i for i, name in enumerate(param_names)}
    lam_int = param_mat[:, idx[("lambda_", "Intercept")]][:, None]
    rho_int = param_mat[:, idx[("rho_", "Intercept")]][:, None]
    rho = np.exp(rho_int)
    ln2_pow = np.power(np.log(2.0), 1.0 / rho)  # (D, 1)

    # Constant nuisance contribution
    nuis_lin = np.zeros((param_mat.shape[0], 1), dtype=np.float64)
    for k, v in nuis_means.items():
        nuis_lin += param_mat[:, idx[("lambda_", k)]][:, None] * v

    tw_c = (t_warm - t_warm_star)[None, :]
    veg = ws_veg[None, :]
    cu = ws_cu[None, :]
    res = is_res[None, :]
    ldep = log_depth[None, :]

    lin_iso = (
        lam_int + nuis_lin
        + param_mat[:, idx[("lambda_", "twarm_c")]][:, None] * tw_c
        + param_mat[:, idx[("lambda_", "ws_nat_veg_frac")]][:, None] * veg
        + param_mat[:, idx[("lambda_", "ws_crop_urb")]][:, None] * cu
        + param_mat[:, idx[("lambda_", "is_reservoir")]][:, None] * res
        + param_mat[:, idx[("lambda_", "log_depth")]][:, None] * ldep
    )
    cmp_add = (
        param_mat[:, idx[("lambda_", "compound")]][:, None]
        + param_mat[:, idx[("lambda_", "cmp_x_twarm")]][:, None] * tw_c
        + param_mat[:, idx[("lambda_", "cmp_x_cropurb")]][:, None] * cu
    )
    # Clamp log-scale extremes to physical [1, 180] days to prevent extrapolation explosion
    tau_iso = np.clip(np.exp(lin_iso) * ln2_pow, 1.0, 180.0)
    tau_cmp = np.clip(np.exp(lin_iso + cmp_add) * ln2_pow, 1.0, 180.0)
    delta_tau = np.maximum(0.0, tau_cmp - tau_iso)
    return tau_iso, tau_cmp, delta_tau


def build_bounded_restoration_states(lakes_df: pl.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """
    Construct realistic, bounded watershed ecological buffer restoration counterfactuals
    (strictly avoiding unrealistic 100% deforestation/cropland elimination):
      - Target disturbed basins: ws_nat_veg_frac < 0.85 OR ws_crop_urb >= 0.10 OR is_reservoir == 1
      - BAU: observed ws_nat_veg_frac & ws_crop_urb
      - Scenario R1 (Moderate Riparian/Hillslope Buffer): +10 pp ws_nat_veg_frac (capped at 0.90),
        proportionally reducing marginal cropland/unbuffered disturbance (floor 0.02 if currently > 0.02).
      - Scenario R2 (High-Standard Ecological Redline): +20 pp ws_nat_veg_frac (capped at 0.90),
        AND curbing high-disturbance ws_crop_urb down to at most the same Koppen climate-zone median
        (or proportional reduction, whichever achieves greater bounded reduction).
    """
    veg0 = lakes_df["ws_nat_veg_frac"].fill_null(0.5).to_numpy().astype(np.float64)
    cu0 = lakes_df["ws_crop_urb"].fill_null(0.0).to_numpy().astype(np.float64)
    is_res = lakes_df["is_reservoir"].to_numpy().astype(np.int8)
    koppen = lakes_df["koppen_major"].to_list()

    # Target mask: disturbed anthropogenic basins & reservoirs
    is_target = (veg0 < 0.85) | (cu0 >= 0.10) | (is_res == 1)

    # Koppen-zone median ws_crop_urb and 75th-percentile natural ceiling
    kp_cu_med: dict[str, float] = {}
    kp_veg_ceil: dict[str, float] = {}
    for kp in set(koppen):
        m = np.array([k == kp for k in koppen])
        kp_cu_med[kp] = float(np.nanmedian(cu0[m]))
        kp_veg_ceil[kp] = float(min(0.90, max(0.85, np.nanpercentile(veg0[m], 75))))
    ceil_arr = np.array([kp_veg_ceil[k] for k in koppen], dtype=np.float64)
    cu_med_arr = np.array([kp_cu_med[k] for k in koppen], dtype=np.float64)

    # Scenario R1: +10 pp natural vegetation (capped at regional ceiling <= 0.90)
    veg_r1 = veg0.copy()
    cu_r1 = cu0.copy()
    dveg_r1 = np.where(is_target, np.maximum(0.0, np.minimum(veg0 + 0.10, ceil_arr) - veg0), 0.0)
    veg_r1 = veg0 + dveg_r1
    # Proportional reduction in marginal cropland/urban disturbance
    non_veg0 = np.maximum(1.0 - veg0, 0.05)
    cu_share = np.clip(cu0 / non_veg0, 0.0, 1.0)
    cu_floor = np.minimum(cu0, 0.02)
    cu_r1 = np.where(is_target, np.maximum(cu_floor, cu0 - dveg_r1 * cu_share), cu0)

    # Scenario R2: +20 pp natural vegetation (capped at 0.90) + Koppen-median disturbance cap
    veg_r2 = veg0.copy()
    cu_r2 = cu0.copy()
    dveg_r2 = np.where(is_target, np.maximum(0.0, np.minimum(veg0 + 0.20, 0.90) - veg0), 0.0)
    veg_r2 = veg0 + dveg_r2
    cu_prop_r2 = np.maximum(cu_floor, cu0 - dveg_r2 * cu_share)
    cu_cap_r2 = np.minimum(cu0, cu_med_arr)
    cu_r2 = np.where(is_target, np.minimum(cu_prop_r2, cu_cap_r2), cu0)

    return {
        "is_target": is_target,
        "BAU": {"veg": veg0, "cu": cu0},
        "R1": {"veg": veg_r1, "cu": cu_r1, "dveg": dveg_r1, "dcu": cu0 - cu_r1},
        "R2": {"veg": veg_r2, "cu": cu_r2, "dveg": dveg_r2, "dcu": cu0 - cu_r2},
    }


def run_step2_and_step3_analysis(
    lake_ens: pl.DataFrame,
    lakes: pl.DataFrame,
    selected_models: list[dict[str, Any]],
    s3b_stats: dict[str, Any],
    models_fit: dict[str, Any],
    val_stats: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, pl.DataFrame]]:
    """
    Step 2: Regime-crossing hotspot identification (T_warm* = 14.75 C [12.53-17.15 C] primary,
            T_ann* = 10.82 C parallel check) + cumulative lag burden across all 10 GCMs.
    Step 3: Bounded restoration scenarios (R1, R2) + joint 10-GCM x 1,000 Stage 3B parameter
            uncertainty propagation.
    """
    print("\n[Step 2 & 3] Quantifying regime-crossing hotspots, cumulative lag burden & R1/R2 restoration offset...", flush=True)
    t0 = time.time()

    tw_star = float(s3b_stats["module3_thresholds_h2_reservoir"]["thermal_regime_thresholds"]["t_warmest_mo_c"]["vis"]["gam_zero_crossing"])
    tw_ci = s3b_stats["module3_thresholds_h2_reservoir"]["thermal_regime_thresholds"]["t_warmest_mo_c"]["vis"]["gam_zero_crossing_boot_ci95"]
    ta_star = float(s3b_stats["module3_thresholds_h2_reservoir"]["thermal_regime_thresholds"]["t_annual_mean_c"]["vis"]["gam_zero_crossing"])
    print(f"  Thresholds anchored from Stage 3B: T_warm* = {tw_star:.2f} C (95% CI {tw_ci}), T_ann* = {ta_star:.2f} C", flush=True)

    model_names = [m["model"] for m in selected_models]
    n_models = len(model_names)
    lakes_sorted = lakes.sort("Hylak_id")
    n_lakes = lakes_sorted.height
    hids = lakes_sorted["Hylak_id"].to_numpy()
    t_warm_hist = lakes_sorted["t_warmest_mo_c"].to_numpy().astype(np.float64)
    t_ann_hist = lakes_sorted["t_annual_mean_c"].to_numpy().astype(np.float64)
    lake_area = lakes_sorted["Lake_area"].fill_null(0.0).to_numpy().astype(np.float64)
    lake_vol = lakes_sorted["Vol_total"].fill_null(0.0).to_numpy().astype(np.float64)  # mcm -> km3 divide by 1000
    is_res = lakes_sorted["is_reservoir"].to_numpy().astype(np.float64)
    log_depth = lakes_sorted["log_depth"].to_numpy().astype(np.float64)
    continents = lakes_sorted["Continent"].to_numpy()
    koppen = lakes_sorted["koppen_major"].to_numpy()
    lats = lakes_sorted["core_lat"].to_numpy().astype(np.float64)
    elevs = lakes_sorted["Elevation"].fill_null(0.0).to_numpy().astype(np.float64)

    rest_states = build_bounded_restoration_states(lakes_sorted)
    is_target = rest_states["is_target"]

    # Reshape ensemble arrays into (M, N) per period_key
    ens_mats: dict[str, dict[str, np.ndarray]] = {}
    for pkey, _, _, _, _ in PERIOD_SPECS:
        sub = lake_ens.filter(pl.col("period_key") == pkey).sort(["model", "Hylak_id"])
        ens_mats[pkey] = {}
        for col in [
            "t_warm_proj_c", "t_ann_proj_c", "delta_t_warm_c", "delta_t_ann_c",
            "f_storm_dec", "f_cmp_fix_dec", "f_cmp_mov_dec", "hw5_days_fix_yr", "hw5_days_mov_yr", "act_days_yr",
        ]:
            ens_mats[pkey][col] = sub[col].to_numpy().reshape(n_models, n_lakes).astype(np.float64)

    # --- STEP 2A: Regime-Crossing Trajectory Classification ---
    hist_warm_tw = t_warm_hist >= tw_star
    hist_cold_tw = ~hist_warm_tw
    hist_warm_ta = t_ann_hist >= ta_star
    hist_cold_ta = ~hist_warm_ta

    regime_crossing_stats: dict[str, Any] = {
        "primary_threshold_t_warm_star_c": round(tw_star, 3),
        "primary_threshold_ci95_c": [round(float(tw_ci[0]), 3), round(float(tw_ci[1]), 3)],
        "parallel_threshold_t_ann_star_c": round(ta_star, 3),
        "historical_baseline_counts": {
            "n_total": int(n_lakes),
            "n_warm_tw": int(hist_warm_tw.sum()),
            "n_cold_tw": int(hist_cold_tw.sum()),
            "area_km2_warm_tw": round(float(lake_area[hist_warm_tw].sum()), 1),
            "area_km2_cold_tw": round(float(lake_area[hist_cold_tw].sum()), 1),
            "vol_km3_warm_tw": round(float(lake_vol[hist_warm_tw].sum() / 1000.0), 2),
            "vol_km3_cold_tw": round(float(lake_vol[hist_cold_tw].sum() / 1000.0), 2),
            "n_warm_ta": int(hist_warm_ta.sum()),
            "n_cold_ta": int(hist_cold_ta.sum()),
        },
        "by_period": {},
    }

    flip_prob_by_period: dict[str, np.ndarray] = {}
    for pkey in ["ssp245_mid", "ssp245_end", "ssp585_mid", "ssp585_end"]:
        tw_proj = ens_mats[pkey]["t_warm_proj_c"]  # (M, N)
        ta_proj = ens_mats[pkey]["t_ann_proj_c"]

        flipped_tw_m = (hist_cold_tw[None, :]) & (tw_proj >= tw_star)      # (M, N)
        flipped_tw_lo = (t_warm_hist[None, :] < tw_ci[0]) & (tw_proj >= tw_ci[0])
        flipped_tw_hi = (t_warm_hist[None, :] < tw_ci[1]) & (tw_proj >= tw_ci[1])
        flipped_ta_m = (hist_cold_ta[None, :]) & (ta_proj >= ta_star)

        flip_prob = flipped_tw_m.mean(axis=0)  # fraction of 10 GCMs flipping each lake
        flip_prob_by_period[pkey] = flip_prob
        hc_flip = flip_prob >= 0.75  # >=75% model agreement (>=8/10 GCMs)
        rem_cold = hist_cold_tw & (flip_prob < 0.50)

        n_flip_per_m = flipped_tw_m.sum(axis=1)
        n_flip_ta_per_m = flipped_ta_m.sum(axis=1)
        area_flip_per_m = (flipped_tw_m * lake_area[None, :]).sum(axis=1)
        vol_flip_per_m = (flipped_tw_m * lake_vol[None, :]).sum(axis=1) / 1000.0

        # Per-continent breakdown of >=75% high-confidence newly flipped lakes
        cont_break = {}
        for ct in sorted(set(continents)):
            mc = (continents == ct)
            cont_break[str(ct)] = {
                "n_total": int(mc.sum()),
                "n_hist_cold": int((mc & hist_cold_tw).sum()),
                "n_hc_flipped": int((mc & hc_flip).sum()),
                "pct_of_cold_flipped": round(float(100.0 * (mc & hc_flip).sum() / max(1, (mc & hist_cold_tw).sum())), 2),
                "area_km2_hc_flipped": round(float(lake_area[mc & hc_flip].sum()), 1),
            }

        # Elevation band breakdown (highlighting high-mountain / alpine transition zones)
        elev_bands = [
            ("<500 m", (elevs < 500)),
            ("500-1500 m", (elevs >= 500) & (elevs < 1500)),
            ("1500-3000 m", (elevs >= 1500) & (elevs < 3000)),
            (">=3000 m (High-Mountain)", (elevs >= 3000)),
        ]
        elev_break = {}
        for elab, em in elev_bands:
            elev_break[elab] = {
                "n_total": int(em.sum()),
                "n_hist_cold": int((em & hist_cold_tw).sum()),
                "n_hc_flipped": int((em & hc_flip).sum()),
                "pct_of_cold_flipped": round(float(100.0 * (em & hc_flip).sum() / max(1, (em & hist_cold_tw).sum())), 2),
            }

        regime_crossing_stats["by_period"][pkey] = {
            "delta_t_warm_global_median_c": round(float(np.median(ens_mats[pkey]["delta_t_warm_c"].mean(axis=1))), 3),
            "delta_t_warm_global_iqr_c": [
                round(float(np.percentile(ens_mats[pkey]["delta_t_warm_c"].mean(axis=1), 25)), 3),
                round(float(np.percentile(ens_mats[pkey]["delta_t_warm_c"].mean(axis=1), 75)), 3),
            ],
            "delta_t_ann_global_median_c": round(float(np.median(ens_mats[pkey]["delta_t_ann_c"].mean(axis=1))), 3),
            "n_flipped_tw_gcm_median": int(round(float(np.median(n_flip_per_m)))),
            "n_flipped_tw_gcm_iqr": [int(round(float(np.percentile(n_flip_per_m, 25)))), int(round(float(np.percentile(n_flip_per_m, 75))))],
            "n_flipped_tw_gcm_p10_p90": [int(round(float(np.percentile(n_flip_per_m, 10)))), int(round(float(np.percentile(n_flip_per_m, 90))))],
            "n_flipped_tw_ci95_thresh_bounds_mmm": [
                int(round(float(np.median(flipped_tw_lo.sum(axis=1))))),
                int(round(float(np.median(flipped_tw_hi.sum(axis=1))))),
            ],
            "n_hc_flipped_ge75pct_gcm": int(hc_flip.sum()),
            "pct_of_cold_hc_flipped": round(float(100.0 * hc_flip.sum() / max(1, hist_cold_tw.sum())), 2),
            "pct_of_global_hc_flipped": round(float(100.0 * hc_flip.sum() / n_lakes), 2),
            "area_km2_hc_flipped": round(float(lake_area[hc_flip].sum()), 1),
            "vol_km3_hc_flipped": round(float(lake_vol[hc_flip].sum() / 1000.0), 2),
            "area_km2_flipped_gcm_median": round(float(np.median(area_flip_per_m)), 1),
            "vol_km3_flipped_gcm_median": round(float(np.median(vol_flip_per_m)), 2),
            "n_remaining_cold_lt50pct_gcm": int(rem_cold.sum()),
            "n_flipped_t_ann_parallel_gcm_median": int(round(float(np.median(n_flip_ta_per_m)))),
            "n_flipped_t_ann_parallel_hc_ge75pct": int((flipped_ta_m.mean(axis=0) >= 0.75).sum()),
            "by_continent_hc_flipped": cont_break,
            "by_elevation_hc_flipped": elev_break,
        }
        print(
            f"  [Regime Crossing {pkey:10s}] dT_warm=+{regime_crossing_stats['by_period'][pkey]['delta_t_warm_global_median_c']:.2f} C | "
            f"Newly flipped (T_warm*): MMM={regime_crossing_stats['by_period'][pkey]['n_flipped_tw_gcm_median']} "
            f"(p10-p90 {regime_crossing_stats['by_period'][pkey]['n_flipped_tw_gcm_p10_p90']}), "
            f"High-conf (>=75% GCMs)={hc_flip.sum()} ({regime_crossing_stats['by_period'][pkey]['pct_of_cold_hc_flipped']}% of cold lakes, "
            f"{lake_area[hc_flip].sum():,.0f} km2, {lake_vol[hc_flip].sum()/1000:,.1f} km3) | "
            f"Parallel T_ann* MMM={regime_crossing_stats['by_period'][pkey]['n_flipped_t_ann_parallel_gcm_median']}",
            flush=True,
        )

    # --- STEP 2B & STEP 3: Cumulative Lag Burden & Bounded Restoration Uncertainty Propagation ---
    # Joint propagation: M = 10 GCMs x D = 1,000 Stage 3B parameter draws -> (M, D) global/group aggregates!
    aft_draws = models_fit["aft_draws"]        # (D, P)
    aft_mu = models_fit["aft_mu"][None, :]     # (1, P)
    aft_pnames = models_fit["aft_param_names"]
    aft_nuis = models_fit["aft_nuis_means"]
    tw_grid = models_fit["tw_grid"]
    tw_curves_boot = models_fit["tw_curves_boot"]  # (D, G)
    tw_curve_hat = models_fit["tw_curve_hat"]      # (G,)
    pa_veg_draws = models_fit["pa_veg_draws"]      # (D,)
    pa_cu_draws = models_fit["pa_cu_draws"]        # (D,)

    # Helper: compute clarity deficit (D, N) from spline + watershed buffer shift
    def _clarity_deficit_draws(t_warm_arr: np.ndarray, dveg_arr: np.ndarray, dcu_arr: np.ndarray) -> np.ndarray:
        # Interpolate all D bootstrap thermal curves at lake temperatures t_warm_arr (clamped to grid)
        tc = np.clip(t_warm_arr, tw_grid[0], tw_grid[-1])
        # Vectorized linear interpolation along grid
        idx_hi = np.searchsorted(tw_grid, tc, side="right").clip(1, len(tw_grid) - 1)
        idx_lo = idx_hi - 1
        w = (tc - tw_grid[idx_lo]) / (tw_grid[idx_hi] - tw_grid[idx_lo])
        eff = tw_curves_boot[:, idx_lo] * (1.0 - w[None, :]) + tw_curves_boot[:, idx_hi] * w[None, :]
        # Restoration shifts clarity positively (reduces negative deficit): +beta_veg * dveg - beta_cu * dcu
        # Note: beta_veg > 0 (more veg = less negative deficit), beta_cu < 0 (less crop/urb = less negative deficit)
        eff_rest = eff + pa_veg_draws[:, None] * dveg_arr[None, :] - pa_cu_draws[:, None] * dcu_arr[None, :]
        return np.maximum(0.0, -eff_rest)  # positive clarity deficit magnitude (SD units)

    # Groups to summarize: Global_All, Target_Disturbed, Persistent_Vulnerable, Newly_Flipped_SSP585_End, Reservoirs, Natural_Lakes
    hc_flip_585 = flip_prob_by_period["ssp585_end"] >= 0.75
    hc_flip_245 = flip_prob_by_period["ssp245_end"] >= 0.75
    group_masks = {
        "Global_All": np.ones(n_lakes, dtype=bool),
        "Target_Disturbed": is_target,
        "Warm_And_Flipped_Target": is_target & (hist_warm_tw | hc_flip_585),
        "Persistent_Vulnerable": hist_warm_tw,
        "Newly_Flipped_SSP585_End": hc_flip_585,
        "Newly_Flipped_SSP245_End": hc_flip_245,
        "Reservoirs": is_res == 1.0,
        "Natural_Lakes": is_res == 0.0,
    }

    # Storage: results[period_key][policy][metric][group] = (M, D) array
    metrics_list = [
        "extra_lag_lakedays_fix",   # f_cmp_fix * delta_tau50 (primary extra compound lag burden)
        "extra_lag_lakedays_mov",   # f_cmp_mov * delta_tau50 (moving temperature threshold)
        "cmp_tot_lakedays_fix",     # f_cmp_fix * tau50_cmp
        "all_storm_lakedays_fix",   # (f_storm - f_cmp_fix)*tau50_iso + f_cmp_fix*tau50_cmp
        "clarity_deficit_fix",      # f_cmp_fix * max(0, -DeltaZ_lag)
    ]
    agg_store: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
    # Also store per-lake point-estimate burden (M, N) under BAU for map & timeseries exports
    lake_extra_lag_bau: dict[str, np.ndarray] = {}
    lake_clarity_def_bau: dict[str, np.ndarray] = {}
    lake_dtau50_bau: dict[str, np.ndarray] = {}

    for pkey, _, _, _, _ in PERIOD_SPECS:
        agg_store[pkey] = {}
        policies_to_run = ["BAU"] if pkey == "historical" else ["BAU", "R1", "R2"]
        for pol in policies_to_run:
            agg_store[pkey][pol] = {
                met: {g: np.zeros((n_models, N_PARAM_DRAWS), dtype=np.float64) for g in group_masks}
                for met in metrics_list
            }
        lake_extra_lag_bau[pkey] = np.zeros((n_models, n_lakes), dtype=np.float64)
        lake_clarity_def_bau[pkey] = np.zeros((n_models, n_lakes), dtype=np.float64)
        lake_dtau50_bau[pkey] = np.zeros((n_models, n_lakes), dtype=np.float64)

        for mi in range(n_models):
            tw_m = ens_mats[pkey]["t_warm_proj_c"][mi]
            f_st_m = ens_mats[pkey]["f_storm_dec"][mi]
            f_cf_m = ens_mats[pkey]["f_cmp_fix_dec"][mi]
            f_cm_m = ens_mats[pkey]["f_cmp_mov_dec"][mi]
            f_iso_m = np.maximum(0.0, f_st_m - f_cf_m)

            # Point-estimate BAU per-lake metrics
            _, _, dt_pt = predict_aft_tau50(
                aft_mu, aft_pnames, aft_nuis, tw_m,
                rest_states["BAU"]["veg"], rest_states["BAU"]["cu"], is_res, log_depth, tw_star
            )
            lake_dtau50_bau[pkey][mi] = dt_pt[0]
            lake_extra_lag_bau[pkey][mi] = f_cf_m * dt_pt[0]
            c_def_pt = np.maximum(0.0, -np.interp(np.clip(tw_m, tw_grid[0], tw_grid[-1]), tw_grid, tw_curve_hat))
            lake_clarity_def_bau[pkey][mi] = f_cf_m * c_def_pt

            for pol in policies_to_run:
                veg_p = rest_states[pol]["veg"]
                cu_p = rest_states[pol]["cu"]
                dveg_p = np.zeros(n_lakes) if pol == "BAU" else rest_states[pol]["dveg"]
                dcu_p = np.zeros(n_lakes) if pol == "BAU" else rest_states[pol]["dcu"]

                tau_iso, tau_cmp, dtau = predict_aft_tau50(
                    aft_draws, aft_pnames, aft_nuis, tw_m, veg_p, cu_p, is_res, log_depth, tw_star
                )  # (D, N)
                cdef = _clarity_deficit_draws(tw_m, dveg_p, dcu_p)  # (D, N)

                b_ex_fix = dtau * f_cf_m[None, :]
                b_ex_mov = dtau * f_cm_m[None, :]
                b_ct_fix = tau_cmp * f_cf_m[None, :]
                b_as_fix = tau_iso * f_iso_m[None, :] + tau_cmp * f_cf_m[None, :]
                b_cl_fix = cdef * f_cf_m[None, :]

                for gname, gmask in group_masks.items():
                    agg_store[pkey][pol]["extra_lag_lakedays_fix"][gname][mi] = b_ex_fix[:, gmask].sum(axis=1)
                    agg_store[pkey][pol]["extra_lag_lakedays_mov"][gname][mi] = b_ex_mov[:, gmask].sum(axis=1)
                    agg_store[pkey][pol]["cmp_tot_lakedays_fix"][gname][mi] = b_ct_fix[:, gmask].sum(axis=1)
                    agg_store[pkey][pol]["all_storm_lakedays_fix"][gname][mi] = b_as_fix[:, gmask].sum(axis=1)
                    agg_store[pkey][pol]["clarity_deficit_fix"][gname][mi] = b_cl_fix[:, gmask].sum(axis=1)

    print(f"  [OK] Joint 10-GCM x 1,000-draw uncertainty propagation complete [{time.time() - t0:.1f}s].", flush=True)

    # Summarize frequency surges, burden multipliers, and restoration offset fractions
    def _summ_md(arr_md: np.ndarray) -> dict[str, Any]:
        # arr_md: (M, D)
        gcm_meds = np.median(arr_md, axis=1)  # (M,) across Stage 3B draws -> isolates GCM spread
        flat = arr_md.ravel()                 # (M*D,) joint uncertainty
        return {
            "median": round(float(np.median(flat)), 2),
            "gcm_median_of_medians": round(float(np.median(gcm_meds)), 2),
            "gcm_iqr": [round(float(np.percentile(gcm_meds, 25)), 2), round(float(np.percentile(gcm_meds, 75)), 2)],
            "gcm_p10_p90": [round(float(np.percentile(gcm_meds, 10)), 2), round(float(np.percentile(gcm_meds, 90)), 2)],
            "joint_iqr": [round(float(np.percentile(flat, 25)), 2), round(float(np.percentile(flat, 75)), 2)],
            "joint_p10_p90": [round(float(np.percentile(flat, 10)), 2), round(float(np.percentile(flat, 90)), 2)],
            "joint_ci95": [round(float(np.percentile(flat, 2.5)), 2), round(float(np.percentile(flat, 97.5)), 2)],
        }

    # 1. Frequency Surge Summary (Fixed vs Moving Thresholds)
    freq_summary: dict[str, Any] = {}
    hist_f_cf = ens_mats["historical"]["f_cmp_fix_dec"]  # (M, N)
    hist_f_st = ens_mats["historical"]["f_storm_dec"]
    hist_hw5 = ens_mats["historical"]["hw5_days_fix_yr"]

    for pkey, _, _, _, _ in PERIOD_SPECS:
        f_cf = ens_mats[pkey]["f_cmp_fix_dec"]
        f_cm = ens_mats[pkey]["f_cmp_mov_dec"]
        f_st = ens_mats[pkey]["f_storm_dec"]
        hw_f = ens_mats[pkey]["hw5_days_fix_yr"]
        hw_m = ens_mats[pkey]["hw5_days_mov_yr"]
        freq_summary[pkey] = {}
        for gname, gmask in group_masks.items():
            sum_cf_m = f_cf[:, gmask].mean(axis=1)
            sum_cm_m = f_cm[:, gmask].mean(axis=1)
            sum_st_m = f_st[:, gmask].mean(axis=1)
            sum_h_cf_m = hist_f_cf[:, gmask].mean(axis=1)
            mult_fix_m = sum_cf_m / np.maximum(sum_h_cf_m, 1e-6)
            mult_mov_m = sum_cm_m / np.maximum(sum_h_cf_m, 1e-6)
            freq_summary[pkey][gname] = {
                "f_storm_mean_dec_med": round(float(np.median(sum_st_m)), 3),
                "f_cmp_fix_mean_dec_med": round(float(np.median(sum_cf_m)), 3),
                "f_cmp_fix_mean_dec_p10_p90": [round(float(np.percentile(sum_cf_m, 10)), 3), round(float(np.percentile(sum_cf_m, 90)), 3)],
                "f_cmp_mov_mean_dec_med": round(float(np.median(sum_cm_m)), 3),
                "mult_fix_med": round(float(np.median(mult_fix_m)), 3),
                "mult_fix_iqr": [round(float(np.percentile(mult_fix_m, 25)), 3), round(float(np.percentile(mult_fix_m, 75)), 3)],
                "mult_fix_p10_p90": [round(float(np.percentile(mult_fix_m, 10)), 3), round(float(np.percentile(mult_fix_m, 90)), 3)],
                "mult_mov_med": round(float(np.median(mult_mov_m)), 3),
                "mult_mov_p10_p90": [round(float(np.percentile(mult_mov_m, 10)), 3), round(float(np.percentile(mult_mov_m, 90)), 3)],
                "hw5_days_fix_yr_med": round(float(np.median(hw_f[:, gmask].mean(axis=1))), 2),
                "hw5_days_mov_yr_med": round(float(np.median(hw_m[:, gmask].mean(axis=1))), 2),
            }

    # 2. Cumulative Burden & Risk Jump Multiplier Summary
    burden_summary: dict[str, Any] = {}
    ts_plot_rows: list[dict[str, Any]] = []

    for pkey, scen, y0, y1, _ in PERIOD_SPECS:
        burden_summary[pkey] = {}
        for met in metrics_list:
            burden_summary[pkey][met] = {}
            for gname in group_masks:
                cur = agg_store[pkey]["BAU"][met][gname]
                base = agg_store["historical"]["BAU"][met][gname]
                ratio = cur / np.maximum(base, 1e-6)
                s_abs = _summ_md(cur)
                s_rat = _summ_md(ratio)
                burden_summary[pkey][met][gname] = {
                    "absolute": s_abs,
                    "ratio_vs_hist": s_rat,
                    "per_lake_median": round(float(s_abs["median"] / max(1, int(group_masks[gname].sum()))), 4),
                }
                if met in ("extra_lag_lakedays_fix", "extra_lag_lakedays_mov", "all_storm_lakedays_fix", "clarity_deficit_fix"):
                    ts_plot_rows.append({
                        "period_key": pkey,
                        "scenario": scen,
                        "mid_year": int((y0 + y1) // 2),
                        "metric": met,
                        "group": gname,
                        "n_lakes": int(group_masks[gname].sum()),
                        "median": s_abs["median"],
                        "gcm_p25": s_abs["gcm_iqr"][0],
                        "gcm_p75": s_abs["gcm_iqr"][1],
                        "gcm_p10": s_abs["gcm_p10_p90"][0],
                        "gcm_p90": s_abs["gcm_p10_p90"][1],
                        "joint_p10": s_abs["joint_p10_p90"][0],
                        "joint_p90": s_abs["joint_p10_p90"][1],
                        "ratio_median": s_rat["median"],
                        "ratio_gcm_p10": s_rat["gcm_p10_p90"][0],
                        "ratio_gcm_p90": s_rat["gcm_p10_p90"][1],
                        "per_lake_median": round(float(s_abs["median"] / max(1, int(group_masks[gname].sum()))), 4),
                    })

    # 3. Restoration Offset Summary (R1 & R2 + Emissions Mitigation Synergy)
    restoration_summary: dict[str, Any] = {
        "target_basin_definition": "ws_nat_veg_frac < 0.85 OR ws_crop_urb >= 0.10 OR is_reservoir == 1",
        "n_target_lakes": int(is_target.sum()),
        "n_warm_and_flipped_target_lakes": int(group_masks["Warm_And_Flipped_Target"].sum()),
        "mean_dveg_r1_target_pp": round(float(rest_states["R1"]["dveg"][is_target].mean() * 100.0), 2),
        "mean_dveg_r2_target_pp": round(float(rest_states["R2"]["dveg"][is_target].mean() * 100.0), 2),
        "mean_dcu_r1_target_pp": round(float(rest_states["R1"]["dcu"][is_target].mean() * 100.0), 2),
        "mean_dcu_r2_target_pp": round(float(rest_states["R2"]["dcu"][is_target].mean() * 100.0), 2),
        "scenarios": {},
        "mitigation_vs_restoration_synergy": {},
    }
    offset_plot_rows: list[dict[str, Any]] = []

    for pkey in ["ssp245_mid", "ssp245_end", "ssp585_mid", "ssp585_end"]:
        restoration_summary["scenarios"][pkey] = {}
        for pol in ["R1", "R2"]:
            restoration_summary["scenarios"][pkey][pol] = {}
            for met in ["extra_lag_lakedays_fix", "all_storm_lakedays_fix", "clarity_deficit_fix"]:
                restoration_summary["scenarios"][pkey][pol][met] = {}
                for gname in ["Global_All", "Target_Disturbed", "Warm_And_Flipped_Target", "Reservoirs"]:
                    b_hist = agg_store["historical"]["BAU"][met][gname]
                    b_bau = agg_store[pkey]["BAU"][met][gname]
                    b_pol = agg_store[pkey][pol][met][gname]
                    inc = b_bau - b_hist
                    avoided = b_bau - b_pol
                    # Offset % of incremental future climate burden (guard small/negative denominators)
                    pct_off_inc = np.where(inc > 1e-3, (avoided / inc) * 100.0, np.nan)
                    pct_red_tot = (avoided / np.maximum(b_bau, 1e-6)) * 100.0

                    s_av = _summ_md(avoided)
                    s_off = _summ_md(np.nan_to_num(pct_off_inc, nan=0.0))
                    s_red = _summ_md(pct_red_tot)
                    restoration_summary["scenarios"][pkey][pol][met][gname] = {
                        "avoided_burden": s_av,
                        "offset_pct_of_future_increment": s_off,
                        "reduction_pct_of_total_future": s_red,
                    }
                    offset_plot_rows.append({
                        "period_key": pkey,
                        "policy": pol,
                        "metric": met,
                        "group": gname,
                        "offset_inc_median_pct": s_off["median"],
                        "offset_inc_gcm_p25": s_off["gcm_iqr"][0],
                        "offset_inc_gcm_p75": s_off["gcm_iqr"][1],
                        "offset_inc_gcm_p10": s_off["gcm_p10_p90"][0],
                        "offset_inc_gcm_p90": s_off["gcm_p10_p90"][1],
                        "offset_inc_joint_p10": s_off["joint_p10_p90"][0],
                        "offset_inc_joint_p90": s_off["joint_p10_p90"][1],
                        "reduction_tot_median_pct": s_red["median"],
                        "avoided_median": s_av["median"],
                        "avoided_joint_p10": s_av["joint_p10_p90"][0],
                        "avoided_joint_p90": s_av["joint_p10_p90"][1],
                    })

    # Emissions Mitigation (SSP5-8.5 -> SSP2-4.5) vs Restoration (R2) vs Synergy (SSP2-4.5 + R2)
    for horizon in ["mid", "end"]:
        p585 = f"ssp585_{horizon}"
        p245 = f"ssp245_{horizon}"
        restoration_summary["mitigation_vs_restoration_synergy"][horizon] = {}
        for met in ["extra_lag_lakedays_fix", "all_storm_lakedays_fix"]:
            b_hist = agg_store["historical"]["BAU"][met]["Target_Disturbed"]
            b_585_bau = agg_store[p585]["BAU"][met]["Target_Disturbed"]
            b_585_r2 = agg_store[p585]["R2"][met]["Target_Disturbed"]
            b_245_bau = agg_store[p245]["BAU"][met]["Target_Disturbed"]
            b_245_r2 = agg_store[p245]["R2"][met]["Target_Disturbed"]
            inc_585 = np.maximum(b_585_bau - b_hist, 1e-3)
            restoration_summary["mitigation_vs_restoration_synergy"][horizon][met] = {
                "restoration_r2_alone_under_585_pct": _summ_md((b_585_bau - b_585_r2) / inc_585 * 100.0),
                "mitigation_585_to_245_alone_pct": _summ_md((b_585_bau - b_245_bau) / inc_585 * 100.0),
                "synergy_245_plus_r2_pct": _summ_md((b_585_bau - b_245_r2) / inc_585 * 100.0),
            }

    # --- Build Plot-Ready Parquet Tables for Fig. 4 ---
    # 1) Per-lake hotspots table (3,559 lakes)
    def _traj_label(is_w_hist: bool, fp_245: float, fp_585: float) -> str:
        if is_w_hist:
            return "Persistent Vulnerable"
        if fp_245 >= 0.75:
            return "Newly Flipped (SSP2-4.5 & SSP5-8.5)"
        if fp_585 >= 0.75:
            return "Newly Flipped (SSP5-8.5 Only)"
        if fp_585 >= 0.50:
            return "Emerging / Moderate-Conf Flip"
        return "Remaining Cold-Buffered"

    traj_labels = [
        _traj_label(bool(hist_warm_tw[i]), float(flip_prob_by_period["ssp245_end"][i]), float(flip_prob_by_period["ssp585_end"][i]))
        for i in range(n_lakes)
    ]

    hotspots_df = lakes_sorted.select([
        "Hylak_id", "Lake_name", "Country", "Continent", "koppen_major", "Lake_type", "is_reservoir",
        "Lake_area", "Vol_total", "Depth_avg", "Res_time", "Elevation", "core_lon", "core_lat",
        "t_annual_mean_c", "t_warmest_mo_c", "ws_nat_veg_frac", "ws_crop_urb", "ws_hft_09",
    ]).with_columns([
        pl.Series("is_policy_target", is_target),
        pl.Series("trajectory_class", traj_labels),
        pl.Series("flip_prob_ssp245_mid", flip_prob_by_period["ssp245_mid"]),
        pl.Series("flip_prob_ssp245_end", flip_prob_by_period["ssp245_end"]),
        pl.Series("flip_prob_ssp585_mid", flip_prob_by_period["ssp585_mid"]),
        pl.Series("flip_prob_ssp585_end", flip_prob_by_period["ssp585_end"]),
        pl.Series("dtwarm_med_ssp245_end", np.median(ens_mats["ssp245_end"]["delta_t_warm_c"], axis=0)),
        pl.Series("dtwarm_med_ssp585_end", np.median(ens_mats["ssp585_end"]["delta_t_warm_c"], axis=0)),
        pl.Series("f_cmp_hist_med", np.median(ens_mats["historical"]["f_cmp_fix_dec"], axis=0)),
        pl.Series("f_cmp_ssp245_end_med", np.median(ens_mats["ssp245_end"]["f_cmp_fix_dec"], axis=0)),
        pl.Series("f_cmp_ssp585_end_med", np.median(ens_mats["ssp585_end"]["f_cmp_fix_dec"], axis=0)),
        pl.Series("f_cmp_ssp585_end_mov_med", np.median(ens_mats["ssp585_end"]["f_cmp_mov_dec"], axis=0)),
        pl.Series("extra_lag_hist_med", np.median(lake_extra_lag_bau["historical"], axis=0)),
        pl.Series("extra_lag_ssp245_end_med", np.median(lake_extra_lag_bau["ssp245_end"], axis=0)),
        pl.Series("extra_lag_ssp585_end_med", np.median(lake_extra_lag_bau["ssp585_end"], axis=0)),
        pl.Series("delta_extra_lag_ssp585_end_med", np.median(lake_extra_lag_bau["ssp585_end"] - lake_extra_lag_bau["historical"], axis=0)),
        pl.Series("dtau50_hist_med", np.median(lake_dtau50_bau["historical"], axis=0)),
        pl.Series("dtau50_ssp585_end_med", np.median(lake_dtau50_bau["ssp585_end"], axis=0)),
    ])
    hotspots_df.write_parquet(PLOT_HOTSPOTS_OUT, compression="zstd")

    # 2) Latitude & Elevation Migration table
    mig_rows: list[dict[str, Any]] = []
    lat_edges = list(range(-60, 85, 5))
    for i in range(len(lat_edges) - 1):
        lo, hi = lat_edges[i], lat_edges[i + 1]
        m = (lats >= lo) & (lats < hi)
        mig_rows.append({
            "axis": "latitude_deg",
            "bin_lo": float(lo),
            "bin_hi": float(hi),
            "bin_mid": float(0.5 * (lo + hi)),
            "n_total": int(m.sum()),
            "n_persistent_warm": int((m & hist_warm_tw).sum()),
            "n_flipped_ssp245_end_hc": int((m & (flip_prob_by_period["ssp245_end"] >= 0.75)).sum()),
            "n_flipped_ssp585_end_hc": int((m & (flip_prob_by_period["ssp585_end"] >= 0.75)).sum()),
            "n_remaining_cold_ssp585": int((m & hist_cold_tw & (flip_prob_by_period["ssp585_end"] < 0.75)).sum()),
        })
    elev_edges = [0, 250, 500, 1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5500]
    for i in range(len(elev_edges) - 1):
        lo, hi = elev_edges[i], elev_edges[i + 1]
        m = (elevs >= lo) & (elevs < hi)
        mig_rows.append({
            "axis": "elevation_m",
            "bin_lo": float(lo),
            "bin_hi": float(hi),
            "bin_mid": float(0.5 * (lo + hi)),
            "n_total": int(m.sum()),
            "n_persistent_warm": int((m & hist_warm_tw).sum()),
            "n_flipped_ssp245_end_hc": int((m & (flip_prob_by_period["ssp245_end"] >= 0.75)).sum()),
            "n_flipped_ssp585_end_hc": int((m & (flip_prob_by_period["ssp585_end"] >= 0.75)).sum()),
            "n_remaining_cold_ssp585": int((m & hist_cold_tw & (flip_prob_by_period["ssp585_end"] < 0.75)).sum()),
        })
    mig_df = pl.DataFrame(mig_rows)
    mig_df.write_parquet(PLOT_MIGRATION_OUT, compression="zstd")

    ts_df = pl.DataFrame(ts_plot_rows)
    ts_df.write_parquet(PLOT_TIMESERIES_OUT, compression="zstd")

    offset_df = pl.DataFrame(offset_plot_rows)
    offset_df.write_parquet(PLOT_OFFSET_OUT, compression="zstd")

    # Per-GCM diagnostic table for transparent multi-model spread reporting
    per_gcm_summary = {}
    for mi, mname in enumerate(model_names):
        tw_585 = ens_mats["ssp585_end"]["t_warm_proj_c"][mi]
        tw_245 = ens_mats["ssp245_end"]["t_warm_proj_c"][mi]
        per_gcm_summary[mname] = {
            "institution": selected_models[mi]["institution"],
            "dT_warm_ssp245_end_c": round(float(ens_mats["ssp245_end"]["delta_t_warm_c"][mi].mean()), 2),
            "dT_warm_ssp585_end_c": round(float(ens_mats["ssp585_end"]["delta_t_warm_c"][mi].mean()), 2),
            "f_cmp_hist_mean_dec": round(float(ens_mats["historical"]["f_cmp_fix_dec"][mi].mean()), 2),
            "f_cmp_mult_ssp245_end": round(float(ens_mats["ssp245_end"]["f_cmp_fix_dec"][mi].mean() / max(1e-6, ens_mats["historical"]["f_cmp_fix_dec"][mi].mean())), 2),
            "f_cmp_mult_ssp585_end": round(float(ens_mats["ssp585_end"]["f_cmp_fix_dec"][mi].mean() / max(1e-6, ens_mats["historical"]["f_cmp_fix_dec"][mi].mean())), 2),
            "f_cmp_mult_ssp585_end_moving": round(float(ens_mats["ssp585_end"]["f_cmp_mov_dec"][mi].mean() / max(1e-6, ens_mats["historical"]["f_cmp_fix_dec"][mi].mean())), 2),
            "n_flipped_ssp245_end": int((hist_cold_tw & (tw_245 >= tw_star)).sum()),
            "n_flipped_ssp585_end": int((hist_cold_tw & (tw_585 >= tw_star)).sum()),
        }

    stats_out = {
        "stage": "stage4_cmip6_proj",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gee_project": GEE_PROJECT,
        "cmip6_collection": CMIP6_COLLECTION,
        "n_lakes": int(n_lakes),
        "n_unique_nex_cells": int(lakes["cell_id"].n_unique()),
        "n_gcms": int(n_models),
        "selected_gcms": selected_models,
        "per_gcm_summary": per_gcm_summary,
        "historical_validation_vs_era5": val_stats,
        "coupled_stage3b_models": {
            "weibull_aft_continuous": models_fit["aft_summary"],
            "panel_a_buffer_interaction": models_fit["pa_buf_summary"],
            "n_param_draws": N_PARAM_DRAWS,
        },
        "regime_crossing": regime_crossing_stats,
        "compound_frequency_surge": freq_summary,
        "cumulative_lag_burden": burden_summary,
        "watershed_restoration_offset": restoration_summary,
    }
    plot_tables = {
        "hotspots": hotspots_df,
        "migration": mig_df,
        "timeseries": ts_df,
        "offset": offset_df,
    }
    return stats_out, plot_tables


# ---------------------------------------------------------------------------
# STEP 4: 4-Panel Verification Figure (Nature Width 183 mm) + PyMuPDF Audit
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
    return {
        "pdf_path": str(pdf_path.relative_to(ROOT)),
        "png_path": str(png_path.relative_to(ROOT)),
        "page_size_pt": [round(w, 2), round(h, 2)],
        "total_words": len(words),
        "total_lines": len(line_boxes),
        "clipped_words": clipped,
        "overlapping_lines": overlaps,
        "passed": (len(clipped) == 0) and (len(overlaps) == 0),
    }


def make_stage4_figure(
    stats_all: dict[str, Any],
    plot_tables: dict[str, pl.DataFrame],
) -> dict[str, Any]:
    """
    Generate 4-panel verification vector PDF (183 mm double-column Nature width) + 300 DPI PNG:
      a) Global map of future compound shock burden & regime-crossing hotspots (Robinson projection)
      b) Latitude & high-mountain elevation migration of newly flipped hotspots
      c) Multi-model ensemble fan chart of cumulative extra compound lag burden (SSP2-4.5 vs SSP5-8.5,
         Fixed vs Moving temperature threshold)
      d) Bounded watershed restoration offset (R1, R2) vs emissions mitigation & synergy
    """
    print("\n[Step 4] Generating 4-panel Stage 4 verification figure & running PyMuPDF bbox audit...", flush=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "axes.labelsize": 7.8,
        "axes.titlesize": 8.2,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    fig_w_in = 183.0 / 25.4
    fig_h_in = 160.0 / 25.4
    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=300)
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        height_ratios=[1.12, 1.0],
        width_ratios=[1.05, 1.0],
        hspace=0.34, wspace=0.28,
        left=0.075, right=0.975, top=0.955, bottom=0.075,
    )

    hs = plot_tables["hotspots"].to_pandas()
    mig = plot_tables["migration"].to_pandas()
    ts = plot_tables["timeseries"].to_pandas()
    off = plot_tables["offset"].to_pandas()

    # --- Panel a: Global Map of Future Regime-Crossing Hotspots & Extra Lag Burden (SSP5-8.5 End) ---
    ax_a = fig.add_subplot(gs[0, 0], projection=ccrs.Robinson())
    ax_a.set_global()
    ax_a.add_feature(cfeature.LAND, facecolor="#F2F3F0", edgecolor="none", zorder=0)
    ax_a.add_feature(cfeature.OCEAN, facecolor="#F8FAFC", edgecolor="none", zorder=0)
    ax_a.add_feature(cfeature.COASTLINE, linewidth=0.32, edgecolor="#8A9096", zorder=1)
    ax_a.spines["geo"].set_linewidth(0.55)
    ax_a.spines["geo"].set_edgecolor("#7A8288")

    # Plot Cold-Buffered, Persistent Vulnerable, and Newly Flipped Hotspots cleanly
    m_cold = hs["trajectory_class"] == "Remaining Cold-Buffered"
    m_warm = hs["trajectory_class"] == "Persistent Vulnerable"
    m_flip_both = hs["trajectory_class"] == "Newly Flipped (SSP2-4.5 & SSP5-8.5)"
    m_flip_585 = hs["trajectory_class"] == "Newly Flipped (SSP5-8.5 Only)"
    m_flip_mod = hs["trajectory_class"] == "Emerging / Moderate-Conf Flip"

    ax_a.scatter(hs.loc[m_cold, "core_lon"], hs.loc[m_cold, "core_lat"], s=3.2, c=COL_COLD, alpha=0.55, linewidths=0, transform=ccrs.PlateCarree(), zorder=2)
    ax_a.scatter(hs.loc[m_warm, "core_lon"], hs.loc[m_warm, "core_lat"], s=4.0, c=COL_WARM, alpha=0.58, linewidths=0, transform=ccrs.PlateCarree(), zorder=3)
    ax_a.scatter(hs.loc[m_flip_mod, "core_lon"], hs.loc[m_flip_mod, "core_lat"], s=5.0, c="#D9B36C", alpha=0.65, linewidths=0, transform=ccrs.PlateCarree(), zorder=4)
    ax_a.scatter(hs.loc[m_flip_585, "core_lon"], hs.loc[m_flip_585, "core_lat"], s=8.5, c=COL_FLIP, edgecolors="#4A2F00", linewidths=0.22, alpha=0.92, transform=ccrs.PlateCarree(), zorder=5)
    ax_a.scatter(hs.loc[m_flip_both, "core_lon"], hs.loc[m_flip_both, "core_lat"], s=10.5, c="#D95F02", edgecolors="#2B1400", linewidths=0.25, alpha=0.96, transform=ccrs.PlateCarree(), zorder=6)

    n_hc_245 = int(m_flip_both.sum())
    n_hc_585_tot = int((m_flip_both | m_flip_585).sum())
    leg_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_WARM, markersize=4.5, label=f"Persistent warm (n={int(m_warm.sum()):,})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#D95F02", markeredgecolor="#2B1400", markeredgewidth=0.3, markersize=5.0, label=f"Flipped SSP2-4.5 & 5-8.5 (n={n_hc_245})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_FLIP, markeredgecolor="#4A2F00", markeredgewidth=0.3, markersize=4.8, label=f"Flipped SSP5-8.5 only (n={int(m_flip_585.sum())})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_COLD, markersize=4.5, label=f"Cold-buffered (n={int(m_cold.sum()):,})"),
    ]
    ax_a.legend(handles=leg_a, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, handletextpad=0.3, columnspacing=0.8)
    ax_a.set_title("Thermal regime-crossing hotspots (2081–2100)", pad=8, fontweight="bold")
    ax_a.text(-0.07, 1.15, "a", transform=ax_a.transAxes, fontsize=9.5, fontweight="bold", va="top")

    # --- Panel b: Latitude & Elevation Migration of Newly Flipped Hotspots ---
    # Split gs[0, 1] vertically into Latitude (top) and Elevation (bottom)
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.54)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1])

    lat_m = mig[mig["axis"] == "latitude_deg"].sort_values("bin_mid")
    ax_b1.bar(lat_m["bin_mid"], lat_m["n_flipped_ssp585_end_hc"], width=4.2, color=COL_FLIP, alpha=0.88, edgecolor="#7A5000", linewidth=0.35, label="SSP5-8.5 (>=75% GCMs)")
    ax_b1.bar(lat_m["bin_mid"], lat_m["n_flipped_ssp245_end_hc"], width=4.2, color="#D95F02", alpha=0.92, edgecolor="#4A1F00", linewidth=0.35, label="SSP2-4.5 (>=75% GCMs)")
    ax_b1.set_xlim(-55, 78)
    ax_b1.set_xlabel("Latitude (°N)", labelpad=2)
    ax_b1.set_ylabel("Flipped lakes")
    ax_b1.spines["top"].set_visible(False)
    ax_b1.spines["right"].set_visible(False)
    ax_b1.legend(loc="upper left", frameon=False, fontsize=6.4, handlelength=1.2)
    ax_b1.set_title("Poleward & alpine hotspot migration", pad=5, fontweight="bold")
    ax_b1.text(-0.16, 1.24, "b", transform=ax_b1.transAxes, fontsize=9.5, fontweight="bold", va="top")

    el_m = mig[mig["axis"] == "elevation_m"].sort_values("bin_mid")
    el_labels = ["0–0.25", "0.25–0.5", "0.5–1", "1–1.5", "1.5–2", "2–2.5", "2.5–3", "3–3.5", "3.5–4", "4–4.5", "4.5–5.5"]
    x_el = np.arange(len(el_m))
    ax_b2.bar(x_el, el_m["n_flipped_ssp585_end_hc"], width=0.72, color=COL_FLIP, alpha=0.88, edgecolor="#7A5000", linewidth=0.35)
    ax_b2.bar(x_el, el_m["n_flipped_ssp245_end_hc"], width=0.72, color="#D95F02", alpha=0.92, edgecolor="#4A1F00", linewidth=0.35)
    ax_b2.set_xticks(x_el[::2])
    ax_b2.set_xticklabels([el_labels[i] for i in range(0, len(el_m), 2)], fontsize=6.5)
    ax_b2.set_xlabel("Lake elevation (km a.s.l.)", labelpad=2)
    ax_b2.set_ylabel("Flipped lakes")
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_visible(False)

    # --- Panel c: Multi-Model Ensemble Fan Chart of Cumulative Extra Compound Lag Burden ---
    ax_c = fig.add_subplot(gs[1, 0])
    ts_g = ts[(ts["group"] == "Global_All") & (ts["metric"] == "extra_lag_lakedays_fix")].copy()
    ts_gm = ts[(ts["group"] == "Global_All") & (ts["metric"] == "extra_lag_lakedays_mov")].copy()

    def _get_series(df_s: pd.DataFrame, scen: str):
        p_keys = ["historical", f"{scen}_mid", f"{scen}_end"]
        sub = df_s[df_s["period_key"].isin(p_keys)].set_index("period_key").loc[p_keys]
        yrs = np.array([2005, 2050, 2090])
        return (
            yrs,
            sub["median"].to_numpy() / 1000.0,
            sub["gcm_p25"].to_numpy() / 1000.0,
            sub["gcm_p75"].to_numpy() / 1000.0,
            sub["gcm_p10"].to_numpy() / 1000.0,
            sub["gcm_p90"].to_numpy() / 1000.0,
        )

    yrs, m245, q25_245, q75_245, p10_245, p90_245 = _get_series(ts_g, "ssp245")
    _, m585, q25_585, q75_585, p10_585, p90_585 = _get_series(ts_g, "ssp585")
    _, m585_mov, _, _, _, _ = _get_series(ts_gm, "ssp585")

    ax_c.fill_between(yrs, p10_585, p90_585, color=COL_WARM, alpha=0.14, linewidth=0)
    ax_c.fill_between(yrs, q25_585, q75_585, color=COL_WARM, alpha=0.28, linewidth=0)
    ax_c.plot(yrs, m585, "-o", color=COL_WARM, linewidth=1.7, markersize=4.2, label="SSP5-8.5 (fixed T baseline)")

    ax_c.fill_between(yrs, p10_245, p90_245, color=COL_COLD, alpha=0.14, linewidth=0)
    ax_c.fill_between(yrs, q25_245, q75_245, color=COL_COLD, alpha=0.28, linewidth=0)
    ax_c.plot(yrs, m245, "-s", color=COL_COLD, linewidth=1.7, markersize=4.0, label="SSP2-4.5 (fixed T baseline)")

    ax_c.plot(yrs, m585_mov, "--^", color=COL_GRAY, linewidth=1.2, markersize=3.6, label="SSP5-8.5 (moving T baseline)")

    # Direct ensemble-median ratio annotations at 2090 (matching stats JSON & report)
    r585 = float(ts_g[ts_g["period_key"] == "ssp585_end"]["ratio_median"].iloc[0])
    r245 = float(ts_g[ts_g["period_key"] == "ssp245_end"]["ratio_median"].iloc[0])
    ax_c.annotate(f"{r585:.1f}×", xy=(2090, m585[-1]), xytext=(2081, m585[-1] * 1.05), fontsize=7.0, fontweight="bold", color=COL_WARM, ha="right")
    ax_c.annotate(f"{r245:.1f}×", xy=(2090, m245[-1]), xytext=(2081, m245[-1] * 1.09), fontsize=7.0, fontweight="bold", color=COL_COLD, ha="right")

    ax_c.set_xticks([2005, 2050, 2090])
    ax_c.set_xticklabels(["Hist.\n(1995–2014)", "Mid-century\n(2041–2060)", "End-century\n(2081–2100)"])
    ax_c.set_xlim(1998, 2098)
    ax_c.set_ylim(0, max(p90_585.max() * 1.15, m585.max() * 1.25))
    ax_c.set_ylabel("Extra compound lag (10³ lake-days / dec)")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="upper left", frameon=False, fontsize=6.5)
    ax_c.set_title("Global cumulative compound lag burden (10 GCMs)", pad=5, fontweight="bold")
    ax_c.text(-0.14, 1.08, "c", transform=ax_c.transAxes, fontsize=9.5, fontweight="bold", va="top")

    # --- Panel d: Watershed Ecological Buffer Restoration Offset & Emissions Mitigation Synergy ---
    ax_d = fig.add_subplot(gs[1, 1])
    # Compare Total Storm-Turbidity Budget Offset & Direct Compound Lag Offset on Target Disturbed Basins (n=1,557)
    off_t = off[(off["group"] == "Target_Disturbed")].copy()
    cats = ["SSP2-4.5\nMid", "SSP2-4.5\nEnd", "SSP5-8.5\nMid", "SSP5-8.5\nEnd"]
    pkeys_ord = ["ssp245_mid", "ssp245_end", "ssp585_mid", "ssp585_end"]
    x = np.arange(len(cats))
    w_bar = 0.25

    def _get_off(met: str, pol: str):
        s = off_t[(off_t["metric"] == met) & (off_t["policy"] == pol)].set_index("period_key").loc[pkeys_ord]
        med = s["offset_inc_median_pct"].to_numpy()
        lo = np.maximum(0.0, med - s["offset_inc_joint_p10"].to_numpy())
        hi = np.maximum(0.0, s["offset_inc_joint_p90"].to_numpy() - med)
        return med, np.vstack([lo, hi])

    m_as_r1, e_as_r1 = _get_off("all_storm_lakedays_fix", "R1")
    m_as_r2, e_as_r2 = _get_off("all_storm_lakedays_fix", "R2")
    m_ex_r2, e_ex_r2 = _get_off("extra_lag_lakedays_fix", "R2")

    # Fit all joint p10-p90 error bars cleanly inside plot frame with generous legend clearance
    y_max_err = float(np.max(m_as_r2 + e_as_r2[1]))
    y_top = max(125.0, math.ceil(y_max_err / 20.0) * 20.0 + 25.0)
    ax_d.bar(x - w_bar, m_as_r1, width=w_bar, color=COL_BUF, alpha=0.82, edgecolor="#2F5928", linewidth=0.35, yerr=e_as_r1, capsize=2.0, error_kw={"lw": 0.7, "ecolor": "#333333"}, label="R1 (+10 pp): all-storm")
    ax_d.bar(x, m_as_r2, width=w_bar, color=COL_BUF_DARK, alpha=0.92, edgecolor="#1B3E23", linewidth=0.35, yerr=e_as_r2, capsize=2.0, error_kw={"lw": 0.7, "ecolor": "#222222"}, label="R2 (+20 pp): all-storm")
    ax_d.bar(x + w_bar, m_ex_r2, width=w_bar, color="#8FB9A8", alpha=0.90, edgecolor="#3E6B5C", linewidth=0.35, yerr=e_ex_r2, capsize=2.0, error_kw={"lw": 0.7, "ecolor": "#333333"}, label="R2 (+20 pp): compound-only")

    for xi in range(len(cats)):
        val = m_as_r2[xi]
        y_txt = val + e_as_r2[1, xi] + y_top * 0.025
        ax_d.text(xi, y_txt, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color=COL_BUF_DARK)

    ax_d.set_xticks(x)
    ax_d.set_xticklabels(cats)
    ax_d.set_ylim(0, y_top)
    ax_d.set_ylabel("Future lag increment offset (%)")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(loc="upper right", frameon=False, fontsize=6.3, bbox_to_anchor=(1.0, 1.0))
    ax_d.set_title("Bounded restoration offset (disturbed basins)", pad=5, fontweight="bold")
    ax_d.text(-0.16, 1.08, "d", transform=ax_d.transAxes, fontsize=9.5, fontweight="bold", va="top")

    fig.savefig(FIG_PDF_OUT, format="pdf")
    fig.savefig(FIG_PNG_OUT, format="png", dpi=300)
    plt.close(fig)

    audit = audit_pdf_bboxes(FIG_PDF_OUT, FIG_PNG_OUT)
    print(
        f"  [Figure Audit] {FIG_PDF_OUT.name}: passed={audit['passed']} "
        f"(clipped={len(audit['clipped_words'])}, overlaps={len(audit['overlapping_lines'])})",
        flush=True,
    )
    return audit


# ---------------------------------------------------------------------------
# Report & Manifest Writers
# ---------------------------------------------------------------------------
def write_stage4_report(stats_all: dict[str, Any], fig_audit: dict[str, Any]) -> None:
    rc = stats_all["regime_crossing"]
    val = stats_all["historical_validation_vs_era5"]
    frq = stats_all["compound_frequency_surge"]
    bur = stats_all["cumulative_lag_burden"]
    rst = stats_all["watershed_restoration_offset"]
    aft = stats_all["coupled_stage3b_models"]["weibull_aft_continuous"]

    lines: list[str] = [
        "# Stage 4: CMIP6 Multi-Model Projections, Regime-Crossing Hotspots & Watershed Restoration Offset Report",
        "",
        f"- **Generated (UTC):** {stats_all['timestamp_utc']}",
        f"- **GEE Dataset & Project:** `{stats_all['cmip6_collection']}` via `ee.Initialize(project='{stats_all['gee_project']}')`",
        f"- **Global Lake Universe:** **{stats_all['n_lakes']:,}** valid global lakes mapped to **{stats_all['n_unique_nex_cells']:,}** unique 0.25° NEX-GDDP grid cells (100% GEE server-side aggregation; zero raw daily CMIP6 rows stored locally).",
        f"- **Multi-Model Ensemble:** **{stats_all['n_gcms']}** verified independent CMIP6 GCMs × **5** 20-year periods (`historical` 1995–2014; `ssp245` & `ssp585` mid-century 2041–2060 and end-century 2081–2100).",
        "- **Gate Status:** `HARD_STOP_AWAITING_HUMAN_REVIEW` (Stages 5–6 NOT executed).",
        "",
        "---",
        "",
        "## 1. Selected Independent CMIP6 GCM Ensemble & Historical Frequency Audit",
        "",
        "### 1.1 Historical Multi-Model Median (1995–2014) vs. ERA5-Land Observed Baseline (2002–2024)",
        "",
        f"- **Extreme Rainstorm Frequency ($f_{{\\mathrm{{storm}}}}$):** CMIP6 MMM mean = **{val['cmip6_mmm_mean_f_storm_dec']:.2f}** vs. ERA5-Land = **{val['era5_mean_f_storm_dec']:.2f}** events/decade (spatial Pearson $r = {val['f_storm_spatial_pearson_r']:.4f}$, Spearman $\\rho = {val['f_storm_spatial_spearman_rho']:.4f}$).",
        f"- **Compound Heatwave–Rainstorm Frequency ($f_{{\\mathrm{{cmp}}}}$):** CMIP6 MMM mean = **{val['cmip6_mmm_mean_f_cmp_dec']:.2f}** (median {val['cmip6_mmm_median_f_cmp_dec']:.2f}) vs. ERA5-Land = **{val['era5_mean_f_cmp_dec']:.2f}** (median {val['era5_median_f_cmp_dec']:.2f}) events/decade (spatial $\\rho = {val['f_cmp_spatial_spearman_rho']:.4f}$).",
        f"- **Raw Thermal Climatology Alignment (before Delta-Change):** $T_{{\\mathrm{{warm}}}}$ spatial $r = {val['t_warm_raw_pearson_r']:.4f}$ (mean bias `{val['t_warm_raw_bias_c']:+.2f} °C`); $T_{{\\mathrm{{ann}}}}$ spatial $r = {val['t_ann_raw_pearson_r']:.4f}$ (mean bias `{val['t_ann_raw_bias_c']:+.2f} °C`). All projections apply exact per-lake Delta-Change bias correction ($T_{{\\mathrm{{proj}}}} = T_{{\\mathrm{{ERA5}}}} + \\Delta T_{{\\mathrm{{GCM}}}}$).",
        "",
        "### 1.2 Per-GCM Diagnostics (10 Independent Climate Models)",
        "",
        "| GCM | Modeling Center | $\\Delta T_{\\mathrm{warm}}$ SSP2-4.5 End (°C) | $\\Delta T_{\\mathrm{warm}}$ SSP5-8.5 End (°C) | Hist. $f_{\\mathrm{cmp}}$ (/dec) | SSP2-4.5 End Mult. (Fix) | SSP5-8.5 End Mult. (Fix / Mov) | Flipped Lakes (2-4.5 / 5-8.5) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: |",
    ]
    for m, info in stats_all["per_gcm_summary"].items():
        lines.append(
            f"| `{m}` | {info['institution']} | +{info['dT_warm_ssp245_end_c']:.2f} | +{info['dT_warm_ssp585_end_c']:.2f} | "
            f"{info['f_cmp_hist_mean_dec']:.2f} | {info['f_cmp_mult_ssp245_end']:.2f}× | "
            f"{info['f_cmp_mult_ssp585_end']:.2f}× / {info['f_cmp_mult_ssp585_end_moving']:.2f}× | "
            f"{info['n_flipped_ssp245_end']:,} / {info['n_flipped_ssp585_end']:,} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Global Compound Shock Surge & Thermal Regime-Crossing Hotspots",
        "",
        f"Anchored to Stage 3B primary visible-clarity thermal threshold **$T_{{\\mathrm{{warm}}}}^* = {rc['primary_threshold_t_warm_star_c']:.2f}^\\circ\\mathrm{{C}}$** (95% boot CI: `[{rc['primary_threshold_ci95_c'][0]:.2f}, {rc['primary_threshold_ci95_c'][1]:.2f}] °C`), with parallel robustness check at **$T_{{\\mathrm{{ann}}}}^* = {rc['parallel_threshold_t_ann_star_c']:.2f}^\\circ\\mathrm{{C}}$**.",
        "",
        f"- **Historical Baseline (3,559 lakes):** **{rc['historical_baseline_counts']['n_warm_tw']:,}** Persistent Vulnerable ($T_{{\\mathrm{{warm}}}} \\ge T_{{\\mathrm{{warm}}}}^*$, {rc['historical_baseline_counts']['area_km2_warm_tw']:,.0f} km², {rc['historical_baseline_counts']['vol_km3_warm_tw']:,.1f} km³) and **{rc['historical_baseline_counts']['n_cold_tw']:,}** Historically Cold-Buffered ($T_{{\\mathrm{{warm}}}} < T_{{\\mathrm{{warm}}}}^*$, {rc['historical_baseline_counts']['area_km2_cold_tw']:,.0f} km², {rc['historical_baseline_counts']['vol_km3_cold_tw']:,.1f} km³).",
        "",
        "| Scenario & Period | Global $\\Delta T_{\\mathrm{warm}}$ Med [IQR] (°C) | Flipped Lakes ($T_{\\mathrm{warm}}^*$) MMM [p10–p90] | High-Conf Flipped ($\\ge 75\\%$ GCMs) | % of Cold Lakes Flipped | Flipped Area (km²) / Vol (km³) | Parallel $T_{\\mathrm{ann}}^*$ Flipped MMM ($\\ge 75\\%$) | $f_{\\mathrm{cmp}}$ Mult. Fixed [p10–p90] (Moving) |",
        "| :--- | :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
    ])
    for pkey in ["ssp245_mid", "ssp245_end", "ssp585_mid", "ssp585_end"]:
        bp = rc["by_period"][pkey]
        fg = frq[pkey]["Global_All"]
        lines.append(
            f"| `{pkey}` | +{bp['delta_t_warm_global_median_c']:.2f} [{bp['delta_t_warm_global_iqr_c'][0]:.2f}, {bp['delta_t_warm_global_iqr_c'][1]:.2f}] | "
            f"{bp['n_flipped_tw_gcm_median']:,} [{bp['n_flipped_tw_gcm_p10_p90'][0]:,}–{bp['n_flipped_tw_gcm_p10_p90'][1]:,}] | "
            f"**{bp['n_hc_flipped_ge75pct_gcm']:,}** | {bp['pct_of_cold_hc_flipped']:.1f}% | "
            f"{bp['area_km2_hc_flipped']:,.0f} / {bp['vol_km3_hc_flipped']:,.1f} | "
            f"{bp['n_flipped_t_ann_parallel_gcm_median']:,} ({bp['n_flipped_t_ann_parallel_hc_ge75pct']:,}) | "
            f"**{fg['mult_fix_med']:.2f}×** [{fg['mult_fix_p10_p90'][0]:.2f}–{fg['mult_fix_p10_p90'][1]:.2f}] ({fg['mult_mov_med']:.2f}×) |"
        )

    lines.extend([
        "",
        "### 2.1 Continental & High-Mountain Distribution of High-Confidence Flipped Hotspots (SSP5-8.5, 2081–2100)",
        "",
        "| Continent | Total Lakes | Historically Cold | High-Conf Flipped ($\\ge 75\\%$ GCMs) | % of Cold Flipped | Flipped Area (km²) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for ct, ci in rc["by_period"]["ssp585_end"]["by_continent_hc_flipped"].items():
        lines.append(
            f"| {ct} | {ci['n_total']:,} | {ci['n_hist_cold']:,} | **{ci['n_hc_flipped']:,}** | {ci['pct_of_cold_flipped']:.1f}% | {ci['area_km2_hc_flipped']:,.0f} |"
        )

    lines.extend([
        "",
        "| Elevation Band | Total Lakes | Historically Cold | High-Conf Flipped (SSP2-4.5 End / SSP5-8.5 End) | % of Cold Flipped (SSP5-8.5 End) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for elab in rc["by_period"]["ssp585_end"]["by_elevation_hc_flipped"]:
        e2 = rc["by_period"]["ssp245_end"]["by_elevation_hc_flipped"][elab]
        e5 = rc["by_period"]["ssp585_end"]["by_elevation_hc_flipped"][elab]
        lines.append(
            f"| {elab} | {e5['n_total']:,} | {e5['n_hist_cold']:,} | {e2['n_hc_flipped']:,} / **{e5['n_hc_flipped']:,}** | {e5['pct_of_cold_flipped']:.1f}% |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Cumulative Clarity-Lag Burden & Reservoir vs. Natural Lake Divergence",
        "",
        f"Coupled Stage 3B Weibull AFT continuous survival model ($n = {aft['n_events']:,}$ shocked storm events, {aft['n_lakes']:,} lakes, AIC = `{aft['aic']}`): "
        f"`compound × (T_warm - T_warm*)` = `{aft['cmp_x_twarm']['coef']:+.5f}` ($p = {aft['cmp_x_twarm']['p']:.2e}$), "
        f"`ws_nat_veg_frac` = `{aft['ws_nat_veg_frac']['coef']:+.4f}` ($p = {aft['ws_nat_veg_frac']['p']:.2e}$), "
        f"`ws_crop_urb` = `{aft['ws_crop_urb']['coef']:+.4f}` ($p = {aft['ws_crop_urb']['p']:.2e}$).",
        "",
        "| Period | Global Extra Compound Lag (10³ Lake-Days/dec) [Joint p10–p90] | Ratio vs. Hist. (Fix / Mov) | Reservoirs Per-Lake Lag (d/dec) | Natural Lakes Per-Lake Lag (d/dec) | Reservoir / Natural Per-Lake Ratio |",
        "| :--- | :--- | :--- | ---: | ---: | ---: |",
    ])
    for pkey in ["historical", "ssp245_mid", "ssp245_end", "ssp585_mid", "ssp585_end"]:
        bg = bur[pkey]["extra_lag_lakedays_fix"]["Global_All"]
        bgm = bur[pkey]["extra_lag_lakedays_mov"]["Global_All"]
        br = bur[pkey]["extra_lag_lakedays_fix"]["Reservoirs"]
        bn = bur[pkey]["extra_lag_lakedays_fix"]["Natural_Lakes"]
        rn_ratio = br["per_lake_median"] / max(bn["per_lake_median"], 1e-6)
        lines.append(
            f"| `{pkey}` | **{bg['absolute']['median']/1000:.1f}** [{bg['absolute']['joint_p10_p90'][0]/1000:.1f}–{bg['absolute']['joint_p10_p90'][1]/1000:.1f}] | "
            f"**{bg['ratio_vs_hist']['median']:.2f}×** / {bgm['ratio_vs_hist']['median']:.2f}× | "
            f"{br['per_lake_median']:.2f} | {bn['per_lake_median']:.2f} | **{rn_ratio:.2f}×** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Bounded Watershed Ecological Buffer Restoration Offset (R1 & R2) & Mitigation Synergy",
        "",
        f"- **Target Disturbed & Reservoir Basins (`{rst['target_basin_definition']}`):** **{rst['n_target_lakes']:,}** lakes (**{rst['n_warm_and_flipped_target_lakes']:,}** warm or newly flipped under SSP5-8.5).",
        f"- **Bounded Realistic Restoration Shifts (Target Basins):** R1 mean $+{rst['mean_dveg_r1_target_pp']:.2f}$ pp natural vegetation ($-{rst['mean_dcu_r1_target_pp']:.2f}$ pp cropland/urban); R2 mean $+{rst['mean_dveg_r2_target_pp']:.2f}$ pp natural vegetation ($-{rst['mean_dcu_r2_target_pp']:.2f}$ pp cropland/urban). Zero unrealistic 100% land-use conversion.",
        f"- **Dual-Channel Transparency:** Because watershed natural vegetation accelerates post-storm clarity recovery across **all** extreme rainstorms ($\\beta_{{\\mathrm{{veg}}}} = {aft['ws_nat_veg_frac']['coef']:.4f}, p = {aft['ws_nat_veg_frac']['p']:.2e}$), we report both (i) **all-storm turbid lake-day budget offset** (how basin-wide storm recovery speedup offsets the climate-induced future surge) and (ii) **compound-only extra lag offset** (direct attenuation on compound events alone), propagated jointly across 10 CMIP6 GCMs × 1,000 Stage 3B parameter draws.",
        "",
        "| Scenario & Period | R1 All-Storm Offset % [Joint p10–p90] | R2 All-Storm Offset % [Joint p10–p90] | R1 Compound-Only Offset % [Joint p10–p90] | R2 Compound-Only Offset % [Joint p10–p90] | R2 Avoided All-Storm Lake-Days/dec |",
        "| :--- | :--- | :--- | :--- | :--- | ---: |",
    ])
    for pkey in ["ssp245_mid", "ssp245_end", "ssp585_mid", "ssp585_end"]:
        r1_as = rst["scenarios"][pkey]["R1"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]
        r2_as = rst["scenarios"][pkey]["R2"]["all_storm_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]
        r1_ex = rst["scenarios"][pkey]["R1"]["extra_lag_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]
        r2_ex = rst["scenarios"][pkey]["R2"]["extra_lag_lakedays_fix"]["Target_Disturbed"]["offset_pct_of_future_increment"]
        av_as = rst["scenarios"][pkey]["R2"]["all_storm_lakedays_fix"]["Target_Disturbed"]["avoided_burden"]
        lines.append(
            f"| `{pkey}` | {r1_as['median']:.1f}% [{r1_as['joint_p10_p90'][0]:.1f}–{r1_as['joint_p10_p90'][1]:.1f}%] | "
            f"**{r2_as['median']:.1f}%** [{r2_as['joint_p10_p90'][0]:.1f}–{r2_as['joint_p10_p90'][1]:.1f}%] | "
            f"{r1_ex['median']:.1f}% [{r1_ex['joint_p10_p90'][0]:.1f}–{r1_ex['joint_p10_p90'][1]:.1f}%] | "
            f"**{r2_ex['median']:.1f}%** [{r2_ex['joint_p10_p90'][0]:.1f}–{r2_ex['joint_p10_p90'][1]:.1f}%] | "
            f"{av_as['median']:,.0f} |"
        )

    syn_end_ex = rst["mitigation_vs_restoration_synergy"]["end"]["extra_lag_lakedays_fix"]
    syn_end_as = rst["mitigation_vs_restoration_synergy"]["end"]["all_storm_lakedays_fix"]
    lines.extend([
        "",
        "### 4.1 Emissions Mitigation vs. Watershed Restoration Synergy (End-Century 2081–2100, Target Disturbed Basins)",
        "",
        f"- **Direct Compound Extra-Lag Increment (SSP5-8.5 vs. Hist.):** Watershed restoration R2 alone offsets **{syn_end_ex['restoration_r2_alone_under_585_pct']['median']:.1f}%** `[p10–p90: {syn_end_ex['restoration_r2_alone_under_585_pct']['joint_p10_p90'][0]:.1f}–{syn_end_ex['restoration_r2_alone_under_585_pct']['joint_p10_p90'][1]:.1f}%]`; emissions mitigation alone (SSP5-8.5 → SSP2-4.5) avoids **{syn_end_ex['mitigation_585_to_245_alone_pct']['median']:.1f}%** `[p10–p90: {syn_end_ex['mitigation_585_to_245_alone_pct']['joint_p10_p90'][0]:.1f}–{syn_end_ex['mitigation_585_to_245_alone_pct']['joint_p10_p90'][1]:.1f}%]`; **combined synergy (SSP2-4.5 + R2)** avoids **{syn_end_ex['synergy_245_plus_r2_pct']['median']:.1f}%** `[p10–p90: {syn_end_ex['synergy_245_plus_r2_pct']['joint_p10_p90'][0]:.1f}–{syn_end_ex['synergy_245_plus_r2_pct']['joint_p10_p90'][1]:.1f}%]`.",
        f"- **All-Storm Turbid Lake-Day Increment (SSP5-8.5 vs. Hist.):** Restoration R2 alone offsets **{syn_end_as['restoration_r2_alone_under_585_pct']['median']:.1f}%**; emissions mitigation alone avoids **{syn_end_as['mitigation_585_to_245_alone_pct']['median']:.1f}%**; **combined synergy (SSP2-4.5 + R2)** avoids **{syn_end_as['synergy_245_plus_r2_pct']['median']:.1f}%**.",
        "",
        "---",
        "",
        "## 5. Verification Figure & PyMuPDF Vector Audit",
        "",
        f"- **Vector PDF:** `{fig_audit['pdf_path']}` ({fig_audit['page_size_pt'][0]} × {fig_audit['page_size_pt'][1]} pt) | **300 DPI PNG:** `{fig_audit['png_path']}`",
        f"- **PyMuPDF Automated Bounding-Box Audit:** **{'PASSED' if fig_audit['passed'] else 'FAILED'}** (clipped words: `{len(fig_audit['clipped_words'])}`, overlapping text lines: `{len(fig_audit['overlapping_lines'])}`).",
        "",
        "> **HARD STOP (Stage 4 Gate):** All CMIP6 server-side ensemble metrics, regime-crossing hotspot tables, bounded restoration uncertainty propagations, SHA-256 manifest, and 4-panel verification figure are complete. Awaiting human review before launching Stage 5 (peer-reviewed journal publication figures & `Source_Data.xlsx`).",
    ])
    REPORT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {REPORT_OUT}", flush=True)


def write_stage4_manifest(t_start: float, stats_all: dict[str, Any]) -> None:
    inputs = [STAGE1_LAKES_PATH, STAGE2_GRID_PATH, STAGE3B_STATS_PATH, STAGE3B_THERM_CURVE_PATH]
    outputs = [
        ENSEMBLE_OUT,
        PLOT_HOTSPOTS_OUT,
        PLOT_MIGRATION_OUT,
        PLOT_TIMESERIES_OUT,
        PLOT_OFFSET_OUT,
        STATS_OUT,
        REPORT_OUT,
        FIG_PDF_OUT,
        FIG_PNG_OUT,
    ]
    def _rec(p: Path) -> dict[str, Any]:
        info: dict[str, Any] = {
            "path": str(p.relative_to(ROOT)),
            "bytes": int(p.stat().st_size),
            "sha256": sha256_file(p),
        }
        if p.suffix == ".parquet":
            lf = pl.scan_parquet(p)
            info["rows"] = int(lf.select(pl.len()).collect().item())
            if "Hylak_id" in lf.collect_schema():
                info["unique_lakes"] = int(lf.select(pl.col("Hylak_id").n_unique()).collect().item())
        return info

    manifest = {
        "stage": "stage4_cmip6_proj",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "duration_seconds": round(time.time() - t_start, 2),
        "gate_status": "HARD_STOP_AWAITING_HUMAN_REVIEW",
        "gee_project": GEE_PROJECT,
        "cmip6_collection": CMIP6_COLLECTION,
        "n_gcms": stats_all["n_gcms"],
        "selected_gcm_names": [m["model"] for m in stats_all["selected_gcms"]],
        "inputs": [_rec(p) for p in inputs if p.exists()],
        "outputs": [_rec(p) for p in outputs if p.exists()],
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {MANIFEST_OUT}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: CMIP6 Multi-Model Projections & Restoration Offset")
    parser.add_argument("--skip-gee", action="store_true", help="Skip GEE extraction if stage4_cmip6_ensemble_metrics.parquet already exists")
    parser.add_argument("--workers", type=int, default=3, help="Max concurrent GEE worker threads (default: 3)")
    args = parser.parse_args()

    t_start = time.time()
    print("=== Stage 4: CMIP6 Multi-Model Projections, Regime-Crossing Hotspots & Restoration Offset ===", flush=True)

    try:
        lakes, cells = load_valid_global_lakes_and_cells()
        s3b_stats = json.loads(STAGE3B_STATS_PATH.read_text(encoding="utf-8"))
        tw_star = float(s3b_stats["module3_thresholds_h2_reservoir"]["thermal_regime_thresholds"]["t_warmest_mo_c"]["vis"]["gam_zero_crossing"])

        if args.skip_gee and ENSEMBLE_OUT.exists():
            print("[Step 1] --skip-gee enabled; loading cached ensemble & model probe...", flush=True)
            probe_data = json.loads((CKPT_DIR / "cmip6_model_probe.json").read_text(encoding="utf-8"))
            selected_models = probe_data["selected_models"]
            lake_ens = pl.read_parquet(ENSEMBLE_OUT)
            # Recompute ERA5 validation quickly
            _, val_stats = assemble_cmip6_lake_ensemble(selected_models, lakes)
        else:
            ee.Initialize(project=GEE_PROJECT)
            selected_models, _probe = probe_available_cmip6_models()
            run_gee_pass1a_climatology(selected_models, cells, max_workers=args.workers)
            run_gee_pass1b_hist_p3d_p90(selected_models, cells, max_workers=args.workers)
            run_gee_pass2_compound_events(selected_models, cells, max_workers=args.workers)
            lake_ens, val_stats = assemble_cmip6_lake_ensemble(selected_models, lakes)

        models_fit = fit_stage3b_coupled_response_models(tw_star)
        stats_all, plot_tables = run_step2_and_step3_analysis(
            lake_ens, lakes, selected_models, s3b_stats, models_fit, val_stats
        )

        fig_audit = make_stage4_figure(stats_all, plot_tables)
        stats_all["figure_audit"] = fig_audit
        stats_all["duration_seconds"] = round(time.time() - t_start, 2)

        STATS_OUT.write_text(json.dumps(sanitize_json(stats_all), indent=2), encoding="utf-8")
        print(f"[OK] Wrote {STATS_OUT}", flush=True)
        write_stage4_report(stats_all, fig_audit)
        write_stage4_manifest(t_start, stats_all)

        print(
            f"\n=== Stage 4 COMPLETE in {(time.time() - t_start)/60:.1f} min | "
            f"PyMuPDF audit passed={fig_audit['passed']} | HARD STOP at Stage 4 Gate ===",
            flush=True,
        )
    except Exception as exc:
        log_error_and_exit("stage4_main", exc)


if __name__ == "__main__":
    main()
