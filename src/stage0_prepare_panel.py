#!/usr/bin/env python3
"""
Stage 0 Step 3: High-Frequency Lake Screening, HydroLAKES Spatial Matching,
ESA WorldCover Natural Vegetation Extraction, and ERA5-Land Daily Meteorology Pairing.

Memory-disciplined (DuckDB + Polars, < 4 GB RAM). Zero mock data; fails fast on API errors.
Outputs:
  - data_proc/stage0_lakes_metadata.parquet
  - data_proc/stage0_lake_met_clarity.parquet
  - updates manifests/stage0_manifest.json with funnel counts and SHA-256 checksums.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import ee
import numpy as np
import polars as pl
import pyarrow.feather as feather

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data_raw"
DATA_PROC = ROOT / "data_proc"
MANIFESTS_DIR = ROOT / "manifests"
ERROR_LOG = MANIFESTS_DIR / "error_log.json"
MANIFEST_PATH = MANIFESTS_DIR / "stage0_manifest.json"

DATA_PROC.mkdir(parents=True, exist_ok=True)

INSITU_CSV = DATA_RAW / "extracted" / "aquasat_insitu" / "wqp_lagos_unity.csv"
SITES_FEATHER = DATA_RAW / "unique_site_inventory.feather"
LAKES_META_OUT = DATA_PROC / "stage0_lakes_metadata.parquet"
PANEL_OUT = DATA_PROC / "stage0_lake_met_clarity.parquet"

# Pre-specified Stage 0 screening parameters
MIN_YEAR = 1990
MAX_YEAR = 2019  # AquaSat covers through 2018; 1990-2019 gives clean 30-year WMO climatology
MET_START_MD = "04-01"  # Covers 14d pre-May heatwave + +-7d DOY window
MET_END_MD = "12-01"    # Exclusive end -> April 1 through Nov 30 (244 days/yr)
MIN_OBS = 20
MIN_YR_SPAN = 5
MIN_LAKE_AREA_KM2 = 0.1
MAX_LAKE_AREA_KM2 = 5000.0  # Exclude Laurentian Great Lakes (multi-basin inland seas)
TARGET_MAX_LAKES = 800      # Within Stage 0 target of 300-1,000 representative lakes
CANDIDATE_TOP_SITES = 3000  # Top high-frequency sites sent to exact GEE HydroLAKES polygon join


def log_error_and_exit(context: str, exc: BaseException) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "stage0_prepare_panel",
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


def gee_call_with_retry(fn, context: str, max_attempts: int = 3) -> Any:
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            wait_s = 2 ** attempt
            print(f"[WARN] GEE {context} attempt {attempt}/{max_attempts} failed: {exc}. Retrying in {wait_s}s...", flush=True)
            if attempt < max_attempts:
                time.sleep(wait_s)
    assert last_exc is not None
    raise RuntimeError(f"GEE {context} failed after {max_attempts} attempts: {last_exc}") from last_exc


def extract_candidate_sites_duckdb() -> tuple[pl.DataFrame, dict[str, int]]:
    """Out-of-core DuckDB scan of AquaSat in-situ Secchi observations and site coordinates."""
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB';")
    sites_tbl = feather.read_table(SITES_FEATHER)
    con.register("sites_raw", sites_tbl)

    funnel: dict[str, int] = {}
    funnel["raw_total_rows"] = int(
        con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{INSITU_CSV.as_posix()}', nullstr='NA')").fetchone()[0]
    )

    # Clean, valid Secchi depth (0.05 < Zsd <= 45 m), valid date (1990-2024), matched coordinates
    con.execute(
        f"""
        CREATE TEMP TABLE clean_obs AS
        WITH st AS (
            SELECT SiteID, AVG(lat) AS lat, AVG(long) AS lon
            FROM sites_raw
            WHERE lat BETWEEN -90 AND 90 AND long BETWEEN -180 AND 180
              AND NOT (lat = 0 AND long = 0)
            GROUP BY SiteID
        )
        SELECT
            u.SiteID,
            CAST(u.date_unity AT TIME ZONE 'UTC' AS DATE) AS obs_date,
            EXTRACT(YEAR FROM (u.date_unity AT TIME ZONE 'UTC'))::INT AS year,
            EXTRACT(MONTH FROM (u.date_unity AT TIME ZONE 'UTC'))::INT AS month,
            TRY_CAST(u.secchi AS DOUBLE) AS secchi_m,
            st.lat,
            st.lon
        FROM read_csv_auto('{INSITU_CSV.as_posix()}', nullstr='NA') u
        INNER JOIN st ON u.SiteID = st.SiteID
        WHERE TRY_CAST(u.secchi AS DOUBLE) > 0.05
          AND TRY_CAST(u.secchi AS DOUBLE) <= 45.0
          AND u.date_unity IS NOT NULL
          AND CAST(u.date_unity AT TIME ZONE 'UTC' AS DATE) BETWEEN DATE '{MIN_YEAR}-01-01' AND DATE '{MAX_YEAR}-12-31'
        """
    )

    funnel["valid_secchi_with_coords"] = int(con.execute("SELECT COUNT(*) FROM clean_obs").fetchone()[0])
    funnel["unique_sites_with_coords"] = int(con.execute("SELECT COUNT(DISTINCT SiteID) FROM clean_obs").fetchone()[0])

    # Warm-season filter (NH May-Oct, SH Nov-Apr) & daily deduplication per site
    con.execute(
        """
        CREATE TEMP TABLE warm_site_daily AS
        SELECT
            SiteID,
            obs_date,
            year,
            month,
            MEDIAN(secchi_m) AS secchi_m,
            COUNT(*) AS n_readings,
            ANY_VALUE(lat) AS lat,
            ANY_VALUE(lon) AS lon
        FROM clean_obs
        WHERE (lat >= 0 AND month BETWEEN 5 AND 10)
           OR (lat < 0 AND (month >= 11 OR month <= 4))
        GROUP BY SiteID, obs_date, year, month
        """
    )
    funnel["warm_season_site_days"] = int(con.execute("SELECT COUNT(*) FROM warm_site_daily").fetchone()[0])

    # Site-level eligibility (n_obs >= 20, span >= 5 years)
    con.execute(
        f"""
        CREATE TEMP TABLE eligible_sites AS
        SELECT
            SiteID,
            ANY_VALUE(lat) AS lat,
            ANY_VALUE(lon) AS lon,
            COUNT(*) AS n_obs,
            MIN(year) AS min_year,
            MAX(year) AS max_year,
            (MAX(year) - MIN(year)) AS yr_span,
            COUNT(DISTINCT year) AS n_years
        FROM warm_site_daily
        GROUP BY SiteID
        HAVING COUNT(*) >= {MIN_OBS} AND (MAX(year) - MIN(year)) >= {MIN_YR_SPAN}
        """
    )
    funnel["eligible_highfreq_sites"] = int(con.execute("SELECT COUNT(*) FROM eligible_sites").fetchone()[0])

    # Take top CANDIDATE_TOP_SITES by n_obs for exact GEE HydroLAKES polygon join
    cand_df = pl.from_pandas(
        con.execute(
            f"""
            SELECT SiteID, lat, lon, n_obs, min_year, max_year, yr_span, n_years
            FROM eligible_sites
            ORDER BY n_obs DESC, yr_span DESC
            LIMIT {CANDIDATE_TOP_SITES}
            """
        ).fetchdf()
    )

    # Persist warm_site_daily for candidate sites only to a temporary parquet so we don't rescan CSV
    tmp_cand_obs = DATA_PROC / "_tmp_stage0_cand_obs.parquet"
    con.execute(
        f"""
        COPY (
            SELECT w.SiteID, w.obs_date, w.year, w.month, w.secchi_m, w.n_readings, w.lat, w.lon
            FROM warm_site_daily w
            INNER JOIN (
                SELECT SiteID FROM eligible_sites ORDER BY n_obs DESC, yr_span DESC LIMIT {CANDIDATE_TOP_SITES}
            ) c ON w.SiteID = c.SiteID
        ) TO '{tmp_cand_obs.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD)
        """
    )
    con.close()
    print(f"[INFO] Funnel so far: {json.dumps(funnel)}")
    return cand_df, funnel


def match_sites_to_hydrolakes_gee(cand_df: pl.DataFrame) -> pl.DataFrame:
    """Exact point-in-polygon (100 m shoreline tolerance) spatial join against HydroLAKES v1.0 on GEE."""
    # Sort geographically by coarse 2-degree grid tile so each batch has a compact bounding box
    sorted_df = cand_df.with_columns(
        (pl.col("lon") / 2.0).floor().cast(pl.Int32).alias("_gx"),
        (pl.col("lat") / 2.0).floor().cast(pl.Int32).alias("_gy"),
    ).sort(["_gx", "_gy", "lon", "lat"])

    rows = sorted_df.select(["SiteID", "lat", "lon"]).to_dicts()
    batch_size = 150
    batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    print(f"[INFO] Running exact GEE HydroLAKES polygon join on {len(rows)} candidate sites ({len(batches)} batches)...")

    hl = ee.FeatureCollection("projects/sat-io/open-datasets/HydroLakes/lake_poly_v10")
    props_keep = [
        "Hylak_id", "Lake_name", "Country", "Continent", "Lake_type",
        "Lake_area", "Depth_avg", "Res_time", "Vol_total", "Wshd_area",
        "Elevation", "Pour_lat", "Pour_long",
    ]

    def process_batch(idx_batch: tuple[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        b_idx, batch = idx_batch

        def _run() -> list[dict[str, Any]]:
            feats = [
                ee.Feature(ee.Geometry.Point([r["lon"], r["lat"]]), {"SiteID": r["SiteID"]})
                for r in batch
            ]
            fc = ee.FeatureCollection(feats)
            hl_sub = hl.filterBounds(fc.geometry().bounds().buffer(5000))
            join = ee.Join.saveFirst(matchKey="lake")
            filt = ee.Filter.withinDistance(distance=100, leftField=".geo", rightField=".geo", maxError=30)
            joined = join.apply(fc, hl_sub, filt)

            def _extract(f):
                lk = ee.Feature(f.get("lake"))
                d = {"SiteID": f.get("SiteID")}
                for k in props_keep:
                    d[k] = lk.get(k)
                return ee.Feature(None, d)

            info = joined.map(_extract).getInfo()
            return [feat["properties"] for feat in info.get("features", [])]

        res = gee_call_with_retry(_run, f"hydrolakes_join_batch_{b_idx}")
        return res

    matched_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for i, res in enumerate(pool.map(process_batch, enumerate(batches)), start=1):
            matched_rows.extend(res)
            if i % 5 == 0 or i == len(batches):
                print(f"  -> HydroLAKES join progress: {i}/{len(batches)} batches ({len(matched_rows)} matched sites)", flush=True)

    if not matched_rows:
        raise RuntimeError("Zero candidate sites matched HydroLAKES polygons on GEE.")

    # Normalize types carefully
    cleaned = []
    for r in matched_rows:
        if r.get("Hylak_id") is None:
            continue
        cleaned.append(
            {
                "SiteID": str(r["SiteID"]),
                "Hylak_id": int(r["Hylak_id"]),
                "Lake_name": str(r.get("Lake_name") or ""),
                "Country": str(r.get("Country") or ""),
                "Continent": str(r.get("Continent") or ""),
                "Lake_type": int(r["Lake_type"]) if r.get("Lake_type") is not None else -1,
                "Lake_area": float(r["Lake_area"]) if r.get("Lake_area") is not None else float("nan"),
                "Depth_avg": float(r["Depth_avg"]) if r.get("Depth_avg") is not None else float("nan"),
                "Res_time": float(r["Res_time"]) if r.get("Res_time") is not None else float("nan"),
                "Vol_total": float(r["Vol_total"]) if r.get("Vol_total") is not None else float("nan"),
                "Wshd_area": float(r["Wshd_area"]) if r.get("Wshd_area") is not None else float("nan"),
                "Elevation": float(r["Elevation"]) if r.get("Elevation") is not None else float("nan"),
                "Pour_lat": float(r["Pour_lat"]) if r.get("Pour_lat") is not None else float("nan"),
                "Pour_long": float(r["Pour_long"]) if r.get("Pour_long") is not None else float("nan"),
            }
        )
    return pl.DataFrame(cleaned)


def extract_worldcover_nat_veg_gee(lakes_df: pl.DataFrame) -> pl.DataFrame:
    """Extract terrestrial natural vegetation cover fraction around each lake from ESA WorldCover v200."""
    rows = lakes_df.select(["Hylak_id", "lat", "lon", "Lake_area"]).to_dicts()
    batch_size = 100
    batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    print(f"[INFO] Extracting ESA/WorldCover/v200 terrestrial natural vegetation for {len(rows)} lakes ({len(batches)} batches)...")

    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    # Natural vegetation classes: 10 Tree, 20 Shrubland, 30 Grassland, 90 Wetland, 95 Mangroves, 100 Moss/lichen
    nat = wc.eq(10).Or(wc.eq(20)).Or(wc.eq(30)).Or(wc.eq(90)).Or(wc.eq(95)).Or(wc.eq(100))
    # Terrestrial mask: exclude permanent water (80) and nodata (0)
    land = wc.neq(80).And(wc.neq(0))
    nat_on_land = nat.updateMask(land).rename("nat_veg_frac")

    def process_batch(idx_batch: tuple[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        b_idx, batch = idx_batch

        def _run() -> list[dict[str, Any]]:
            feats = []
            for r in batch:
                # Buffer scales gently with lake radius (min 3 km, max 12 km) to capture immediate riparian/watershed land
                lake_r_m = math.sqrt(max(r["Lake_area"], 0.1) / math.pi) * 1000.0
                buf_m = max(3000.0, min(12000.0, lake_r_m + 3000.0))
                feats.append(
                    ee.Feature(ee.Geometry.Point([r["lon"], r["lat"]]).buffer(buf_m), {"Hylak_id": int(r["Hylak_id"])})
                )
            fc = ee.FeatureCollection(feats)
            res = nat_on_land.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=100)
            info = res.select(["Hylak_id", "mean"], retainGeometry=False).getInfo()
            out = []
            for feat in info.get("features", []):
                p = feat["properties"]
                out.append(
                    {
                        "Hylak_id": int(p["Hylak_id"]),
                        "nat_veg_frac": float(p["mean"]) if p.get("mean") is not None else None,
                    }
                )
            return out

        return gee_call_with_retry(_run, f"worldcover_batch_{b_idx}")

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for i, res in enumerate(pool.map(process_batch, enumerate(batches)), start=1):
            results.extend(res)
            if i % 4 == 0 or i == len(batches):
                print(f"  -> WorldCover progress: {i}/{len(batches)} batches", flush=True)

    return pl.DataFrame(results, schema={"Hylak_id": pl.Int64, "nat_veg_frac": pl.Float64})


def extract_era5_land_daily_gee(lakes_df: pl.DataFrame) -> pl.DataFrame:
    """
    Extract daily Tmax (C) and Precipitation (mm) from ECMWF/ERA5_LAND/DAILY_AGGR
    for 1990-2019 (April 1 - Nov 30 each year) using chunked toBands().reduceRegions().
    """
    rows = lakes_df.select(["Hylak_id", "lat", "lon"]).to_dicts()
    # Batch size 160 lakes x 1 year (~244 days x 2 bands = 488 properties) -> compact & fast
    batch_size = 160
    lake_batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]
    years = list(range(MIN_YEAR, MAX_YEAR + 1))

    tasks = [(yr, b_idx, batch) for yr in years for b_idx, batch in enumerate(lake_batches)]
    print(
        f"[INFO] Extracting ERA5-Land daily Tmax & Precip for {len(rows)} lakes x {len(years)} years "
        f"({len(tasks)} GEE jobs)..."
    )

    def run_job(task: tuple[int, int, list[dict[str, Any]]]) -> pl.DataFrame:
        yr, b_idx, batch = task
        start_str = f"{yr}-{MET_START_MD}"
        end_str = f"{yr}-{MET_END_MD}"

        def _run() -> dict[str, Any]:
            feats = [
                ee.Feature(
                    ee.Geometry.Point([r["lon"], r["lat"]]).buffer(10000),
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
            res = stacked.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=11132)
            # Drop geometry to minimize payload
            return res.select(res.first().propertyNames(), retainGeometry=False).getInfo()

        info = gee_call_with_retry(_run, f"era5_yr{yr}_b{b_idx}")

        hylak_ids: list[int] = []
        dates: list[str] = []
        tmax_vals: list[float | None] = []
        precip_vals: list[float | None] = []

        for feat in info.get("features", []):
            props = feat["properties"]
            hid = int(props["Hylak_id"])
            # Keys look like '20150401_temperature_2m_max' and '20150401_total_precipitation_sum'
            day_map: dict[str, list[float | None]] = {}
            for k, v in props.items():
                if k.endswith("_temperature_2m_max"):
                    ds = k[:8]
                    entry = day_map.setdefault(ds, [None, None])
                    entry[0] = (float(v) - 273.15) if v is not None else None
                elif k.endswith("_total_precipitation_sum"):
                    ds = k[:8]
                    entry = day_map.setdefault(ds, [None, None])
                    entry[1] = max(0.0, float(v) * 1000.0) if v is not None else None

            for ds, (tmax_c, p_mm) in sorted(day_map.items()):
                hylak_ids.append(hid)
                dates.append(f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}")
                tmax_vals.append(tmax_c)
                precip_vals.append(p_mm)

        return pl.DataFrame(
            {
                "Hylak_id": pl.Series(hylak_ids, dtype=pl.Int64),
                "date": pl.Series(dates, dtype=pl.Utf8).str.to_date("%Y-%m-%d"),
                "tmax_c": pl.Series(tmax_vals, dtype=pl.Float32),
                "precip_mm": pl.Series(precip_vals, dtype=pl.Float32),
            }
        )

    parts: list[pl.DataFrame] = []
    t_start = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i, df_part in enumerate(pool.map(run_job, tasks), start=1):
            parts.append(df_part)
            if i % 15 == 0 or i == len(tasks):
                elapsed = time.time() - t_start
                print(f"  -> ERA5-Land progress: {i}/{len(tasks)} jobs ({elapsed:.1f}s elapsed)", flush=True)

    met_df = pl.concat(parts, rechunk=True)
    return met_df


def update_manifest(funnel: dict[str, Any], duration_s: float) -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    lakes_cnt = pl.scan_parquet(LAKES_META_OUT).select(pl.len()).collect().item()
    panel_cnt = pl.scan_parquet(PANEL_OUT).select(pl.len()).collect().item()
    panel_obs_cnt = (
        pl.scan_parquet(PANEL_OUT)
        .filter(pl.col("secchi_m").is_not_null())
        .select(pl.len())
        .collect()
        .item()
    )

    manifest["stage0_prepare_panel"] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(duration_s, 2),
        "meteorology_source": "Google Earth Engine ECMWF/ERA5_LAND/DAILY_AGGR (10 km catchment buffer mean)",
        "landcover_source": "Google Earth Engine ESA/WorldCover/v200 (terrestrial natural vegetation fraction)",
        "lake_boundary_source": "Google Earth Engine projects/sat-io/open-datasets/HydroLakes/lake_poly_v10 (100 m tolerance)",
        "funnel": funnel,
        "outputs": [
            {
                "path": str(LAKES_META_OUT.relative_to(ROOT)),
                "bytes": LAKES_META_OUT.stat().st_size,
                "rows": int(lakes_cnt),
                "sha256": sha256_file(LAKES_META_OUT),
            },
            {
                "path": str(PANEL_OUT.relative_to(ROOT)),
                "bytes": PANEL_OUT.stat().st_size,
                "rows": int(panel_cnt),
                "clarity_obs_rows": int(panel_obs_cnt),
                "sha256": sha256_file(PANEL_OUT),
            },
        ],
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("=== Stage 0 Step 3: Building High-Frequency Lake & Meteorology Panel ===")
    ee.Initialize()

    # 1. Extract candidate high-frequency sites via DuckDB
    cand_df, funnel = extract_candidate_sites_duckdb()

    # 2. Match candidate sites to HydroLAKES v1.0 polygons via GEE
    site_hl_df = match_sites_to_hydrolakes_gee(cand_df)
    funnel["candidate_sites_sent_to_gee"] = int(cand_df.height)
    funnel["sites_matched_to_hydrolakes"] = int(site_hl_df.height)

    # 3. Aggregate daily observations to lake level (Hylak_id, obs_date)
    tmp_cand_obs = DATA_PROC / "_tmp_stage0_cand_obs.parquet"
    cand_obs = pl.read_parquet(tmp_cand_obs)

    lake_obs_all = (
        cand_obs.join(site_hl_df, on="SiteID", how="inner")
        .filter(
            (pl.col("Lake_area") >= MIN_LAKE_AREA_KM2)
            & (pl.col("Lake_area") <= MAX_LAKE_AREA_KM2)
            & (pl.col("Depth_avg") > 0)
            & (pl.col("lat") >= 0)  # AquaSat is Northern Hemisphere (US/CONUS/AK/HI)
        )
    )

    lake_daily = (
        lake_obs_all.group_by(["Hylak_id", "obs_date", "year", "month"])
        .agg(
            pl.col("secchi_m").median().cast(pl.Float32).alias("secchi_m"),
            pl.len().cast(pl.Int16).alias("n_sites_day"),
        )
    )

    # Compute lake-level stats and select top TARGET_MAX_LAKES high-frequency lakes
    lake_coords = (
        lake_obs_all.group_by("Hylak_id")
        .agg(
            pl.col("lat").mean().alias("lat"),
            pl.col("lon").mean().alias("lon"),
            pl.col("Lake_name").first(),
            pl.col("Country").first(),
            pl.col("Continent").first(),
            pl.col("Lake_type").first(),
            pl.col("Lake_area").first(),
            pl.col("Depth_avg").first(),
            pl.col("Res_time").first(),
            pl.col("Vol_total").first(),
            pl.col("Wshd_area").first(),
            pl.col("Elevation").first(),
            pl.col("Pour_lat").first(),
            pl.col("Pour_long").first(),
        )
    )

    lake_stats = (
        lake_daily.group_by("Hylak_id")
        .agg(
            pl.len().alias("n_obs"),
            pl.col("year").n_unique().alias("n_years"),
            pl.col("year").min().alias("min_year"),
            pl.col("year").max().alias("max_year"),
            (pl.col("year").max() - pl.col("year").min()).alias("yr_span"),
            pl.col("secchi_m").mean().alias("mean_secchi_m"),
            pl.col("secchi_m").median().alias("median_secchi_m"),
        )
        .filter(
            (pl.col("n_obs") >= MIN_OBS)
            & (pl.col("yr_span") >= MIN_YR_SPAN)
            & (pl.col("n_years") >= 5)
        )
        .with_columns((pl.col("n_obs") / pl.col("n_years")).alias("obs_per_active_year"))
    )

    funnel["unique_hydrolakes_eligible"] = int(lake_stats.height)

    selected_lakes = (
        lake_stats.join(lake_coords, on="Hylak_id", how="inner")
        .sort(["n_obs", "obs_per_active_year"], descending=True)
        .head(TARGET_MAX_LAKES)
    )
    funnel["selected_pilot_lakes"] = int(selected_lakes.height)
    print(
        f"[INFO] Selected {selected_lakes.height} high-frequency HydroLAKES lakes "
        f"(median n_obs={selected_lakes['n_obs'].median():.0f}, "
        f"median obs/yr={selected_lakes['obs_per_active_year'].median():.1f}, "
        f"depth median={selected_lakes['Depth_avg'].median():.1f} m)"
    )

    # Filter daily clarity observations to selected lakes and compute deseasonalized Delta Z_SD^*
    sel_ids = selected_lakes.select("Hylak_id")
    clarity_df = lake_daily.join(sel_ids, on="Hylak_id", how="inner").rename({"obs_date": "date"})

    # Compute lake-month baseline mean (fallback to lake warm-season mean if month has < 3 obs)
    lake_mean = clarity_df.group_by("Hylak_id").agg(pl.col("secchi_m").mean().alias("mu_lake_all"))
    lake_mo_mean = clarity_df.group_by(["Hylak_id", "month"]).agg(
        pl.col("secchi_m").mean().alias("mu_lake_mo_raw"),
        pl.len().alias("n_mo_obs"),
    )

    clarity_df = (
        clarity_df.join(lake_mo_mean, on=["Hylak_id", "month"], how="left")
        .join(lake_mean, on="Hylak_id", how="left")
        .with_columns(
            pl.when(pl.col("n_mo_obs") >= 3)
            .then(pl.col("mu_lake_mo_raw"))
            .otherwise(pl.col("mu_lake_all"))
            .cast(pl.Float32)
            .alias("mu_lake_month")
        )
        .with_columns(
            ((pl.col("secchi_m") - pl.col("mu_lake_month")) / pl.col("mu_lake_month"))
            .cast(pl.Float32)
            .alias("delta_zsd_star"),
            (pl.col("secchi_m") / pl.col("mu_lake_month"))
            .log()
            .cast(pl.Float32)
            .alias("log_zsd_anom"),
        )
        .select(["Hylak_id", "date", "secchi_m", "mu_lake_month", "delta_zsd_star", "log_zsd_anom", "n_sites_day"])
    )
    funnel["selected_lake_clarity_obs"] = int(clarity_df.height)

    # 4. Extract ESA WorldCover terrestrial natural vegetation fraction
    wc_df = extract_worldcover_nat_veg_gee(selected_lakes)
    selected_lakes = selected_lakes.join(wc_df, on="Hylak_id", how="left")

    # 5. Extract ERA5-Land daily Tmax & Precip (1990-2019, Apr 1 - Nov 30)
    met_df = extract_era5_land_daily_gee(selected_lakes)

    # Verify non-null meteorology coverage
    valid_met_lakes = (
        met_df.group_by("Hylak_id")
        .agg(pl.col("tmax_c").is_not_null().mean().alias("met_cov"))
        .filter(pl.col("met_cov") >= 0.95)
        .select("Hylak_id")
    )
    n_before_met = selected_lakes.height
    selected_lakes = selected_lakes.join(valid_met_lakes, on="Hylak_id", how="inner")
    if selected_lakes.height < n_before_met:
        print(f"[INFO] Dropped {n_before_met - selected_lakes.height} lakes with <95% ERA5-Land coverage.")
    funnel["lakes_with_complete_meteorology"] = int(selected_lakes.height)

    # Join daily meteorology with in-situ clarity observations
    panel_df = (
        met_df.join(selected_lakes.select("Hylak_id"), on="Hylak_id", how="inner")
        .join(clarity_df, on=["Hylak_id", "date"], how="left")
        .with_columns(
            pl.col("date").dt.year().cast(pl.Int16).alias("year"),
            pl.col("date").dt.month().cast(pl.Int8).alias("month"),
            pl.col("date").dt.ordinal_day().cast(pl.Int16).alias("doy"),
        )
        .sort(["Hylak_id", "date"])
    )

    # Save compressed Parquet outputs
    selected_lakes.write_parquet(LAKES_META_OUT, compression="zstd")
    panel_df.write_parquet(PANEL_OUT, compression="zstd")

    # Clean up temporary file
    if tmp_cand_obs.exists():
        tmp_cand_obs.unlink()

    duration_s = time.time() - t0
    update_manifest(funnel, duration_s)

    print(f"[DONE] Stage 0 Step 3 completed in {duration_s:.1f}s")
    print(f"  -> Metadata: {LAKES_META_OUT} ({selected_lakes.height} lakes)")
    print(f"  -> Daily Panel: {PANEL_OUT} ({panel_df.height:,} rows, {clarity_df.height:,} in-situ Z_SD obs)")
    print(f"  -> Natural veg frac quantiles: {selected_lakes['nat_veg_frac'].drop_nulls().quantile(0.25):.2f} / {selected_lakes['nat_veg_frac'].drop_nulls().median():.2f} / {selected_lakes['nat_veg_frac'].drop_nulls().quantile(0.75):.2f}")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        log_error_and_exit("unhandled_exception", exc)
