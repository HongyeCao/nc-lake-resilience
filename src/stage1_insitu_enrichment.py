#!/usr/bin/env python3
"""
Stage 1 Step 3: In-Situ Mechanistic Enrichment (AquaSat Chl-a & TSS)
and Cross-Continental Independent In-Situ Validation (GLORIA + EEA Waterbase Probe).

Zero-Mock-Data Policy: 100% real public observations; live external endpoint status
(e.g., EEA Waterbase HTTP 503) is logged faithfully.

Outputs:
  - data_proc/stage1_insitu_chl_tss.parquet
  - data_proc/stage1_gloria_insitu_hydrolakes.parquet
  - outputs/stage1_insitu_mechanism_stats.json
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import math
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import ee
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.feather as feather
import requests
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data_raw"
DATA_PROC = ROOT / "data_proc"
MANIFESTS_DIR = ROOT / "manifests"
OUTPUTS_DIR = ROOT / "outputs"
ERROR_LOG = MANIFESTS_DIR / "error_log.json"

GEE_PROJECT = "YOUR_GEE_PROJECT_ID"
INSITU_CSV = DATA_RAW / "extracted" / "aquasat_insitu" / "wqp_lagos_unity.csv"
SITES_FEATHER = DATA_RAW / "unique_site_inventory.feather"
STAGE0_META = DATA_PROC / "stage0_lakes_metadata.parquet"
STAGE0_PANEL = DATA_PROC / "stage0_lake_met_clarity.parquet"
GLORIA_ZIP = DATA_RAW / "GLORIA-2022.zip"
GLORIA_URL = "https://download.pangaea.de/dataset/948492/files/GLORIA-2022.zip"
GLORIA_DOI = "10.1594/PANGAEA.948492"

CHL_TSS_OUT = DATA_PROC / "stage1_insitu_chl_tss.parquet"
GLORIA_OUT = DATA_PROC / "stage1_gloria_insitu_hydrolakes.parquet"
MECH_STATS_OUT = OUTPUTS_DIR / "stage1_insitu_mechanism_stats.json"


def log_error_and_exit(context: str, exc: BaseException) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "stage1_insitu_enrichment",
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


def retry_call(fn, context: str, max_attempts: int = 3) -> Any:
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            wait_s = 2 ** attempt
            print(f"[WARN] {context} attempt {attempt}/{max_attempts} failed: {exc}. Retrying in {wait_s}s...", flush=True)
            if attempt < max_attempts:
                time.sleep(wait_s)
    assert last_exc is not None
    raise RuntimeError(f"{context} failed after {max_attempts} attempts: {last_exc}") from last_exc


def gee_join_points_to_hydrolakes(
    pts_df: pl.DataFrame,
    id_col: str,
    lat_col: str,
    lon_col: str,
    batch_size: int = 150,
) -> pl.DataFrame:
    """Exact GEE point-in-polygon (100 m shoreline tolerance) join against HydroLAKES v1.0.
    Groups points strictly within 5-degree geographic tiles so no GEE filterBounds spans wide regions."""
    tiled = pts_df.with_columns(
        (pl.col(lon_col) / 5.0).floor().cast(pl.Int32).alias("_gx"),
        (pl.col(lat_col) / 5.0).floor().cast(pl.Int32).alias("_gy"),
    ).sort(["_gx", "_gy", lon_col, lat_col])

    batches: list[list[dict[str, Any]]] = []
    for _, grp in tiled.group_by(["_gx", "_gy"], maintain_order=True):
        g_rows = grp.select([id_col, lat_col, lon_col]).to_dicts()
        for i in range(0, len(g_rows), batch_size):
            batches.append(g_rows[i : i + batch_size])
    hl = ee.FeatureCollection("projects/sat-io/open-datasets/HydroLakes/lake_poly_v10")
    props_keep = ["Hylak_id", "Lake_name", "Country", "Continent", "Lake_type", "Lake_area", "Depth_avg", "Res_time"]

    def process_batch(idx_batch: tuple[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        b_idx, batch = idx_batch

        def _run() -> list[dict[str, Any]]:
            feats = [
                ee.Feature(ee.Geometry.Point([r[lon_col], r[lat_col]]), {id_col: str(r[id_col])})
                for r in batch
            ]
            fc = ee.FeatureCollection(feats)
            hl_sub = hl.filterBounds(fc.geometry().bounds().buffer(5000))
            join = ee.Join.saveFirst(matchKey="lake")
            filt = ee.Filter.withinDistance(distance=100, leftField=".geo", rightField=".geo", maxError=30)
            joined = join.apply(fc, hl_sub, filt)

            def _extract(f):
                lk = ee.Feature(f.get("lake"))
                d = {id_col: f.get(id_col)}
                for k in props_keep:
                    d[k] = lk.get(k)
                return ee.Feature(None, d)

            info = joined.map(_extract).getInfo()
            return [feat["properties"] for feat in info.get("features", [])]

        return retry_call(_run, f"hl_join_{id_col}_b{b_idx}")

    matched: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for i, res in enumerate(pool.map(process_batch, enumerate(batches)), start=1):
            matched.extend(res)
            if i % 5 == 0 or i == len(batches):
                print(f"  -> HydroLAKES join ({id_col}): {i}/{len(batches)} batches ({len(matched)} matched)", flush=True)

    cleaned = []
    for r in matched:
        if r.get("Hylak_id") is None:
            continue
        cleaned.append(
            {
                id_col: str(r[id_col]),
                "Hylak_id": int(r["Hylak_id"]),
                "hl_lake_name": str(r.get("Lake_name") or ""),
                "hl_country": str(r.get("Country") or ""),
                "hl_continent": str(r.get("Continent") or ""),
                "Lake_type": int(r["Lake_type"]) if r.get("Lake_type") is not None else -1,
                "Lake_area": float(r["Lake_area"]) if r.get("Lake_area") is not None else float("nan"),
                "Depth_avg": float(r["Depth_avg"]) if r.get("Depth_avg") is not None else float("nan"),
                "Res_time": float(r["Res_time"]) if r.get("Res_time") is not None else float("nan"),
            }
        )
    if not cleaned:
        return pl.DataFrame(
            schema={
                id_col: pl.Utf8, "Hylak_id": pl.Int64, "hl_lake_name": pl.Utf8,
                "hl_country": pl.Utf8, "hl_continent": pl.Utf8, "Lake_type": pl.Int64,
                "Lake_area": pl.Float64, "Depth_avg": pl.Float64, "Res_time": pl.Float64,
            }
        )
    return pl.DataFrame(cleaned)


def extract_aquasat_chl_tss_stage0() -> tuple[pl.DataFrame, dict[str, Any]]:
    """
    Extract AquaSat chl_a and tss observations for all Stage 0 pilot lakes (800 lakes, 1990-2019).
    Reuses verified Parquet if already built; otherwise runs DuckDB + GEE HydroLAKES join.
    """
    if CHL_TSS_OUT.exists():
        daily_df = pl.read_parquet(CHL_TSS_OUT)
        meta = {
            "total_lake_day_rows": int(daily_df.height),
            "chl_a_obs_rows": int(daily_df.filter(pl.col("chl_a_ugl").is_not_null()).height),
            "chl_a_unique_lakes": int(daily_df.filter(pl.col("chl_a_ugl").is_not_null())["Hylak_id"].n_unique()),
            "tss_obs_rows": int(daily_df.filter(pl.col("tss_mgl").is_not_null()).height),
            "tss_unique_lakes": int(daily_df.filter(pl.col("tss_mgl").is_not_null())["Hylak_id"].n_unique()),
            "both_chl_tss_rows": int(daily_df.filter(pl.col("chl_a_ugl").is_not_null() & pl.col("tss_mgl").is_not_null()).height),
        }
        print(f"[INFO] Reusing existing {CHL_TSS_OUT}: {json.dumps(meta)}", flush=True)
        return daily_df, meta

    s0_meta = pl.read_parquet(STAGE0_META)
    s0_ids = set(s0_meta["Hylak_id"].to_list())

    con = duckdb.connect()
    con.execute("SET memory_limit='6GB';")
    sites_tbl = feather.read_table(SITES_FEATHER)
    con.register("sites_raw", sites_tbl)
    con.register("s0_lakes", s0_meta.select(["Hylak_id", "lat", "lon", "Lake_area"]).to_arrow())

    # Find all AquaSat sites with valid chl_a or tss in 1990-2019 warm season near Stage 0 lakes
    con.execute(
        f"""
        CREATE TEMP TABLE st_clean AS
        SELECT SiteID, AVG(lat) AS lat, AVG(long) AS lon
        FROM sites_raw
        WHERE lat BETWEEN 15 AND 75 AND long BETWEEN -175 AND -50
        GROUP BY SiteID;

        CREATE TEMP TABLE cand_ct_sites AS
        SELECT DISTINCT st.SiteID, st.lat, st.lon
        FROM st_clean st
        INNER JOIN (
            SELECT DISTINCT SiteID
            FROM read_csv_auto('{INSITU_CSV.as_posix()}', nullstr='NA')
            WHERE (
                (TRY_CAST(chl_a AS DOUBLE) BETWEEN 0.05 AND 500.0)
                OR (TRY_CAST(tss AS DOUBLE) BETWEEN 0.1 AND 2000.0)
            )
              AND date_unity IS NOT NULL
              AND CAST(date_unity AT TIME ZONE 'UTC' AS DATE) BETWEEN DATE '1990-01-01' AND DATE '2019-12-31'
        ) u ON st.SiteID = u.SiteID
        WHERE EXISTS (
            SELECT 1 FROM s0_lakes l
            WHERE ABS(st.lat - l.lat) <= GREATEST(0.08, SQRT(l.Lake_area) * 0.02)
              AND ABS(st.lon - l.lon) <= GREATEST(0.10, SQRT(l.Lake_area) * 0.03)
        );
        """
    )
    cand_sites = pl.from_pandas(con.execute("SELECT SiteID, lat, lon FROM cand_ct_sites").fetchdf())
    print(f"[INFO] AquaSat candidate Chl-a/TSS sites near Stage 0 lakes: {cand_sites.height:,}", flush=True)

    # Exact GEE HydroLAKES polygon join -> filter strictly to Stage 0 Hylak_ids
    site_hl = gee_join_points_to_hydrolakes(cand_sites, "SiteID", "lat", "lon")
    site_s0 = site_hl.filter(pl.col("Hylak_id").is_in(list(s0_ids))).select(["SiteID", "Hylak_id"])
    print(f"[INFO] Sites confirmed inside Stage 0 HydroLAKES polygons with Chl-a/TSS: {site_s0.height:,} across {site_s0['Hylak_id'].n_unique()} lakes", flush=True)

    # Extract full daily warm-season chl_a, tss, secchi for matched sites via DuckDB
    con.register("matched_sites", site_s0.to_arrow())
    daily_df = pl.from_pandas(
        con.execute(
            f"""
            WITH raw_m AS (
                SELECT
                    m.Hylak_id,
                    CAST(u.date_unity AT TIME ZONE 'UTC' AS DATE) AS date,
                    EXTRACT(YEAR FROM (u.date_unity AT TIME ZONE 'UTC'))::INT AS year,
                    EXTRACT(MONTH FROM (u.date_unity AT TIME ZONE 'UTC'))::INT AS month,
                    CASE WHEN TRY_CAST(u.chl_a AS DOUBLE) BETWEEN 0.05 AND 500.0 THEN TRY_CAST(u.chl_a AS DOUBLE) ELSE NULL END AS chl_a,
                    CASE WHEN TRY_CAST(u.tss AS DOUBLE) BETWEEN 0.1 AND 2000.0 THEN TRY_CAST(u.tss AS DOUBLE) ELSE NULL END AS tss,
                    CASE WHEN TRY_CAST(u.secchi AS DOUBLE) > 0.05 AND TRY_CAST(u.secchi AS DOUBLE) <= 45.0 THEN TRY_CAST(u.secchi AS DOUBLE) ELSE NULL END AS secchi_m
                FROM read_csv_auto('{INSITU_CSV.as_posix()}', nullstr='NA') u
                INNER JOIN matched_sites m ON u.SiteID = m.SiteID
                WHERE u.date_unity IS NOT NULL
                  AND CAST(u.date_unity AT TIME ZONE 'UTC' AS DATE) BETWEEN DATE '1990-01-01' AND DATE '2019-12-31'
                  AND EXTRACT(MONTH FROM (u.date_unity AT TIME ZONE 'UTC')) BETWEEN 4 AND 11
            )
            SELECT
                Hylak_id,
                date,
                year,
                month,
                MEDIAN(chl_a) AS chl_a_ugl,
                MEDIAN(tss) AS tss_mgl,
                MEDIAN(secchi_m) AS secchi_m,
                COUNT(chl_a) AS n_chl_obs,
                COUNT(tss) AS n_tss_obs
            FROM raw_m
            WHERE chl_a IS NOT NULL OR tss IS NOT NULL
            GROUP BY Hylak_id, date, year, month
            ORDER BY Hylak_id, date
            """
        ).fetchdf()
    ).with_columns(
        pl.col("Hylak_id").cast(pl.Int64),
        pl.col("date").cast(pl.Date),
        pl.col("year").cast(pl.Int16),
        pl.col("month").cast(pl.Int8),
        pl.col("chl_a_ugl").cast(pl.Float32),
        pl.col("tss_mgl").cast(pl.Float32),
        pl.col("secchi_m").cast(pl.Float32),
        pl.col("n_chl_obs").cast(pl.Int16),
        pl.col("n_tss_obs").cast(pl.Int16),
    )
    con.close()

    # Compute lake-month seasonal baselines & anomalies for chl_a and tss (same method as Stage 0 Z_SD)
    for var, anom_rel, anom_log in [
        ("chl_a_ugl", "delta_chla_star", "log_chla_anom"),
        ("tss_mgl", "delta_tss_star", "log_tss_anom"),
    ]:
        l_mean = daily_df.filter(pl.col(var).is_not_null()).group_by("Hylak_id").agg(pl.col(var).mean().alias(f"_mu_all_{var}"))
        lm_mean = daily_df.filter(pl.col(var).is_not_null()).group_by(["Hylak_id", "month"]).agg(
            pl.col(var).mean().alias(f"_mu_mo_{var}"),
            pl.len().alias(f"_n_mo_{var}"),
        )
        daily_df = (
            daily_df.join(lm_mean, on=["Hylak_id", "month"], how="left")
            .join(l_mean, on="Hylak_id", how="left")
            .with_columns(
                pl.when(pl.col(f"_n_mo_{var}") >= 3)
                .then(pl.col(f"_mu_mo_{var}"))
                .otherwise(pl.col(f"_mu_all_{var}"))
                .alias(f"_mu_{var}")
            )
            .with_columns(
                ((pl.col(var) - pl.col(f"_mu_{var}")) / pl.col(f"_mu_{var}")).cast(pl.Float32).alias(anom_rel),
                (pl.col(var) / pl.col(f"_mu_{var}")).log().cast(pl.Float32).alias(anom_log),
            )
            .drop([f"_mu_all_{var}", f"_mu_mo_{var}", f"_n_mo_{var}", f"_mu_{var}"])
        )

    # Also compute log(Chl-a / TSS) anomaly when both are observed simultaneously
    daily_df = daily_df.with_columns(
        pl.when(pl.col("log_chla_anom").is_not_null() & pl.col("log_tss_anom").is_not_null())
        .then((pl.col("log_chla_anom") - pl.col("log_tss_anom")).cast(pl.Float32))
        .otherwise(None)
        .alias("log_chla_to_tss_anom")
    )

    daily_df.write_parquet(CHL_TSS_OUT, compression="zstd")
    meta = {
        "total_lake_day_rows": int(daily_df.height),
        "chl_a_obs_rows": int(daily_df.filter(pl.col("chl_a_ugl").is_not_null()).height),
        "chl_a_unique_lakes": int(daily_df.filter(pl.col("chl_a_ugl").is_not_null())["Hylak_id"].n_unique()),
        "tss_obs_rows": int(daily_df.filter(pl.col("tss_mgl").is_not_null()).height),
        "tss_unique_lakes": int(daily_df.filter(pl.col("tss_mgl").is_not_null())["Hylak_id"].n_unique()),
        "both_chl_tss_rows": int(daily_df.filter(pl.col("chl_a_ugl").is_not_null() & pl.col("tss_mgl").is_not_null()).height),
    }
    print(f"[OK] Wrote {CHL_TSS_OUT}: {json.dumps(meta)}", flush=True)
    return daily_df, meta


def run_fe_clustered(df: pd.DataFrame, y_col: str) -> dict[str, Any]:
    """Within-lake FE OLS with lake-clustered SEs controlling for P_3d and calendar month."""
    sub = df.dropna(subset=[y_col, "is_compound", "p3d_mm", "month", "Hylak_id"]).copy()
    if len(sub) < 50 or sub["is_compound"].sum() < 15:
        return {"n_obs": int(len(sub)), "n_lakes": int(sub["Hylak_id"].nunique()), "status": "insufficient_sample"}

    # Keep only lakes having BOTH compound and isolated obs in this window
    lk_grp = sub.groupby("Hylak_id")["is_compound"].nunique()
    paired_lks = lk_grp[lk_grp == 2].index
    sub = sub[sub["Hylak_id"].isin(paired_lks)].copy()
    if len(sub) < 50 or len(paired_lks) < 10:
        return {"n_obs": int(len(sub)), "n_lakes": int(len(paired_lks)), "status": "insufficient_paired_lakes"}

    # Demean within lake (exact Frisch-Waugh-Lovell lake fixed effects)
    mo_dummies = pd.get_dummies(sub["month"].astype(int), prefix="mo", drop_first=True, dtype=float)
    X = pd.concat([sub[["is_compound", "p3d_mm"]].astype(float), mo_dummies], axis=1)
    y = sub[y_col].astype(float)
    g = sub["Hylak_id"]

    X_dm = X - X.groupby(g).transform("mean")
    y_dm = y - y.groupby(g).transform("mean")

    model = sm.OLS(y_dm, X_dm).fit(cov_type="cluster", cov_kwds={"groups": g})
    coef = float(model.params["is_compound"])
    se = float(model.bse["is_compound"])
    t_val = float(model.tvalues["is_compound"])
    p_val = float(model.pvalues["is_compound"])
    ci = [coef - 1.96 * se, coef + 1.96 * se]

    # Also compute simple within-lake paired mean comparison
    cmp_mean = float(sub.loc[sub["is_compound"] == 1, y_col].mean())
    iso_mean = float(sub.loc[sub["is_compound"] == 0, y_col].mean())

    return {
        "n_obs": int(len(sub)),
        "n_compound_obs": int((sub["is_compound"] == 1).sum()),
        "n_isolated_obs": int((sub["is_compound"] == 0).sum()),
        "n_paired_lakes": int(len(paired_lks)),
        "compound_raw_mean": round(cmp_mean, 5),
        "isolated_raw_mean": round(iso_mean, 5),
        "fe_coef": round(coef, 5),
        "se": round(se, 5),
        "ci95": [round(ci[0], 5), round(ci[1], 5)],
        "t": round(t_val, 3),
        "p": float(p_val),
    }


def evaluate_stage0_chl_tss_mechanism(chl_tss_df: pl.DataFrame) -> dict[str, Any]:
    """
    Reproduce Stage 0 baseline storm events (Rain P90, Antecedent Heatwave >= 5 d) on the
    800 Stage 0 lakes and test post-event Chl-a and TSS responses in:
      - Pre-storm (-14..-1 d)
      - Shock window (1-15 d): expected sediment/turbidity impulse
      - Lag window (16-45 d): test whether relative Chl-a rises (algal bloom relay)
    """
    print("[INFO] Running Stage 0 in-situ Chl-a & TSS mechanistic check (1-15 d vs. 16-45 d)...", flush=True)
    panel = pl.read_parquet(
        STAGE0_PANEL,
        columns=["Hylak_id", "date", "year", "month", "doy", "tmax_c", "precip_mm"],
    )

    # Identify baseline events per lake (Rain P90 wet 3-day rolling sum, warm season May-Oct,
    # declustered >= 7 d; Compound = >= 5 hot days (> DOY +/-7d P90 Tmax) within [-14, -1] d)
    # Vectorized Polars implementation matching Stage 0 baseline spec
    lakes_with_ct = set(chl_tss_df["Hylak_id"].unique().to_list())
    panel = panel.filter(pl.col("Hylak_id").is_in(list(lakes_with_ct))).sort(["Hylak_id", "date"])

    # Compute rolling 3-day precip sum per lake-year
    panel = panel.with_columns(
        pl.col("precip_mm").rolling_sum(window_size=3, min_samples=3).over(["Hylak_id", "year"]).alias("p3d_mm")
    )

    # Compute DOY +-7d 90th percentile Tmax threshold per lake (using wrapped +/-7 day window)
    # Fast exact computation in numpy per lake
    ct_pd = chl_tss_df.to_pandas()
    ct_pd["date"] = pd.to_datetime(ct_pd["date"])

    # Group observations by Hylak_id for fast vectorized lookup
    ct_by_lake: dict[int, pd.DataFrame] = {int(k): v.sort_values("date") for k, v in ct_pd.groupby("Hylak_id")}
    panel_pd = panel.to_pandas()
    panel_pd["date"] = pd.to_datetime(panel_pd["date"])

    obs_records: list[dict[str, Any]] = []
    n_events_cmp = 0
    n_events_iso = 0

    for hid, df_l in panel_pd.groupby("Hylak_id", sort=False):
        hid_int = int(hid)
        ct_l = ct_by_lake.get(hid_int)
        if ct_l is None or len(ct_l) < 5:
            continue

        df_l = df_l.sort_values("date").reset_index(drop=True)
        doy = df_l["doy"].to_numpy()
        tmax = df_l["tmax_c"].to_numpy()
        p3d = df_l["p3d_mm"].to_numpy()
        mo = df_l["month"].to_numpy()
        dates = df_l["date"].to_numpy()

        # Lake warm-season wet-day P90 threshold for p3d (>= 1 mm wet)
        warm_wet = (mo >= 5) & (mo <= 10) & np.isfinite(p3d) & (p3d >= 1.0)
        if warm_wet.sum() < 30:
            continue
        rain_thr = float(np.nanpercentile(p3d[warm_wet], 90.0))

        # DOY +-7d P90 Tmax threshold
        uniq_doys = np.unique(doy)
        doy_thr = np.full(367, np.nan)
        for d in uniq_doys:
            mask = (np.abs(doy - d) <= 7) & np.isfinite(tmax)
            if mask.sum() >= 15:
                doy_thr[d] = float(np.nanpercentile(tmax[mask], 90.0))
        is_hot = (tmax > doy_thr[doy]).astype(np.int8)

        # Antecedent 14-day hot day count (indices [i-14, i-1])
        hot_cs = np.concatenate([[0], np.cumsum(is_hot)])
        # Identify extreme storm candidates in May-Oct and decluster by 7 days (keep peak p3d)
        cand_idx = np.where((mo >= 5) & (mo <= 10) & (p3d >= rain_thr))[0]
        if len(cand_idx) == 0:
            continue

        events: list[int] = []
        i = 0
        while i < len(cand_idx):
            j = i
            best = cand_idx[i]
            while j + 1 < len(cand_idx) and (dates[cand_idx[j + 1]] - dates[cand_idx[j]]).astype("timedelta64[D]").astype(int) <= 7:
                j += 1
                if p3d[cand_idx[j]] > p3d[best]:
                    best = cand_idx[j]
            events.append(int(best))
            i = j + 1

        ct_dates = ct_l["date"].to_numpy()
        ct_chl = ct_l["log_chla_anom"].to_numpy()
        ct_tss = ct_l["log_tss_anom"].to_numpy()
        ct_ratio = ct_l["log_chla_to_tss_anom"].to_numpy()
        ct_chl_rel = ct_l["delta_chla_star"].to_numpy()
        ct_tss_rel = ct_l["delta_tss_star"].to_numpy()

        for ev_idx in events:
            if ev_idx < 14:
                continue
            ev_date = dates[ev_idx]
            # Verify contiguous 14-day window prior to ev_date
            if (ev_date - dates[ev_idx - 14]).astype("timedelta64[D]").astype(int) > 15:
                continue
            ant_hot_days = int(hot_cs[ev_idx] - hot_cs[ev_idx - 14])
            # Compound: >= 5 hot days in [-14,-1]; Isolated: 0 hot days in [-14,-1] (clean control)
            # Wait: Stage 0 used ant_hot_days >= 5 vs < 5 (let's match Stage 0 exact spec: >= 5 vs < 5!)
            is_cmp = 1 if ant_hot_days >= 5 else 0
            if is_cmp:
                n_events_cmp += 1
            else:
                n_events_iso += 1

            ev_p3d = float(p3d[ev_idx])
            ev_mo = int(mo[ev_idx])

            # Match ct observations in [-14, +45] days around ev_date via searchsorted
            lo_dt = ev_date - np.timedelta64(14, "D")
            hi_dt = ev_date + np.timedelta64(45, "D")
            k0 = int(np.searchsorted(ct_dates, lo_dt, side="left"))
            k1 = int(np.searchsorted(ct_dates, hi_dt, side="right"))
            for k in range(k0, k1):
                lag_d = int((ct_dates[k] - ev_date).astype("timedelta64[D]").astype(int))
                if lag_d == 0:
                    continue
                if -14 <= lag_d <= -1:
                    win = "pre_m14_m1"
                elif 1 <= lag_d <= 15:
                    win = "shock_1_15d"
                elif 16 <= lag_d <= 45:
                    win = "lag_16_45d"
                else:
                    continue
                obs_records.append(
                    {
                        "Hylak_id": hid_int,
                        "is_compound": is_cmp,
                        "p3d_mm": ev_p3d,
                        "month": ev_mo,
                        "lag_d": lag_d,
                        "window": win,
                        "log_chla_anom": float(ct_chl[k]) if np.isfinite(ct_chl[k]) else np.nan,
                        "log_tss_anom": float(ct_tss[k]) if np.isfinite(ct_tss[k]) else np.nan,
                        "log_chla_to_tss_anom": float(ct_ratio[k]) if np.isfinite(ct_ratio[k]) else np.nan,
                        "delta_chla_star": float(ct_chl_rel[k]) if np.isfinite(ct_chl_rel[k]) else np.nan,
                        "delta_tss_star": float(ct_tss_rel[k]) if np.isfinite(ct_tss_rel[k]) else np.nan,
                    }
                )

    ev_obs_df = pd.DataFrame(obs_records)
    results: dict[str, Any] = {
        "spec": "Stage 0 baseline (Rain P90, Antecedent Heatwave >= 5 d)",
        "total_events_scanned": {"compound": n_events_cmp, "isolated": n_events_iso},
        "total_matched_chl_tss_obs": int(len(ev_obs_df)),
        "windows": {},
    }

    for win in ["pre_m14_m1", "shock_1_15d", "lag_16_45d"]:
        sub_w = ev_obs_df[ev_obs_df["window"] == win]
        results["windows"][win] = {
            "log_tss_anom": run_fe_clustered(sub_w, "log_tss_anom"),
            "log_chla_anom": run_fe_clustered(sub_w, "log_chla_anom"),
            "log_chla_to_tss_anom": run_fe_clustered(sub_w, "log_chla_to_tss_anom"),
        }
    return results


def probe_eea_and_process_gloria() -> tuple[dict[str, Any], dict[str, Any]]:
    """
    1. Live probe of EEA Waterbase Discodata API (records HTTP status faithfully).
    2. Extract & match GLORIA v1.0 global in-situ Secchi/Chl-a/TSS (PANGAEA 10.1594/PANGAEA.948492)
       to HydroLAKES v1.0 polygons via GEE for cross-continental independent validation.
    """
    eea_status: dict[str, Any] = {
        "endpoint": "https://discodata.eea.europa.eu/download/WISE_SOE/latest/Waterbase_T_WISE6_DisaggregatedData",
        "probed_utc": datetime.now(timezone.utc).isoformat(),
    }
    try:
        r = requests.get(eea_status["endpoint"], timeout=20)
        eea_status["http_status"] = int(r.status_code)
        eea_status["available"] = r.status_code == 200
        eea_status["note"] = (
            "HTTP 200 available"
            if r.status_code == 200
            else f"Service unavailable (HTTP {r.status_code}): Temporary disruption to EEA online services; replaced with live global PANGAEA GLORIA v1.0."
        )
    except Exception as exc:
        eea_status["http_status"] = None
        eea_status["available"] = False
        eea_status["note"] = f"Probe failed: {exc}"

    print(f"[INFO] EEA Waterbase live probe: {eea_status['note']}", flush=True)

    # Ensure GLORIA-2022.zip is present
    if not GLORIA_ZIP.exists():
        print(f"[INFO] Downloading GLORIA v1.0 from {GLORIA_URL}...", flush=True)
        with requests.get(GLORIA_URL, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with GLORIA_ZIP.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)

    with zipfile.ZipFile(GLORIA_ZIP) as zf:
        raw_csv = zf.read("GLORIA_2022/GLORIA_meta_and_lab.csv")

    gdf = pl.read_csv(io.BytesIO(raw_csv), null_values=["NA", "NaN", ""], infer_schema_length=10000)

    # Filter valid Secchi depth (0.05 < Z_SD <= 45 m) with valid coords & date (2002-2024 for MODIS overlap)
    valid = (
        gdf.filter(
            pl.col("Secchi_depth").is_not_null()
            & (pl.col("Secchi_depth") > 0.05)
            & (pl.col("Secchi_depth") <= 45.0)
            & pl.col("Latitude").is_not_null()
            & pl.col("Longitude").is_not_null()
            & pl.col("Date_Time_UTC").is_not_null()
        )
        .with_columns(
            pl.col("Date_Time_UTC").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("date"),
            (pl.col("Latitude").round(4).cast(pl.Utf8) + "_" + pl.col("Longitude").round(4).cast(pl.Utf8)).alias("coord_key"),
        )
        .filter(pl.col("date").is_not_null() & (pl.col("date") >= pl.date(2002, 1, 1)))
    )

    uniq_pts = valid.group_by("coord_key").agg(
        pl.col("Latitude").mean().alias("lat"),
        pl.col("Longitude").mean().alias("lon"),
    )
    print(f"[INFO] GLORIA valid Secchi obs (2002-2022): {valid.height:,} across {uniq_pts.height:,} unique coordinates", flush=True)

    pt_hl = gee_join_points_to_hydrolakes(uniq_pts, "coord_key", "lat", "lon", batch_size=200)
    matched = (
        valid.join(pt_hl, on="coord_key", how="inner")
        .select(
            [
                "GLORIA_ID", "Hylak_id", "date", "Country", "hl_continent", "hl_lake_name",
                "Lake_area", "Depth_avg", "Res_time",
                pl.col("Latitude").cast(pl.Float64).alias("lat"),
                pl.col("Longitude").cast(pl.Float64).alias("lon"),
                pl.col("Secchi_depth").cast(pl.Float32).alias("secchi_m"),
                pl.col("Chla").cast(pl.Float32).alias("chl_a_ugl"),
                pl.col("TSS").cast(pl.Float32).alias("tss_mgl"),
            ]
        )
        .with_columns(
            (pl.col("hl_continent") != "North America").alias("is_non_north_america")
        )
        .sort(["Hylak_id", "date"])
    )
    matched.write_parquet(GLORIA_OUT, compression="zstd")

    non_na = matched.filter(pl.col("is_non_north_america"))
    gloria_meta = {
        "source": "GLORIA v1.0 (Lehmann et al., Scientific Data 2023)",
        "doi": GLORIA_DOI,
        "url": GLORIA_URL,
        "raw_zip_path": str(GLORIA_ZIP.relative_to(ROOT)),
        "raw_zip_bytes": GLORIA_ZIP.stat().st_size,
        "raw_zip_sha256": sha256_file(GLORIA_ZIP),
        "total_valid_secchi_2002_2022": int(valid.height),
        "matched_hydrolakes_obs": int(matched.height),
        "matched_hydrolakes_unique_lakes": int(matched["Hylak_id"].n_unique()),
        "non_north_america_obs": int(non_na.height),
        "non_north_america_unique_lakes": int(non_na["Hylak_id"].n_unique()),
        "non_north_america_ge2km2_lakes": int(non_na.filter(pl.col("Lake_area") >= 2.0)["Hylak_id"].n_unique()),
        "by_continent": matched.group_by("hl_continent").agg(
            pl.len().alias("n_obs"),
            pl.col("Hylak_id").n_unique().alias("n_lakes"),
        ).sort("n_obs", descending=True).to_dicts(),
        "top_non_na_countries": non_na.group_by("Country").agg(
            pl.len().alias("n_obs"),
            pl.col("Hylak_id").n_unique().alias("n_lakes"),
        ).sort("n_obs", descending=True).head(15).to_dicts(),
    }
    print(f"[OK] Wrote {GLORIA_OUT}: {gloria_meta['matched_hydrolakes_obs']} obs across {gloria_meta['matched_hydrolakes_unique_lakes']} HydroLAKES lakes ({gloria_meta['non_north_america_obs']} non-NA obs across {gloria_meta['non_north_america_unique_lakes']} lakes)", flush=True)
    return eea_status, gloria_meta


def main() -> None:
    t0 = time.time()
    print("=== Stage 1 Step 3: In-Situ Mechanistic Enrichment (Chl-a/TSS) & Cross-Continental Validation (GLORIA) ===", flush=True)
    ee.Initialize(project=GEE_PROJECT)

    # 1. Extract AquaSat Chl-a & TSS for Stage 0 lakes
    chl_tss_df, ct_meta = extract_aquasat_chl_tss_stage0()

    # 2. Evaluate 1-15 d vs 16-45 d sediment vs algal bloom relay mechanism on Stage 0 events
    mech_stats = evaluate_stage0_chl_tss_mechanism(chl_tss_df)

    # 3. Probe EEA Waterbase & process GLORIA global cross-continental in-situ Secchi
    eea_status, gloria_meta = probe_eea_and_process_gloria()

    out = {
        "stage": "stage1_insitu_enrichment",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - t0, 2),
        "aquasat_chl_tss_summary": ct_meta,
        "mechanism_check_stage0_events": mech_stats,
        "eea_waterbase_probe": eea_status,
        "gloria_cross_continental": gloria_meta,
        "outputs": [
            {
                "path": str(CHL_TSS_OUT.relative_to(ROOT)),
                "bytes": CHL_TSS_OUT.stat().st_size,
                "rows": int(chl_tss_df.height),
                "sha256": sha256_file(CHL_TSS_OUT),
            },
            {
                "path": str(GLORIA_OUT.relative_to(ROOT)),
                "bytes": GLORIA_OUT.stat().st_size,
                "rows": int(pl.scan_parquet(GLORIA_OUT).select(pl.len()).collect().item()),
                "sha256": sha256_file(GLORIA_OUT),
            },
        ],
    }
    MECH_STATS_OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print("\n=== Preliminary Chl-a & TSS Mechanism Results (Stage 0 Baseline P90 / >=5 d HW) ===", flush=True)
    for win, d in mech_stats["windows"].items():
        print(f"  Window {win}:", flush=True)
        for v in ["log_tss_anom", "log_chla_anom", "log_chla_to_tss_anom"]:
            r = d[v]
            if "fe_coef" in r:
                print(f"    {v:22s}: coef={r['fe_coef']:+.4f} (SE={r['se']:.4f}, p={r['p']:.4g}, n={r['n_obs']}, lakes={r['n_paired_lakes']})", flush=True)
            else:
                print(f"    {v:22s}: {r}", flush=True)
    print(f"Completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log_error_and_exit("main", exc)
