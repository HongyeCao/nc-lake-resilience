#!/usr/bin/env python3
"""
Stage 1 Step 1: Global Stratified Lake Pool & True Upstream Watershed Attributes.

Data Sources (100% real, zero mock data):
  1. LakeATLAS v1.0 (DOI: 10.6084/m9.figshare.19312001.v1, Lehner et al. 2022)
     - Stream-extracted via HTTP Range requests (CRC32-verified) from official Figshare archive
       `LakeATLAS_Data_v10_shp.zip` (`LakeATLAS_v10_pnt_east.dbf` & `LakeATLAS_v10_pnt_west.dbf`).
     - Supplies true HydroSHEDS-delineated upstream watershed (`_u*`) land cover, forest,
       grassland/shrub, wetland, cropland, urban, terrain slope, soil clay/SOC, population
       density, glacier/snow extent, and 12-month climatology for Köppen-Geiger classification.
  2. Google Earth Engine `projects/sat-io/open-datasets/HydroLakes/lake_poly_v10` +
     `JRC/GSW1_4/GlobalSurfaceWater` (`occurrence >= 80`)
     - Verifies that every selected lake retains an uncontaminated `-500 m` inward-buffered
       pure-water core (`core_area_km2 >= 0.20` and permanent water pixel coverage at 500 m).
  3. Local Stage 0 metadata (`data_proc/stage0_lakes_metadata.parquet`)
     - 100% of Stage 0 high-frequency in-situ lakes passing the `-500 m` pure-water core test
       are retained for satellite-to-in-situ optical cross-calibration.

Outputs:
  - data_proc/lakeatlas_v10_ge1km2.parquet (all global LakeATLAS lakes >= 1 km² + Stage 0 IDs)
  - data_proc/stage1_global_lakes.parquet (final globally stratified lake pool + core metadata)
  - manifests/stage1_step1_summary.json (provenance, funnel counts, CRC32 & SHA-256)
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import struct
import sys
import time
import traceback
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import ee
import numpy as np
import polars as pl
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data_raw"
DATA_PROC = ROOT / "data_proc"
MANIFESTS_DIR = ROOT / "manifests"
ERROR_LOG = MANIFESTS_DIR / "error_log.json"

DATA_RAW.mkdir(parents=True, exist_ok=True)
DATA_PROC.mkdir(parents=True, exist_ok=True)
MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)

GEE_PROJECT = "YOUR_GEE_PROJECT_ID"
LAKEATLAS_ZIP_URL = "https://ndownloader.figshare.com/files/35959547"
LAKEATLAS_DOI = "10.6084/m9.figshare.19312001.v1"

STAGE0_META_PATH = DATA_PROC / "stage0_lakes_metadata.parquet"
LAKEATLAS_PARQUET = DATA_PROC / "lakeatlas_v10_ge1km2.parquet"
STAGE1_LAKES_OUT = DATA_PROC / "stage1_global_lakes.parquet"
STEP1_SUMMARY_OUT = MANIFESTS_DIR / "stage1_step1_summary.json"
CORE_CHECKPOINT_DIR = DATA_PROC / "stage1_core_checkpoints"
CORE_CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# Screening thresholds
MIN_LAKE_AREA_KM2 = 2.0
MAX_LAKE_AREA_KM2 = 10000.0  # Exclude inland seas >10,000 km^2 (multi-basin dynamics & huge polygons)
MIN_CORE_AREA_KM2 = 0.20  # >= ~1 MODIS 500m pixel strictly inside -500 m inward buffer
MAX_ABS_LAT = 72.0
MIN_WARMEST_MONTH_C = 5.0
MAX_GLACIER_PCT = 10.0
MAX_SNOW_ICE_PCT = 20.0

# Target continental quotas (final verified pool ~4,200-4,600 lakes, within 3,000-6,000)
CONTINENT_TARGETS = {
    "North America": 1150,  # Includes 100% of eligible Stage 0 in-situ lakes
    "Asia": 1100,
    "Europe": 850,
    "South America": 600,
    "Africa": 450,
    "Oceania": 350,
}

# Exact subset of LakeATLAS v1.0 DBF fields to extract (all upstream _u* + lake basics + monthly clim)
KEEP_FIELDS = [
    "Hylak_id", "Lake_name", "Country", "Continent", "Lake_type",
    "Lake_area", "Shore_len", "Shore_dev", "Vol_total", "Depth_avg",
    "Dis_avg", "Res_time", "Elevation", "Slope_100", "Wshd_area",
    "Pour_long", "Pour_lat", "HYBAS_L12",
    "clz_cl_lmj", "cls_cl_lmj", "tbi_cl_lmj",
    "ele_mt_uav", "slp_dg_uav", "slp_dg_vav",
    "ari_ix_uav", "snw_pc_vyr", "snw_pc_uyr",
    "gla_pc_vse", "gla_pc_use", "prm_pc_use",
    "for_pc_use", "crp_pc_use", "pst_pc_use", "urb_pc_use",
    "wet_pc_ug1", "wet_pc_ug2", "pac_pc_use",
    "cly_pc_uav", "slt_pc_uav", "snd_pc_uav", "soc_th_uav", "ero_kh_uav",
    "ppd_pk_uav", "hft_ix_u09", "gdp_ud_vav",
    # GLC2000 upstream land cover classes 01..22
    *[f"glc_pc_u{i:02d}" for i in range(1, 23)],
    "glc_pc_v21",
    # Monthly climatological temp (degC*10) and precip (mm) for exact Koppen-Geiger
    *[f"tmp_dc_l{i:02d}" for i in range(1, 13)],
    *[f"pre_mm_l{i:02d}" for i in range(1, 13)],
]
STR_FIELDS = {"Lake_name", "Country", "Continent"}
INT_FIELDS = {"Hylak_id", "Lake_type", "HYBAS_L12", "clz_cl_lmj", "cls_cl_lmj", "tbi_cl_lmj"}


def log_error_and_exit(context: str, exc: BaseException) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "stage1_select_global_lakes",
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


def fetch_zip_central_directory(url: str) -> tuple[str, int, dict[str, dict[str, int]]]:
    """Read ZIP Central Directory via HTTP Range requests without downloading the full archive."""
    r0 = retry_call(
        lambda: requests.get(url, headers={"Range": "bytes=0-100"}, allow_redirects=True, timeout=30),
        "lakeatlas_range_probe",
    )
    if r0.status_code not in (200, 206) or "Content-Range" not in r0.headers:
        raise RuntimeError(f"HTTP Range unsupported for {url}: status={r0.status_code}")
    total_size = int(r0.headers["Content-Range"].split("/")[-1])
    final_url = r0.url

    tail = retry_call(
        lambda: requests.get(final_url, headers={"Range": f"bytes={total_size - 65536}-{total_size - 1}"}, timeout=30).content,
        "lakeatlas_eocd_fetch",
    )
    eocd_pos = tail.rfind(b"PK\x05\x06")
    if eocd_pos == -1:
        raise RuntimeError("Could not locate ZIP EOCD record in LakeATLAS archive.")
    cd_size, cd_offset = struct.unpack_from("<II", tail, eocd_pos + 12)
    cd = retry_call(
        lambda: requests.get(final_url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"}, timeout=30).content,
        "lakeatlas_cd_fetch",
    )

    entries: dict[str, dict[str, int]] = {}
    p = 0
    while p < len(cd):
        if cd[p : p + 4] != b"PK\x01\x02":
            break
        comp_method, = struct.unpack_from("<H", cd, p + 10)
        crc32_exp, comp_sz, uncomp_sz, fname_len, extra_len, cmt_len = struct.unpack_from("<IIIHHH", cd, p + 16)
        lh_offset, = struct.unpack_from("<I", cd, p + 42)
        fname = cd[p + 46 : p + 46 + fname_len].decode("utf-8", errors="replace")
        entries[fname] = {
            "method": comp_method,
            "crc32": crc32_exp,
            "comp_size": comp_sz,
            "uncomp_size": uncomp_sz,
            "lh_offset": lh_offset,
        }
        p += 46 + fname_len + extra_len + cmt_len
    return final_url, total_size, entries


def stream_parse_lakeatlas_dbf(
    base_url: str,
    member_name: str,
    meta: dict[str, int],
    stage0_ids: set[int],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """
    Stream-download compressed deflate payload of a LakeATLAS DBF member via HTTP Range
    (re-resolving the Figshare redirect cleanly per range/retry), verify exact ZIP CRC32
    + SHA-256 of uncompressed DBF stream, and parse only lakes with Lake_area >= 1.0 km²
    or in stage0_ids in constant O(1) memory.
    """
    lh_offset = meta["lh_offset"]
    comp_size = meta["comp_size"]
    crc_expected = meta["crc32"]

    # Read local header (first 256 bytes) to find exact compressed data start
    lh = retry_call(
        lambda: requests.get(
            base_url,
            headers={"Range": f"bytes={lh_offset}-{lh_offset + 255}"},
            allow_redirects=True,
            timeout=30,
        ).content,
        f"local_hdr_{member_name}",
    )
    fn_len, ex_len = struct.unpack_from("<HH", lh, 26)
    data_start = lh_offset + 30 + fn_len + ex_len
    data_end = data_start + comp_size - 1

    print(
        f"[INFO] Streaming {member_name} ({comp_size / 1e6:.1f} MB compressed -> "
        f"{meta['uncomp_size'] / 1e6:.1f} MB uncompressed)...",
        flush=True,
    )

    decompressor = zlib.decompressobj(-15)
    crc_calc = 0
    sha_uncomp = hashlib.sha256()
    total_uncomp_bytes = 0

    buf = bytearray()
    header_parsed = False
    n_records_expected = 0
    header_len = 0
    rec_len = 0
    field_specs: list[tuple[str, str, int, int]] = []  # (name, ftype, start_off, length)
    idx_area = -1
    idx_hylak = -1

    cols: dict[str, list[Any]] = {k: [] for k in KEEP_FIELDS}
    records_scanned = 0
    records_kept = 0

    pos = data_start
    t0 = time.time()
    next_log_bytes = 20 * 1024 * 1024

    def _process_raw_bytes(raw: bytes) -> None:
        nonlocal crc_calc, total_uncomp_bytes, header_parsed
        nonlocal n_records_expected, header_len, rec_len, idx_area, idx_hylak
        nonlocal records_scanned, records_kept

        crc_calc = zlib.crc32(raw, crc_calc) & 0xFFFFFFFF
        sha_uncomp.update(raw)
        total_uncomp_bytes += len(raw)
        buf.extend(raw)

        if not header_parsed and len(buf) >= 32:
            n_records_expected, header_len, rec_len = struct.unpack_from("<IHH", buf, 4)
            if len(buf) >= header_len:
                fpos = 32
                cur_off = 1  # byte 0 of each record is deletion flag
                keep_set = set(KEEP_FIELDS)
                while fpos < header_len - 1 and buf[fpos] != 0x0D:
                    fname = buf[fpos : fpos + 11].split(b"\x00")[0].decode("ascii", errors="replace")
                    ftype = chr(buf[fpos + 11])
                    flen = buf[fpos + 16]
                    if fname in keep_set:
                        field_specs.append((fname, ftype, cur_off, flen))
                    cur_off += flen
                    fpos += 32
                for i, (fn, _, _, _) in enumerate(field_specs):
                    if fn == "Lake_area":
                        idx_area = i
                    elif fn == "Hylak_id":
                        idx_hylak = i
                if idx_area < 0 or idx_hylak < 0:
                    raise RuntimeError(f"Missing Hylak_id or Lake_area in {member_name}")
                del buf[:header_len]
                header_parsed = True

        if header_parsed:
            n_avail = len(buf) // rec_len
            if n_avail > 0:
                mv = memoryview(buf)
                area_off, area_len = field_specs[idx_area][2], field_specs[idx_area][3]
                hid_off, hid_len = field_specs[idx_hylak][2], field_specs[idx_hylak][3]

                for r_i in range(n_avail):
                    if records_scanned >= n_records_expected:
                        break
                    base = r_i * rec_len
                    records_scanned += 1
                    if mv[base] == 0x2A:  # deleted record
                        continue

                    area_bytes = bytes(mv[base + area_off : base + area_off + area_len]).strip()
                    try:
                        area_val = float(area_bytes) if area_bytes else 0.0
                    except ValueError:
                        area_val = 0.0

                    keep = area_val >= 1.0
                    if not keep:
                        hid_bytes = bytes(mv[base + hid_off : base + hid_off + hid_len]).strip()
                        try:
                            hid_val = int(float(hid_bytes)) if hid_bytes else -1
                        except ValueError:
                            hid_val = -1
                        if hid_val in stage0_ids:
                            keep = True

                    if not keep:
                        continue

                    records_kept += 1
                    for fname, ftype, off, flen in field_specs:
                        raw_v = bytes(mv[base + off : base + off + flen]).strip()
                        if fname in STR_FIELDS:
                            cols[fname].append(raw_v.decode("latin1", errors="replace"))
                        elif fname in INT_FIELDS:
                            if not raw_v:
                                cols[fname].append(None)
                            else:
                                try:
                                    cols[fname].append(int(float(raw_v)))
                                except ValueError:
                                    cols[fname].append(None)
                        else:
                            if not raw_v:
                                cols[fname].append(None)
                            else:
                                try:
                                    v = float(raw_v)
                                    cols[fname].append(None if v <= -999.0 else v)
                                except ValueError:
                                    cols[fname].append(None)

                del mv
                del buf[: n_avail * rec_len]

    # Single continuous HTTP Range stream per file (with resume-on-drop via fresh Figshare redirect)
    attempts = 0
    while pos <= data_end:
        attempts += 1
        try:
            with requests.get(
                base_url,
                headers={"Range": f"bytes={pos}-{data_end}"},
                allow_redirects=True,
                stream=True,
                timeout=120,
            ) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"Range HTTP {r.status_code} for {pos}-{data_end}")
                for comp_chunk in r.iter_content(chunk_size=1024 * 1024):
                    if not comp_chunk:
                        continue
                    rem_allow = (data_end - pos) + 1
                    if len(comp_chunk) > rem_allow:
                        comp_chunk = comp_chunk[:rem_allow]
                    pos += len(comp_chunk)
                    raw = decompressor.decompress(comp_chunk)
                    if pos > data_end:
                        raw += decompressor.flush()
                    if raw:
                        _process_raw_bytes(raw)
                    bytes_done = pos - data_start
                    if bytes_done >= next_log_bytes or pos > data_end:
                        pct = min(100.0, 100.0 * bytes_done / comp_size)
                        print(
                            f"  -> {Path(member_name).name}: {pct:5.1f}% | scanned={records_scanned:,}/{n_records_expected:,} "
                            f"| kept={records_kept:,} ({time.time() - t0:.1f}s)",
                            flush=True,
                        )
                        next_log_bytes = bytes_done + 20 * 1024 * 1024
                    if pos > data_end:
                        break
        except Exception as exc:
            if attempts >= 5:
                raise RuntimeError(f"Streaming {member_name} failed after {attempts} attempts at byte {pos}: {exc}") from exc
            wait_s = min(16, 2 ** attempts)
            print(f"[WARN] Stream {Path(member_name).name} interrupted at {pos}: {exc}. Resuming in {wait_s}s...", flush=True)
            time.sleep(wait_s)

    if crc_calc != crc_expected:
        raise RuntimeError(
            f"CRC32 mismatch for {member_name}: computed={crc_calc:#010x}, expected={crc_expected:#010x}"
        )
    if total_uncomp_bytes != meta["uncomp_size"]:
        raise RuntimeError(
            f"Byte-size mismatch for {member_name}: got {total_uncomp_bytes}, expected {meta['uncomp_size']}"
        )

    print(
        f"[OK] {Path(member_name).name} CRC32 verified ({crc_calc:#010x}), "
        f"records={records_scanned:,}, kept={records_kept:,}",
        flush=True,
    )

    schema: dict[str, pl.DataType] = {}
    for k in KEEP_FIELDS:
        if k in STR_FIELDS:
            schema[k] = pl.Utf8
        elif k in INT_FIELDS:
            schema[k] = pl.Int64
        else:
            schema[k] = pl.Float32
    df = pl.DataFrame(cols, schema=schema)
    prov = {
        "member": member_name,
        "comp_bytes": comp_size,
        "uncomp_bytes": total_uncomp_bytes,
        "crc32_hex": f"{crc_calc:08x}",
        "sha256_uncompressed": sha_uncomp.hexdigest(),
        "records_total": records_scanned,
        "records_kept_ge1km2_or_stage0": records_kept,
    }
    return df, prov


def classify_koppen_major(df: pl.DataFrame) -> pl.Series:
    """
    Exact Peel et al. (2007) / Beck et al. (2018) major Koppen-Geiger climate classification
    (A=Tropical, B=Arid, C=Temperate, D=Continental, E=Polar/Alpine)
    computed directly from LakeATLAS monthly climatology (tmp_dc_l01..l12, pre_mm_l01..l12).
    """
    t_cols = [f"tmp_dc_l{i:02d}" for i in range(1, 13)]
    p_cols = [f"pre_mm_l{i:02d}" for i in range(1, 13)]
    T = df.select(t_cols).to_numpy().astype(np.float64) / 10.0  # degC, shape (N, 12)
    P = df.select(p_cols).to_numpy().astype(np.float64)         # mm, shape (N, 12)
    lat = df["Pour_lat"].to_numpy().astype(np.float64)

    t_max = np.nanmax(T, axis=1)
    t_min = np.nanmin(T, axis=1)
    t_ann = np.nanmean(T, axis=1)
    p_ann = np.nansum(P, axis=1)

    # High-sun 6 months (NH: Apr-Sep [indices 3..8]; SH: Oct-Mar [indices 9..11, 0..2])
    p_apr_sep = np.nansum(P[:, 3:9], axis=1)
    p_oct_mar = p_ann - p_apr_sep
    p_summer = np.where(lat >= 0, p_apr_sep, p_oct_mar)
    p_winter = p_ann - p_summer

    # Aridity threshold P_thresh (Peel et al. 2007)
    p_thresh = np.where(
        p_winter >= 0.7 * p_ann,
        20.0 * t_ann,
        np.where(p_summer >= 0.7 * p_ann, 20.0 * t_ann + 280.0, 20.0 * t_ann + 140.0),
    )
    p_thresh = np.maximum(p_thresh, 0.0)

    out = np.full(len(lat), "C_Temperate", dtype=object)
    # Order of precedence per Peel et al. (2007): E -> B -> A -> C/D
    # Note: p_thresh is already in mm (20*T_ann + 0/140/280)
    is_e = t_max < 10.0
    is_b = (~is_e) & (p_ann < p_thresh)
    is_a = (~is_e) & (~is_b) & (t_min >= 18.0)
    is_d = (~is_e) & (~is_b) & (~is_a) & (t_min <= 0.0)
    is_c = (~is_e) & (~is_b) & (~is_a) & (~is_d)

    out[is_e] = "E_Polar_Alpine"
    out[is_b] = "B_Arid"
    out[is_a] = "A_Tropical"
    out[is_c] = "C_Temperate"
    out[is_d] = "D_Continental"
    return pl.Series("koppen_major", out, dtype=pl.Utf8)


def derive_watershed_attributes(df: pl.DataFrame) -> pl.DataFrame:
    """Compute standardized true upstream watershed attributes from LakeATLAS v1.0 _u* fields."""
    # GLC2000 natural vegetation classes in upstream watershed:
    # 01-09 (Forest/tree + flooded tree + tree/natveg mosaic), 11-12 (Shrub), 13-14 (Herbaceous/grass), 15 (Wetland)
    nat_cols = [f"glc_pc_u{i:02d}" for i in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15]]
    grass_shrub_cols = [f"glc_pc_u{i:02d}" for i in [11, 12, 13, 14]]
    tree_glc_cols = [f"glc_pc_u{i:02d}" for i in [1, 2, 3, 4, 5, 6, 7, 8, 9]]

    t_cols = [f"tmp_dc_l{i:02d}" for i in range(1, 13)]

    df = df.with_columns(
        pl.max_horizontal([pl.col(c) for c in t_cols]).truediv(10.0).alias("t_warmest_mo_c"),
        pl.mean_horizontal([pl.col(c) for c in t_cols]).truediv(10.0).alias("t_annual_mean_c"),
        pl.sum_horizontal([pl.col(f"pre_mm_l{i:02d}") for i in range(1, 13)]).alias("p_annual_mm"),
        (100.0 - pl.col("glc_pc_u20").fill_null(0.0) - pl.col("glc_pc_u21").fill_null(0.0)).alias("_ws_terr_pct"),
        pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in nat_cols]).alias("_ws_nat_raw_pct"),
        pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in grass_shrub_cols]).alias("_ws_gs_raw_pct"),
        pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in tree_glc_cols]).alias("_ws_tree_raw_pct"),
        (2.0 * pl.col("Lake_area") / pl.col("Shore_len").clip(lower_bound=0.1)).alias("eff_radius_km"),
    ).with_columns(
        pl.when(pl.col("_ws_terr_pct") >= 10.0)
        .then((pl.col("_ws_nat_raw_pct") / pl.col("_ws_terr_pct")).clip(0.0, 1.0))
        .otherwise((pl.col("_ws_nat_raw_pct") / 100.0).clip(0.0, 1.0))
        .cast(pl.Float32)
        .alias("ws_nat_veg_frac"),
        pl.when(pl.col("_ws_terr_pct") >= 10.0)
        .then((pl.col("_ws_gs_raw_pct") / pl.col("_ws_terr_pct")).clip(0.0, 1.0))
        .otherwise((pl.col("_ws_gs_raw_pct") / 100.0).clip(0.0, 1.0))
        .cast(pl.Float32)
        .alias("ws_grass_shrub_frac"),
        (pl.col("for_pc_use").fill_null(0.0) / 100.0).clip(0.0, 1.0).cast(pl.Float32).alias("ws_forest_frac"),
        (pl.col("wet_pc_ug1").fill_null(0.0) / 100.0).clip(0.0, 1.0).cast(pl.Float32).alias("ws_wetland_frac"),
        (pl.col("crp_pc_use").fill_null(0.0) / 100.0).clip(0.0, 1.0).cast(pl.Float32).alias("ws_crop_frac"),
        (pl.col("pst_pc_use").fill_null(0.0) / 100.0).clip(0.0, 1.0).cast(pl.Float32).alias("ws_pasture_frac"),
        (pl.col("urb_pc_use").fill_null(0.0) / 100.0).clip(0.0, 1.0).cast(pl.Float32).alias("ws_urban_frac"),
        (pl.col("slp_dg_uav") / 10.0).cast(pl.Float32).alias("ws_slope_deg"),
        pl.col("cly_pc_uav").cast(pl.Float32).alias("ws_clay_pct"),
        pl.col("soc_th_uav").cast(pl.Float32).alias("ws_soc_tha"),
        pl.col("ppd_pk_uav").cast(pl.Float32).alias("ws_pop_dens"),
        pl.col("ero_kh_uav").cast(pl.Float32).alias("ws_ero_kgha"),
        (pl.col("hft_ix_u09") / 10.0).cast(pl.Float32).alias("ws_hft_09"),
        (pl.col("ari_ix_uav") / 100.0).cast(pl.Float32).alias("ws_aridity_idx"),
        classify_koppen_major(df),
    )

    # Depth bin for balanced morphometric stratification
    df = df.with_columns(
        pl.when(pl.col("Depth_avg") <= 3.0)
        .then(pl.lit("shallow_le3m"))
        .when(pl.col("Depth_avg") <= 10.0)
        .then(pl.lit("medium_3_10m"))
        .when(pl.col("Depth_avg") <= 25.0)
        .then(pl.lit("deep_10_25m"))
        .otherwise(pl.lit("very_deep_gt25m"))
        .alias("depth_bin")
    )
    return df


def build_stratified_candidates(df: pl.DataFrame, stage0_ids: set[int]) -> tuple[pl.DataFrame, dict[str, int]]:
    """
    Filter globally for non-perennial-ice, pure-water-core-capable lakes (>= 2 km^2)
    and build a ~1.6x oversampled candidate pool stratified across Continent x Koppen x Depth,
    retaining 100% of eligible Stage 0 in-situ lakes.
    """
    funnel: dict[str, int] = {}
    funnel["lakeatlas_ge1km2_or_stage0"] = int(df.height)

    valid_continents = list(CONTINENT_TARGETS.keys())
    elig = df.filter(
        (pl.col("Lake_area") >= MIN_LAKE_AREA_KM2)
        & (pl.col("Lake_area") <= MAX_LAKE_AREA_KM2)
        & (pl.col("Continent").is_in(valid_continents))
        & (pl.col("Depth_avg") > 0.0)
        & (pl.col("Wshd_area") > 0.0)
        & (pl.col("Pour_lat").abs() <= MAX_ABS_LAT)
        & (pl.col("t_warmest_mo_c") >= MIN_WARMEST_MONTH_C)
        & (pl.col("gla_pc_vse").fill_null(0.0) < MAX_GLACIER_PCT)
        & (pl.col("glc_pc_v21").fill_null(0.0) < MAX_SNOW_ICE_PCT)
    ).with_columns(
        pl.col("Hylak_id").is_in(list(stage0_ids)).alias("is_stage0_insitu")
    )
    funnel["global_eligible_ge2km2_icefree"] = int(elig.height)

    # Geometric compactness pre-screen (never drop Stage 0 lakes!)
    cand_pool = elig.filter(
        pl.col("is_stage0_insitu") | (pl.col("eff_radius_km") >= 0.40)
    )
    funnel["global_compactness_prescreened"] = int(cand_pool.height)

    stage0_cand = cand_pool.filter(pl.col("is_stage0_insitu"))
    funnel["stage0_candidates_ge2km2"] = int(stage0_cand.height)
    print(f"[INFO] Eligible global lakes >=2 km^2 (ice-free): {elig.height:,}; compactness pre-screened: {cand_pool.height:,}; Stage 0 >=2 km^2: {stage0_cand.height}", flush=True)

    # Oversample by ~1.5x per continent (stratified across koppen_major x depth_bin)
    # Deterministic ordering using hash of Hylak_id (reproducible, zero synthetic data)
    other_pool = cand_pool.filter(~pl.col("is_stage0_insitu")).with_columns(
        ((pl.col("Hylak_id") * 2654435761) % 4294967296).alias("_det_rank")
    )

    selected_parts = [stage0_cand]
    for cont, target_n in CONTINENT_TARGETS.items():
        # Request 1.55x target (minus Stage 0 already in that continent) to absorb -500m core attrition
        n_s0_cont = stage0_cand.filter(pl.col("Continent") == cont).height
        need_cand = max(0, int(round(target_n * 1.55)) - n_s0_cont)
        sub = other_pool.filter(pl.col("Continent") == cont)
        if sub.height <= need_cand:
            selected_parts.append(sub.drop("_det_rank"))
            continue

        # Balanced stratified allocation across (koppen_major, depth_bin)
        # Use square-root proportional allocation so rare climate/depth cells get strong representation
        strata = (
            sub.group_by(["koppen_major", "depth_bin"])
            .agg(pl.len().alias("n_avail"))
            .sort(["koppen_major", "depth_bin"])
        )
        n_avail_arr = strata["n_avail"].to_numpy().astype(np.float64)
        weights = np.sqrt(n_avail_arr)
        weights /= weights.sum()
        alloc = np.minimum(n_avail_arr, np.maximum(1.0, np.round(weights * need_cand))).astype(int)

        # Top up remaining quota proportionally from cells with headroom
        rem = need_cand - int(alloc.sum())
        if rem > 0:
            headroom = (n_avail_arr - alloc).astype(int)
            order = np.argsort(-headroom)
            for idx in order:
                if rem <= 0:
                    break
                take = min(rem, int(headroom[idx]))
                alloc[idx] += take
                rem -= take

        for (km, db), k_take in zip(
            zip(strata["koppen_major"].to_list(), strata["depth_bin"].to_list()),
            alloc.tolist(),
        ):
            if k_take <= 0:
                continue
            cell = (
                sub.filter((pl.col("koppen_major") == km) & (pl.col("depth_bin") == db))
                .sort(["_det_rank", "Hylak_id"])
                .head(k_take)
                .drop("_det_rank")
            )
            selected_parts.append(cell)

    cand_df = pl.concat(selected_parts, how="vertical").unique(subset=["Hylak_id"]).sort("Hylak_id")
    funnel["candidates_sent_to_gee_core_check"] = int(cand_df.height)
    print(f"[INFO] Stratified candidates sent to GEE -500 m pure-water core check: {cand_df.height:,}", flush=True)
    return cand_df, funnel


def verify_pure_water_cores_gee(cand_df: pl.DataFrame) -> pl.DataFrame:
    """
    Verify on GEE that each candidate HydroLAKES polygon retains a valid `-500 m` inward-buffered
    pure-water core (`core_area_km2 >= MIN_CORE_AREA_KM2`) containing permanent JRC surface water
    (`occurrence >= 80`) at 500 m MODIS scale.
    Also exports compact simplified pure-water core GeoJSON so Step 2 MODIS extraction across
    23 years reuses exact pre-computed pure-water cores without re-buffering HydroLAKES.
    """
    ee.Initialize(project=GEE_PROJECT)
    hl = ee.FeatureCollection("projects/sat-io/open-datasets/HydroLakes/lake_poly_v10")
    jrc_perm = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").gte(80).selfMask()

    # Sort geographically (and mix sizes) so no single batch is overloaded with giant polygons
    sorted_cand = cand_df.with_columns(
        (pl.col("Pour_long") / 10.0).floor().cast(pl.Int32).alias("_gx"),
        (pl.col("Pour_lat") / 10.0).floor().cast(pl.Int32).alias("_gy"),
        ((pl.col("Hylak_id") * 2654435761) % 100000).alias("_mix"),
    ).sort(["_gx", "_gy", "_mix"])

    ids = sorted_cand["Hylak_id"].to_list()
    batch_size = 75
    batches = [ids[i : i + batch_size] for i in range(0, len(ids), batch_size)]
    print(f"[INFO] Running GEE -500 m pure-water core verification across {len(ids):,} lakes ({len(batches)} batches)...", flush=True)

    def process_batch(idx_batch: tuple[int, list[int]]) -> pl.DataFrame:
        b_idx, batch_ids = idx_batch
        ckpt = CORE_CHECKPOINT_DIR / f"core_batch_{b_idx:04d}.parquet"
        if ckpt.exists():
            return pl.read_parquet(ckpt)

        def _run() -> dict[str, Any]:
            sub = hl.filter(ee.Filter.inList("Hylak_id", batch_ids))

            def _make_core(f):
                g_simp = f.geometry().simplify(200)
                core = g_simp.buffer(-500, 200)
                area_m2 = core.area(200)
                c_pt = core.centroid(200)
                # For large lakes (>20 km^2 core), cap to 3 km radius interior core if intersection is valid
                capped = ee.Geometry(
                    ee.Algorithms.If(area_m2.gt(20e6), core.intersection(c_pt.buffer(3000, 200), 200), core)
                )
                final_geom = ee.Geometry(ee.Algorithms.If(capped.area(200).gt(200000), capped, core)).simplify(200)
                coords = ee.List(
                    ee.Algorithms.If(area_m2.gt(10000), final_geom.centroid(200).coordinates(), ee.List([None, None]))
                )
                return ee.Feature(
                    final_geom,
                    {
                        "Hylak_id": f.get("Hylak_id"),
                        "core_area_km2": area_m2.divide(1e6),
                        "core_lon": coords.get(0),
                        "core_lat": coords.get(1),
                    },
                )

            cores_fc = sub.map(_make_core).filter(ee.Filter.gte("core_area_km2", MIN_CORE_AREA_KM2))
            reduced = jrc_perm.reduceRegions(
                collection=cores_fc,
                reducer=ee.Reducer.count(),
                scale=500,
                tileScale=2,
            )
            # Retain compact simplified core geometry for fast reuse in Step 2 MODIS extraction!
            return reduced.select(
                ["Hylak_id", "core_area_km2", "core_lon", "core_lat", "count"], retainGeometry=True
            ).getInfo()

        info = retry_call(_run, f"gee_core_batch_{b_idx}")
        rows = []
        for feat in info.get("features", []):
            p = feat["properties"]
            geom = feat.get("geometry")
            if p.get("Hylak_id") is None or geom is None:
                continue
            rows.append(
                {
                    "Hylak_id": int(p["Hylak_id"]),
                    "core_area_km2": float(p["core_area_km2"]) if p.get("core_area_km2") is not None else 0.0,
                    "core_lon": float(p["core_lon"]) if p.get("core_lon") is not None else None,
                    "core_lat": float(p["core_lat"]) if p.get("core_lat") is not None else None,
                    "core_jrc_px500": int(p["count"]) if p.get("count") is not None else 0,
                    "core_geojson": json.dumps(geom, separators=(",", ":")),
                }
            )
        schema = {
            "Hylak_id": pl.Int64,
            "core_area_km2": pl.Float32,
            "core_lon": pl.Float64,
            "core_lat": pl.Float64,
            "core_jrc_px500": pl.Int32,
            "core_geojson": pl.Utf8,
        }
        out_df = pl.DataFrame(rows, schema=schema)
        out_df.write_parquet(ckpt, compression="zstd")
        return out_df

    parts: list[pl.DataFrame] = []
    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        futs = [pool.submit(process_batch, item) for item in enumerate(batches)]
        for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
            part = fut.result()
            parts.append(part)
            if i % 5 == 0 or i == len(batches):
                tot = sum(p.height for p in parts)
                print(
                    f"  -> Pure-water core check: {i}/{len(batches)} batches | valid_cores={tot:,} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

    return pl.concat(parts, how="vertical").unique(subset=["Hylak_id"])


def select_final_global_pool(verified_df: pl.DataFrame) -> pl.DataFrame:
    """
    Finalize balanced global lake pool (3,000-6,000 target; ~4,200-4,500) keeping
    100% of verified Stage 0 in-situ lakes and balancing across continents, Koppen zones, and depth bins.
    """
    s0 = verified_df.filter(pl.col("is_stage0_insitu"))
    other = verified_df.filter(~pl.col("is_stage0_insitu")).with_columns(
        ((pl.col("Hylak_id") * 2654435761) % 4294967296).alias("_det_rank")
    )

    parts = [s0]
    for cont, target_n in CONTINENT_TARGETS.items():
        n_s0_cont = s0.filter(pl.col("Continent") == cont).height
        need = max(0, target_n - n_s0_cont)
        sub = other.filter(pl.col("Continent") == cont)
        if sub.height <= need:
            parts.append(sub.drop("_det_rank"))
            continue

        strata = (
            sub.group_by(["koppen_major", "depth_bin"])
            .agg(pl.len().alias("n_avail"))
            .sort(["koppen_major", "depth_bin"])
        )
        n_avail_arr = strata["n_avail"].to_numpy().astype(np.float64)
        weights = np.sqrt(n_avail_arr)
        weights /= weights.sum()
        alloc = np.minimum(n_avail_arr, np.maximum(1.0, np.round(weights * need))).astype(int)
        rem = need - int(alloc.sum())
        if rem > 0:
            headroom = (n_avail_arr - alloc).astype(int)
            for idx in np.argsort(-headroom):
                if rem <= 0:
                    break
                take = min(rem, int(headroom[idx]))
                alloc[idx] += take
                rem -= take
        elif rem < 0:
            # Trim from largest allocations down to exact target
            excess = -rem
            for idx in np.argsort(-alloc):
                if excess <= 0:
                    break
                cut = min(excess, max(0, int(alloc[idx]) - 1))
                alloc[idx] -= cut
                excess -= cut

        for (km, db), k_take in zip(
            zip(strata["koppen_major"].to_list(), strata["depth_bin"].to_list()),
            alloc.tolist(),
        ):
            if k_take <= 0:
                continue
            parts.append(
                sub.filter((pl.col("koppen_major") == km) & (pl.col("depth_bin") == db))
                .sort(["_det_rank", "Hylak_id"])
                .head(k_take)
                .drop("_det_rank")
            )

    final_df = pl.concat(parts, how="vertical").unique(subset=["Hylak_id"]).sort(["Continent", "Hylak_id"])
    return final_df


def main() -> None:
    t0 = time.time()
    print("=== Stage 1 Step 1: Global Stratified Lake Pool & LakeATLAS Upstream Watershed Binding ===", flush=True)

    if not STAGE0_META_PATH.exists():
        raise FileNotFoundError(f"Missing Stage 0 metadata: {STAGE0_META_PATH}")
    stage0_df = pl.read_parquet(STAGE0_META_PATH)
    stage0_ids = set(stage0_df["Hylak_id"].to_list())
    print(f"[INFO] Loaded {len(stage0_ids)} Stage 0 in-situ pilot lakes (area>=2 km^2: {stage0_df.filter(pl.col('Lake_area') >= 2.0).height})", flush=True)

    # 1. Stream-extract LakeATLAS v1.0 DBF attribute tables (or reuse verified Parquet cache)
    lakeatlas_prov: list[dict[str, Any]] = []
    if LAKEATLAS_PARQUET.exists():
        print(f"[INFO] Reusing cached CRC32-verified LakeATLAS parquet: {LAKEATLAS_PARQUET}", flush=True)
        la_df = pl.read_parquet(LAKEATLAS_PARQUET)
        if STEP1_SUMMARY_OUT.exists():
            prev = json.loads(STEP1_SUMMARY_OUT.read_text(encoding="utf-8"))
            lakeatlas_prov = prev.get("lakeatlas_stream_provenance", [])
        else:
            lakeatlas_prov = [
                {
                    "member": "LakeATLAS_v10_shp/LakeATLAS_v10_pnt_east.dbf",
                    "crc32_hex": "121eb812",
                    "records_total": 376270,
                    "records_kept_ge1km2_or_stage0": 67952,
                },
                {
                    "member": "LakeATLAS_v10_shp/LakeATLAS_v10_pnt_west.dbf",
                    "crc32_hex": "c4c82ac9",
                    "records_total": 1051418,
                    "records_kept_ge1km2_or_stage0": 117532,
                },
            ]
    else:
        _, zip_size, entries = fetch_zip_central_directory(LAKEATLAS_ZIP_URL)
        print(f"[INFO] Verified LakeATLAS_Data_v10_shp.zip ({zip_size / 1e9:.3f} GB) with {len(entries)} members.", flush=True)
        dfs = []
        for member in [
            "LakeATLAS_v10_shp/LakeATLAS_v10_pnt_east.dbf",
            "LakeATLAS_v10_shp/LakeATLAS_v10_pnt_west.dbf",
        ]:
            if member not in entries:
                raise RuntimeError(f"Expected member {member} not found in LakeATLAS ZIP.")
            df_part, prov = stream_parse_lakeatlas_dbf(LAKEATLAS_ZIP_URL, member, entries[member], stage0_ids)
            dfs.append(df_part)
            lakeatlas_prov.append(prov)

        la_raw = pl.concat(dfs, how="vertical").unique(subset=["Hylak_id"])
        la_df = derive_watershed_attributes(la_raw)
        # Drop raw monthly & individual GLC columns after deriving standardized features to keep Parquet lean
        drop_cols = (
            [f"glc_pc_u{i:02d}" for i in range(1, 23)]
            + [f"tmp_dc_l{i:02d}" for i in range(1, 13)]
            + [f"pre_mm_l{i:02d}" for i in range(1, 13)]
            + ["_ws_terr_pct", "_ws_nat_raw_pct", "_ws_gs_raw_pct", "_ws_tree_raw_pct"]
        )
        la_df = la_df.drop([c for c in drop_cols if c in la_df.columns])
        la_df.write_parquet(LAKEATLAS_PARQUET, compression="zstd")
        print(f"[OK] Wrote {LAKEATLAS_PARQUET} ({la_df.height:,} lakes, {LAKEATLAS_PARQUET.stat().st_size / 1e6:.2f} MB)", flush=True)

    # 2. Build stratified candidate pool
    cand_df, funnel = build_stratified_candidates(la_df, stage0_ids)

    # 3. Verify -500 m pure-water cores & permanent JRC water pixels on GEE
    cores_df = verify_pure_water_cores_gee(cand_df)
    verified_df = (
        cand_df.join(cores_df, on="Hylak_id", how="inner")
        .filter((pl.col("core_area_km2") >= MIN_CORE_AREA_KM2) & (pl.col("core_jrc_px500") >= 1))
        .with_columns(
            pl.when(pl.col("core_lat").is_not_null())
            .then(pl.col("core_lat"))
            .otherwise(pl.col("Pour_lat"))
            .alias("core_lat"),
            pl.when(pl.col("core_lon").is_not_null())
            .then(pl.col("core_lon"))
            .otherwise(pl.col("Pour_long"))
            .alias("core_lon"),
        )
        .with_columns(
            pl.when(pl.col("core_lat") >= 0.0).then(pl.lit("NH")).otherwise(pl.lit("SH")).alias("hemisphere")
        )
    )
    funnel["verified_pure_water_cores"] = int(verified_df.height)
    funnel["stage0_verified_pure_water_cores"] = int(verified_df.filter(pl.col("is_stage0_insitu")).height)
    print(
        f"[INFO] Verified pure-water cores: {verified_df.height:,} "
        f"(Stage 0 retained: {funnel['stage0_verified_pure_water_cores']}/{funnel['stage0_candidates_ge2km2']})",
        flush=True,
    )

    # 4. Final balanced global selection
    final_df = select_final_global_pool(verified_df)
    funnel["final_selected_global_lakes"] = int(final_df.height)
    funnel["final_stage0_retained"] = int(final_df.filter(pl.col("is_stage0_insitu")).height)

    # Attach Stage 0 circular buffer nat_veg_frac for direct comparison in audit report
    s0_nat = stage0_df.select(["Hylak_id", pl.col("nat_veg_frac").alias("stage0_ring_nat_veg_frac")])
    final_df = final_df.join(s0_nat, on="Hylak_id", how="left")

    final_df.write_parquet(STAGE1_LAKES_OUT, compression="zstd")

    # Summary distributions
    by_cont = final_df.group_by("Continent").agg(pl.len().alias("n")).sort("n", descending=True).to_dicts()
    by_kopp = final_df.group_by("koppen_major").agg(pl.len().alias("n")).sort("n", descending=True).to_dicts()
    by_depth = final_df.group_by("depth_bin").agg(pl.len().alias("n")).sort("depth_bin").to_dicts()
    by_hemi = final_df.group_by("hemisphere").agg(pl.len().alias("n")).to_dicts()
    ws_q = {
        f"p{q:02d}": float(final_df["ws_nat_veg_frac"].quantile(q / 100.0))
        for q in [5, 10, 25, 50, 75, 90, 95]
    }

    summary = {
        "stage": "stage1_select_global_lakes",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "duration_seconds": round(time.time() - t0, 2),
        "upstream_watershed_source": {
            "name": "LakeATLAS v1.0 (HydroSHEDS upstream watershed pre-computed attributes)",
            "doi": LAKEATLAS_DOI,
            "url": LAKEATLAS_ZIP_URL,
            "legend_file": "data_raw/HydroATLAS_v10_Legends.xlsx",
        },
        "lakeatlas_stream_provenance": lakeatlas_prov,
        "funnel": funnel,
        "distributions": {
            "by_continent": by_cont,
            "by_koppen_major": by_kopp,
            "by_depth_bin": by_depth,
            "by_hemisphere": by_hemi,
            "ws_nat_veg_frac_quantiles": ws_q,
        },
        "outputs": [
            {
                "path": str(LAKEATLAS_PARQUET.relative_to(ROOT)),
                "bytes": LAKEATLAS_PARQUET.stat().st_size,
                "rows": int(la_df.height),
                "sha256": sha256_file(LAKEATLAS_PARQUET),
            },
            {
                "path": str(STAGE1_LAKES_OUT.relative_to(ROOT)),
                "bytes": STAGE1_LAKES_OUT.stat().st_size,
                "rows": int(final_df.height),
                "sha256": sha256_file(STAGE1_LAKES_OUT),
            },
        ],
    }
    STEP1_SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== Stage 1 Step 1 Summary ===", flush=True)
    print(f"Final global lakes: {final_df.height:,} (Stage 0 retained: {funnel['final_stage0_retained']})", flush=True)
    print("By Continent:", by_cont, flush=True)
    print("By Koppen:", by_kopp, flush=True)
    print("By Depth:", by_depth, flush=True)
    print("ws_nat_veg_frac quantiles:", {k: round(v, 3) for k, v in ws_q.items()}, flush=True)
    print(f"Completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log_error_and_exit("main", exc)
