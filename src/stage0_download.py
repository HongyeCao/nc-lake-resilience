#!/usr/bin/env python3
"""
Stage 0 Step 2: Dynamic REST API Resolution & Verified Download of Real Datasets.

Strictly adheres to SPEC.md §2.1 (Zero-Mock-Data & Fail-Fast Policy) and §2.2 (SHA-256 Manifests).
Datasets:
  1. AquaSat Full Harmonized In-Situ Water Quality Dataset (Figshare API: article 8139362)
  2. AquaSat Unique Site Inventory (Figshare API: article 12974741)
  3. HydroLAKES v1.0 Points Shapefile & Attributes (HydroSHEDS official archive)
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import duckdb
import pyarrow.feather as feather
import requests
import shapefile

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data_raw"
EXTRACTED_DIR = DATA_RAW / "extracted"
MANIFESTS_DIR = ROOT / "manifests"
ERROR_LOG = MANIFESTS_DIR / "error_log.json"
MANIFEST_PATH = MANIFESTS_DIR / "stage0_manifest.json"

DATA_RAW.mkdir(parents=True, exist_ok=True)
EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)
MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)


def log_error_and_exit(stage: str, context: str, exc: BaseException) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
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


def with_retries(fn: Callable[[], Any], context: str, max_attempts: int = 3) -> Any:
    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            wait_s = 2 ** attempt
            print(
                f"[WARN] {context} attempt {attempt}/{max_attempts} failed: {exc}. "
                f"Retrying in {wait_s}s...",
                file=sys.stderr,
            )
            if attempt < max_attempts:
                time.sleep(wait_s)
    assert last_exc is not None
    log_error_and_exit("stage0_download", context, last_exc)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_figshare_article(article_id: int) -> dict[str, Any]:
    api_url = f"https://api.figshare.com/v2/articles/{article_id}"

    def _fetch() -> dict[str, Any]:
        resp = requests.get(api_url, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"Figshare API {api_url} returned HTTP {resp.status_code}")
        data = resp.json()
        if not data.get("files"):
            raise RuntimeError(f"Figshare article {article_id} has no files")
        return data

    return with_retries(_fetch, f"resolve_figshare_article({article_id})")


def verify_http_200(url: str) -> dict[str, Any]:
    def _check() -> dict[str, Any]:
        resp = requests.head(url, allow_redirects=True, timeout=30)
        if resp.status_code != 200:
            # Fallback to ranged GET for servers that reject HEAD
            resp = requests.get(
                url, headers={"Range": "bytes=0-1023"}, allow_redirects=True, timeout=30, stream=True
            )
            code = resp.status_code
            resp.close()
            if code not in (200, 206):
                raise RuntimeError(f"Endpoint check failed for {url}: HTTP {code}")
            return {"status_code": code, "final_url": resp.url, "content_length": resp.headers.get("Content-Length")}
        return {
            "status_code": resp.status_code,
            "final_url": resp.url,
            "content_length": resp.headers.get("Content-Length"),
        }

    return with_retries(_check, f"verify_http_200({url})")


def download_file(url: str, dest: Path, expected_md5: str | None = None) -> dict[str, Any]:
    check = verify_http_200(url)
    print(f"[INFO] Verified HTTP {check['status_code']} for {url}")

    if dest.exists() and dest.stat().st_size > 0:
        if expected_md5:
            actual_md5 = md5_file(dest)
            if actual_md5 == expected_md5:
                print(f"[INFO] Reusing verified cached file {dest.name} (MD5 match)")
                return {
                    "url": url,
                    "path": str(dest.relative_to(ROOT)),
                    "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                    "md5": actual_md5,
                }
        else:
            expected_len = int(check["content_length"]) if check.get("content_length") else None
            if expected_len is None or dest.stat().st_size == expected_len:
                print(f"[INFO] Reusing existing file {dest.name} ({dest.stat().st_size:,} bytes)")
                return {
                    "url": url,
                    "path": str(dest.relative_to(ROOT)),
                    "bytes": dest.stat().st_size,
                    "sha256": sha256_file(dest),
                    "md5": md5_file(dest),
                }

    tmp_path = dest.with_suffix(dest.suffix + ".part")

    def _download() -> None:
        with requests.get(url, stream=True, allow_redirects=True, timeout=120) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Download failed for {url}: HTTP {resp.status_code}")
            total = int(resp.headers.get("Content-Length", "0") or 0)
            written = 0
            last_report = time.time()
            with tmp_path.open("wb") as out:
                for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        out.write(chunk)
                        written += len(chunk)
                        now = time.time()
                        if now - last_report >= 5.0:
                            pct = f"{100.0 * written / total:.1f}%" if total > 0 else "unknown"
                            print(f"  -> {dest.name}: {written / 1e6:.1f} MB ({pct})", flush=True)
                            last_report = now
            if total > 0 and written != total:
                raise RuntimeError(f"Incomplete download for {dest.name}: {written} != {total}")
            if written == 0:
                raise RuntimeError(f"Downloaded empty file for {dest.name}")
        tmp_path.replace(dest)

    with_retries(_download, f"download_file({dest.name})")

    actual_md5 = md5_file(dest)
    if expected_md5 and actual_md5 != expected_md5:
        log_error_and_exit(
            "stage0_download",
            f"MD5 mismatch for {dest.name}",
            RuntimeError(f"Expected MD5 {expected_md5}, got {actual_md5}"),
        )

    digest = sha256_file(dest)
    print(f"[OK] Downloaded {dest.name}: {dest.stat().st_size:,} bytes | SHA-256={digest[:16]}...")
    return {
        "url": url,
        "path": str(dest.relative_to(ROOT)),
        "bytes": dest.stat().st_size,
        "sha256": digest,
        "md5": actual_md5,
    }


def extract_zip(zip_path: Path, target_dir: Path) -> list[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.endswith("/") or "__MACOSX" in member:
                continue
            out_path = target_dir / Path(member).name
            if not out_path.exists() or out_path.stat().st_size == 0:
                with zf.open(member) as src, out_path.open("wb") as dst:
                    while True:
                        buf = src.read(4 * 1024 * 1024)
                        if not buf:
                            break
                        dst.write(buf)
            extracted.append(out_path)
    return extracted


def inspect_outputs(insitu_files: list[Path], site_inv_path: Path, hydrolakes_files: list[Path]) -> dict[str, Any]:
    con = duckdb.connect()
    summary: dict[str, Any] = {"insitu_files": [], "site_inventory": {}, "hydrolakes": {}}

    for fp in insitu_files:
        info: dict[str, Any] = {
            "path": str(fp.relative_to(ROOT)),
            "bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
        }
        suf = fp.suffix.lower()
        if suf in (".csv", ".tsv", ".txt"):
            try:
                cnt = con.execute(f"SELECT COUNT(*) FROM read_csv_auto('{fp.as_posix()}', ignore_errors=true)").fetchone()[0]
                cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{fp.as_posix()}', ignore_errors=true)").fetchall()]
                info["rows"] = int(cnt)
                info["columns"] = cols
            except Exception as exc:
                info["inspect_warning"] = str(exc)
        elif suf == ".feather":
            tbl = feather.read_table(fp)
            info["rows"] = int(tbl.num_rows)
            info["columns"] = list(tbl.column_names)
        summary["insitu_files"].append(info)

    # Site inventory feather
    site_tbl = feather.read_table(site_inv_path)
    summary["site_inventory"] = {
        "path": str(site_inv_path.relative_to(ROOT)),
        "rows": int(site_tbl.num_rows),
        "columns": list(site_tbl.column_names),
    }

    # HydroLAKES shapefile
    shp_candidates = [p for p in hydrolakes_files if p.suffix.lower() == ".shp"]
    if not shp_candidates:
        raise RuntimeError("No .shp file found in HydroLAKES_points_v10_shp.zip")
    shp_path = shp_candidates[0]
    sf = shapefile.Reader(str(shp_path))
    fields = [f[0] for f in sf.fields[1:]]
    required_hl = {"Hylak_id", "Lake_area", "Depth_avg", "Res_time", "Pour_long", "Pour_lat"}
    missing_hl = required_hl - set(fields)
    if missing_hl:
        raise RuntimeError(f"HydroLAKES missing required fields: {missing_hl}")
    summary["hydrolakes"] = {
        "path": str(shp_path.relative_to(ROOT)),
        "rows": int(len(sf)),
        "columns": fields,
        "sha256_dbf": sha256_file(shp_path.with_suffix(".dbf")),
    }
    return summary


def get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def main() -> None:
    t0 = time.time()
    print("=== Stage 0 Step 2: Resolving and Downloading Real Public Datasets ===")

    # 1. AquaSat Full Harmonized In-Situ Dataset (Figshare 8139362)
    art_insitu = resolve_figshare_article(8139362)
    insitu_file_meta = next(
        (f for f in art_insitu["files"] if f["name"].endswith(".zip")),
        art_insitu["files"][0],
    )
    insitu_zip = DATA_RAW / insitu_file_meta["name"]
    rec_insitu = download_file(
        insitu_file_meta["download_url"],
        insitu_zip,
        expected_md5=insitu_file_meta.get("computed_md5"),
    )
    rec_insitu["source_api"] = "https://api.figshare.com/v2/articles/8139362"
    rec_insitu["doi"] = art_insitu.get("doi")
    rec_insitu["title"] = art_insitu.get("title")

    # 2. AquaSat Unique Site Inventory (Figshare 12974741)
    art_sites = resolve_figshare_article(12974741)
    sites_file_meta = art_sites["files"][0]
    sites_path = DATA_RAW / sites_file_meta["name"]
    rec_sites = download_file(
        sites_file_meta["download_url"],
        sites_path,
        expected_md5=sites_file_meta.get("computed_md5"),
    )
    rec_sites["source_api"] = "https://api.figshare.com/v2/articles/12974741"
    rec_sites["doi"] = art_sites.get("doi")
    rec_sites["title"] = art_sites.get("title")

    # 3. HydroLAKES v1.0 Points (HydroSHEDS official)
    hl_url = "https://data.hydrosheds.org/file/hydrolakes/HydroLAKES_points_v10_shp.zip"
    hl_zip = DATA_RAW / "HydroLAKES_points_v10_shp.zip"
    rec_hl = download_file(hl_url, hl_zip)
    rec_hl["source_api"] = "https://www.hydrosheds.org/products/hydrolakes"
    rec_hl["doi"] = "10.1038/ncomms13603"
    rec_hl["title"] = "HydroLAKES v1.0 (Global Lake Points & Attributes)"

    print("[INFO] Extracting archives to data_raw/extracted/ ...")
    insitu_extracted = extract_zip(insitu_zip, EXTRACTED_DIR / "aquasat_insitu")
    hl_extracted = extract_zip(hl_zip, EXTRACTED_DIR / "hydrolakes_points")

    print("[INFO] Validating schemas and record counts ...")
    inspection = inspect_outputs(insitu_extracted, sites_path, hl_extracted)

    manifest = {
        "stage": "stage0_download",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "duration_seconds": round(time.time() - t0, 2),
        "raw_downloads": [rec_insitu, rec_sites, rec_hl],
        "extracted_inspection": inspection,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote manifest to {MANIFEST_PATH}")
    print(json.dumps(inspection, indent=2))


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        log_error_and_exit("stage0_download", "unhandled_exception", exc)
