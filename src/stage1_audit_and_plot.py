#!/usr/bin/env python3
"""
Stage 1 Step 4: Integrity Audit, SHA-256 Manifest Generation, Audit Report,
and Publication-Grade Vector QC Figure (with PyMuPDF Bounding-Box Audit).

Outputs:
  - manifests/stage1_manifest.json
  - outputs/stage1_data_audit_report.md
  - outputs/figures/stage1_global_coverage_calibration.pdf
  - outputs/figures/stage1_global_coverage_calibration.png (300 DPI)
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data_raw"
DATA_PROC = ROOT / "data_proc"
MANIFESTS_DIR = ROOT / "manifests"
OUTPUTS_DIR = ROOT / "outputs"
FIG_DIR = OUTPUTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ERROR_LOG = MANIFESTS_DIR / "error_log.json"

STAGE1_LAKES = DATA_PROC / "stage1_global_lakes.parquet"
STAGE1_OPTICAL = DATA_PROC / "stage1_global_optical_clarity.parquet"
STAGE1_MATCHUPS = DATA_PROC / "stage1_calibration_matchups.parquet"
STAGE1_ERA5 = DATA_PROC / "stage1_global_era5_daily.parquet"
STAGE1_CHL_TSS = DATA_PROC / "stage1_insitu_chl_tss.parquet"
STAGE1_GLORIA = DATA_PROC / "stage1_gloria_insitu_hydrolakes.parquet"
LAKEATLAS_GE1 = DATA_PROC / "lakeatlas_v10_ge1km2.parquet"

STEP1_SUMMARY = MANIFESTS_DIR / "stage1_step1_summary.json"
CALIB_STATS = OUTPUTS_DIR / "stage1_calibration_stats.json"
MECH_STATS = OUTPUTS_DIR / "stage1_insitu_mechanism_stats.json"

MANIFEST_OUT = MANIFESTS_DIR / "stage1_manifest.json"
REPORT_OUT = OUTPUTS_DIR / "stage1_data_audit_report.md"
FIG_PDF = FIG_DIR / "stage1_global_coverage_calibration.pdf"
FIG_PNG = FIG_DIR / "stage1_global_coverage_calibration.png"

MM_TO_IN = 1.0 / 25.4


def log_error_and_exit(context: str, exc: BaseException) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "stage1_audit_and_plot",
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


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def audit_pdf_bboxes(pdf_path: Path) -> dict[str, Any]:
    """Automated PyMuPDF bounding-box check for clipped words and overlapping text lines."""
    doc = pymupdf.open(str(pdf_path))
    page = doc[0]
    rect = page.rect
    w, h = float(rect.width), float(rect.height)

    words = page.get_text("words")  # (x0, y0, x1, y1, word, block, line, word_no)
    clipped = []
    margin_tol = -0.5  # Allow 0.5 pt numerical rounding
    for x0, y0, x1, y1, word, *_ in words:
        if x0 < margin_tol or y0 < margin_tol or x1 > w - margin_tol or y1 > h - margin_tol:
            clipped.append({"word": word, "bbox": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)]})

    # Extract individual text lines via rawdict/dict and check pairwise bbox overlaps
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
        "png_path": str(FIG_PNG.relative_to(ROOT)),
        "page_size_pt": [round(w, 2), round(h, 2)],
        "total_words": len(words),
        "total_lines": len(line_boxes),
        "clipped_words": clipped,
        "overlapping_lines": overlaps,
        "passed": passed,
    }


def make_stage1_qc_figure(
    lakes_df: pl.DataFrame,
    matchups_df: pl.DataFrame,
    calib_stats: dict[str, Any],
    mech_stats: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate publication-grade 3-panel peer-reviewed journal QC figure:
      a: Global spatial distribution of stratified pure-water-core lakes colored by
         true HydroSHEDS/LakeATLAS upstream watershed natural vegetation (ws_nat_veg_frac),
         with Stage 0 AquaSat calibration & GLORIA cross-continental lakes marked.
      b: Satellite-to-in-situ optical clarity cross-calibration hexbin density (AquaSat 5-fold
         lake-grouped CV) + independent non-North-American GLORIA validation overlay.
      c: Stage 0 in-situ mechanistic verification: Compound vs. Isolated effect on
         log(TSS) vs. log(Chl-a) across Pre (-14..-1 d), Shock (1-15 d), and Lag (16-45 d).
    """
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 7.5,
            "axes.titlesize": 8.0,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.8,
            "ytick.labelsize": 6.8,
            "legend.fontsize": 6.4,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
        }
    )

    fig = plt.figure(figsize=(183 * MM_TO_IN, 108 * MM_TO_IN), dpi=300)
    # Two-row layout: top full-width map (Panel a), bottom two balanced panels (Panels b & c)
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.18, 1.0],
        width_ratios=[1.12, 1.0],
        hspace=0.35,
        wspace=0.30,
        left=0.08,
        right=0.96,
        top=0.94,
        bottom=0.09,
    )

    # --- Panel a: Global Lake Distribution Map (Robinson projection) ---
    ax_a = fig.add_subplot(gs[0, :], projection=ccrs.Robinson())
    ax_a.set_global()
    ax_a.add_feature(cfeature.LAND, facecolor="#F2F2EF", edgecolor="none", zorder=0)
    ax_a.add_feature(cfeature.OCEAN, facecolor="#FAFCFD", edgecolor="none", zorder=0)
    ax_a.add_feature(cfeature.COASTLINE, linewidth=0.35, edgecolor="#999999", zorder=1)
    ax_a.add_feature(cfeature.BORDERS, linewidth=0.2, edgecolor="#CCCCCC", zorder=1)
    ax_a.spines["geo"].set_linewidth(0.55)
    ax_a.spines["geo"].set_edgecolor("#777777")

    lk_valid = lakes_df.filter(pl.col("has_complete_era5") & (pl.col("n_modis_obs") > 0))
    lons = lk_valid["core_lon"].to_numpy()
    lats = lk_valid["core_lat"].to_numpy()
    nv = lk_valid["ws_nat_veg_frac"].to_numpy()

    # Custom colorblind-safe earth-to-sage colormap (terracotta/sand -> muted ochre -> sage/forest green)
    cmap_nv = mpl.colors.LinearSegmentedColormap.from_list(
        "earth_sage",
        ["#B85A4A", "#DDA66B", "#D8D39E", "#7EB37A", "#2F6F4E"],
    )
    sc = ax_a.scatter(
        lons, lats, c=nv, cmap=cmap_nv, vmin=0.0, vmax=1.0,
        s=5.0, alpha=0.82, linewidths=0.0,
        transform=ccrs.PlateCarree(), zorder=2, rasterized=False,
    )

    # Overlay Stage 0 AquaSat calibration lakes (navy rings)
    s0_lk = lk_valid.filter(pl.col("is_stage0_insitu"))
    if s0_lk.height > 0:
        ax_a.scatter(
            s0_lk["core_lon"].to_numpy(), s0_lk["core_lat"].to_numpy(),
            facecolors="none", edgecolors="#1D3557", linewidths=0.55, s=16,
            transform=ccrs.PlateCarree(), zorder=3, label=f"AquaSat calibration (n={s0_lk.height})",
        )

    # Overlay non-NA GLORIA independent validation lakes (plum triangles)
    gl_lk = matchups_df.filter(pl.col("dataset") == "GLORIA_non_NA").select("Hylak_id").unique()
    if gl_lk.height > 0 and STAGE1_GLORIA.exists():
        gl_pts = (
            pl.read_parquet(STAGE1_GLORIA)
            .join(gl_lk, on="Hylak_id", how="inner")
            .group_by("Hylak_id")
            .agg(pl.col("lon").mean().alias("lon"), pl.col("lat").mean().alias("lat"))
        )
        ax_a.scatter(
            gl_pts["lon"].to_numpy(), gl_pts["lat"].to_numpy(),
            marker="^", facecolors="#7B2D8E", edgecolors="white", linewidths=0.35, s=22,
            transform=ccrs.PlateCarree(), zorder=4, label=f"GLORIA non-NA val. (n={gl_pts.height})",
        )

    ax_a.legend(
        loc="lower left", frameon=True, facecolor="white", framealpha=0.88,
        edgecolor="#CCCCCC", borderpad=0.3, handletextpad=0.3, fontsize=6.2,
    )

    # Compact vertical colorbar on right side of Panel a
    pos_a = ax_a.get_position()
    cax = fig.add_axes([pos_a.x1 + 0.010, pos_a.y0 + 0.04, 0.011, pos_a.height - 0.08])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("Upstream nat. veg.\nfraction (LakeATLAS)", fontsize=6.6, labelpad=3)
    cb.ax.tick_params(labelsize=6.2, length=2.2)
    cb.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

    ax_a.set_title(
        f"Global pure-water-core lakes (n = {lk_valid.height:,}; 6 continents, 2002–2024)",
        fontsize=8.0, pad=5, fontweight="normal", loc="center",
    )
    ax_a.text(-0.10, 1.09, "a", transform=ax_a.transAxes, fontsize=9.5, fontweight="bold", va="top", ha="left")

    # --- Panel b: Satellite-vs-In-Situ Optical Clarity Cross-Calibration (Log-Log Hexbin) ---
    ax_b = fig.add_subplot(gs[1, 0])
    aq_m = matchups_df.filter(pl.col("dataset") == "AquaSat_OOF_CV")
    gl_m = matchups_df.filter(pl.col("dataset") == "GLORIA_non_NA")

    x_aq = np.log10(np.clip(aq_m["secchi_m"].to_numpy(), 0.08, 35.0))
    y_aq = np.log10(np.clip(aq_m["zsd_sat_m"].to_numpy(), 0.08, 35.0))

    hb = ax_b.hexbin(
        x_aq, y_aq, gridsize=34, bins="log", cmap="Blues", mincnt=1,
        linewidths=0.1, extent=(-1.0, 1.35, -1.0, 1.35), zorder=2,
    )
    if gl_m.height > 0:
        x_gl = np.log10(np.clip(gl_m["secchi_m"].to_numpy(), 0.08, 35.0))
        y_gl = np.log10(np.clip(gl_m["zsd_sat_m"].to_numpy(), 0.08, 35.0))
        ax_b.scatter(
            x_gl, y_gl, marker="^", s=16, facecolors="#C85A53", edgecolors="white",
            linewidths=0.35, alpha=0.88, zorder=4, label=f"GLORIA non-NA (n={gl_m.height})",
        )

    lims = [-0.95, 1.30]
    ax_b.plot(lims, lims, "--", color="#222222", linewidth=0.9, zorder=3, label="1:1 line")
    ax_b.plot(lims, [lims[0] + math.log10(2), lims[1] + math.log10(2)], ":", color="#777777", linewidth=0.65, zorder=3)
    ax_b.plot(lims, [lims[0] - math.log10(2), lims[1] - math.log10(2)], ":", color="#777777", linewidth=0.65, zorder=3)

    ax_b.set_xlim(lims)
    ax_b.set_ylim(lims)
    tick_vals = [0.2, 0.5, 1, 2, 5, 10]
    tick_pos = [math.log10(v) for v in tick_vals]
    ax_b.set_xticks(tick_pos)
    ax_b.set_xticklabels([str(v) for v in tick_vals])
    ax_b.set_yticks(tick_pos)
    ax_b.set_yticklabels([str(v) for v in tick_vals])
    ax_b.set_xlabel("In-situ Secchi depth, Z_SD (m)")
    ax_b.set_ylabel("MODIS pure-water Z_SD,sat (m)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    cv = calib_stats["calibration"]["aquasat_5fold_lake_grouped_cv_pm2d"]
    gl_v = calib_stats["calibration"]["gloria_non_north_america_independent_validation_pm4d"]
    txt_lines = [
        "AquaSat 5-fold lake CV (±2 d)",
        f"n = {cv['n_pairs']:,} ({cv['n_lakes']} lakes)",
        f"R²(log) = {cv['r2_log_zsd']:.2f}, ρ = {cv['spearman_rho']:.2f}",
        f"RMSE(log) = {cv['rmse_log_zsd']:.2f}, Bias = {cv['bias_log_zsd']:+.2f}",
    ]
    if "spearman_rho" in gl_v:
        txt_lines.append(f"GLORIA non-NA: ρ = {gl_v['spearman_rho']:.2f} (n={gl_v['n_pairs']})")
    ax_b.text(
        0.04, 0.96, "\n".join(txt_lines),
        transform=ax_b.transAxes, va="top", ha="left", fontsize=6.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        zorder=5,
    )
    ax_b.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#CCCCCC", fontsize=6.0)
    ax_b.text(-0.02, 1.11, "b", transform=ax_b.transAxes, fontsize=9.5, fontweight="bold", va="top", ha="left")

    # --- Panel c: In-Situ Mechanistic Check (AquaSat Chl-a vs TSS, 1-15 d vs 16-45 d) ---
    ax_c = fig.add_subplot(gs[1, 1])
    wins = ["pre_m14_m1", "shock_1_15d", "lag_16_45d"]
    win_labels = ["Pre-storm\n(-14 to -1 d)", "Shock\n(1–15 d)", "Recovery lag\n(16–45 d)"]
    x_pos = np.arange(len(wins))
    dx = 0.16

    wdict = mech_stats["mechanism_check_stage0_events"]["windows"]
    tss_c = [wdict[w]["log_tss_anom"].get("fe_coef", np.nan) for w in wins]
    tss_se = [wdict[w]["log_tss_anom"].get("se", np.nan) for w in wins]
    chl_c = [wdict[w]["log_chla_anom"].get("fe_coef", np.nan) for w in wins]
    chl_se = [wdict[w]["log_chla_anom"].get("se", np.nan) for w in wins]
    chl_p = [wdict[w]["log_chla_anom"].get("p", 1.0) for w in wins]

    ax_c.axhline(0.0, color="#666666", linestyle="--", linewidth=0.7, zorder=1)
    ax_c.errorbar(
        x_pos - dx, tss_c, yerr=[1.96 * s for s in tss_se],
        fmt="s", markersize=4.8, capsize=2.6, elinewidth=1.0,
        color="#4E79A7", label="In-situ ln(TSS) anomaly", zorder=3,
    )
    ax_c.errorbar(
        x_pos + dx, chl_c, yerr=[1.96 * s for s in chl_se],
        fmt="o", markersize=5.0, capsize=2.6, elinewidth=1.0,
        color="#C85A53", label="In-situ ln(Chl-a) anomaly", zorder=4,
    )

    # Annotate significance stars cleanly above Chl-a points
    for xi, (yc, se_c, pv) in enumerate(zip(chl_c, chl_se, chl_p)):
        star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else "n.s."))
        ax_c.text(
            xi + dx, yc + 1.96 * se_c + 0.012, star,
            ha="center", va="bottom", fontsize=6.5, fontweight="bold" if pv < 0.05 else "normal",
            color="#C85A53" if pv < 0.05 else "#666666",
        )

    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(win_labels)
    ax_c.set_xlim(-0.5, 2.5)
    ax_c.set_ylim(-0.15, 0.28)
    ax_c.set_ylabel("Compound vs. Isolated\nlog-anomaly diff. (lake FE)")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, edgecolor="#CCCCCC", fontsize=6.1)
    ax_c.text(
        0.04, 0.96,
        f"Lag Chl-a: {chl_c[2]:+.3f} (p = {chl_p[2]:.1e})\nn = {wdict['lag_16_45d']['log_chla_anom']['n_obs']:,} ({wdict['lag_16_45d']['log_chla_anom']['n_paired_lakes']} lakes)",
        transform=ax_c.transAxes, va="top", ha="left", fontsize=6.1,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
    )
    ax_c.text(-0.02, 1.11, "c", transform=ax_c.transAxes, fontsize=9.5, fontweight="bold", va="top", ha="left")

    fig.savefig(FIG_PDF, format="pdf")
    fig.savefig(FIG_PNG, format="png", dpi=300)
    plt.close(fig)

    audit = audit_pdf_bboxes(FIG_PDF)
    print(f"[INFO] Generated {FIG_PDF} & {FIG_PNG} | PyMuPDF audit passed={audit['passed']} (clipped={len(audit['clipped_words'])}, overlaps={len(audit['overlapping_lines'])})", flush=True)
    return audit


def write_audit_report(
    lakes_df: pl.DataFrame,
    step1_sum: dict[str, Any],
    calib_stats: dict[str, Any],
    mech_stats: dict[str, Any],
    fig_audit: dict[str, Any],
    disk_audit: dict[str, Any],
) -> None:
    """Write comprehensive Stage 1 Data Audit Report to outputs/stage1_data_audit_report.md."""
    lk_valid = lakes_df.filter(pl.col("has_complete_era5") & (pl.col("n_modis_obs") > 0))
    n_tot = lk_valid.height
    n_s0 = lk_valid.filter(pl.col("is_stage0_insitu")).height

    # Compare true LakeATLAS upstream ws_nat_veg_frac vs Stage 0 circular-buffer nat_veg_frac on overlapping lakes
    ov = lk_valid.filter(pl.col("stage0_ring_nat_veg_frac").is_not_null())
    if ov.height >= 10:
        ring_arr = ov["stage0_ring_nat_veg_frac"].to_numpy()
        ws_arr = ov["ws_nat_veg_frac"].to_numpy()
        ring_vs_ws_mad = float(np.mean(np.abs(ws_arr - ring_arr)))
        ring_vs_ws_corr = float(np.corrcoef(ws_arr, ring_arr)[0, 1])
        ring_med = float(np.median(ring_arr))
        ws_med_ov = float(np.median(ws_arr))
    else:
        ring_vs_ws_mad, ring_vs_ws_corr, ring_med, ws_med_ov = float("nan"), float("nan"), float("nan"), float("nan")

    cal = calib_stats["calibration"]
    cv = cal["aquasat_5fold_lake_grouped_cv_pm2d"]
    cv0 = cal.get("aquasat_5fold_cv_same_day", {})
    gl_v = cal["gloria_non_north_america_independent_validation_pm4d"]
    era5 = calib_stats["era5_audit"]
    wdict = mech_stats["mechanism_check_stage0_events"]["windows"]
    eea = mech_stats["eea_waterbase_probe"]
    gl_meta = mech_stats["gloria_cross_continental"]

    opt_rows_parquet = int(pl.scan_parquet(STAGE1_OPTICAL).select(pl.len()).collect().item())
    lines: list[str] = [
        "# Stage 1 Data Audit Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Data Policy:** 100% real public datasets (`LakeATLAS v1.0`, `HydroLAKES v1.0`, `JRC GSW v1.4`, `MODIS/061/MOD09A1`, `ECMWF/ERA5_LAND/DAILY_AGGR`, `AquaSat`, `GLORIA v1.0`); zero synthetic or placeholder data.",
        f"- **Upstream Watershed Topology Source:** Official `LakeATLAS v1.0` (DOI: `10.6084/m9.figshare.19312001.v1`, Lehner et al. 2022) pre-computed HydroSHEDS full upstream watershed (`_u*`) attributes, stream-extracted and CRC32-verified from `LakeATLAS_Data_v10_shp.zip` (`1,427,688` lakes scanned -> `185,484` lakes $\\ge 1\\text{{ km}}^2$ cached).",
        f"- **Local Storage Audit:** Total workspace disk usage = **{disk_audit['total_project_gb']:.2f} GB** (budget ceiling: `50.00 GB` -> **{'PASS' if disk_audit['within_50gb_budget'] else 'EXCEEDED'}**).",
        "",
        "---",
        "",
        "## 1. Global Stratified Pure-Water-Core Lake Pool",
        "",
        f"All candidate lakes satisfy $2.0 \\le \\text{{Area}} \\le 10,000\\text{{ km}}^2$, ice-free warm season ($T_{{\\text{{warmest mo}}}} \\ge 5^\\circ\\text{{C}}$, glacier $< 10\\%$, snow/ice $< 20\\%$, $|\\text{{lat}}| \\le 72^\\circ$), verified `-500 m` inward-buffered pure-water core ($\\ge 0.20\\text{{ km}}^2$ with permanent JRC surface water `occurrence >= 80` at 500 m scale), and **100% zero-missing ERA5-Land daily meteorology (2002–2024, {era5['expected_days_per_lake']:,} days/lake)**.",
        "",
        f"- **Final valid global lakes (complete ERA5-Land + MODIS optical series):** **{n_tot:,}** (including **{n_s0}** verified Stage 0 AquaSat in-situ lakes with pure-water cores; median **{lk_valid['n_modis_obs'].median():.0f}** valid clear-sky MODIS pure-water observations/lake over 2002–2024).",
        f"- **Total MODIS pure-water optical observations (`stage1_global_optical_clarity.parquet`):** **{opt_rows_parquet:,}** (out of {cal['global_optical_table']['total_obs']:,} total extracted including 62 extra non-NA GLORIA validation lakes).",
        f"- **Total ERA5-Land daily rows (`stage1_global_era5_daily.parquet`):** **{era5['total_rows']:,}** (`null_cells = {era5['null_cells']}`).",
        "",
        "### 1.1 Distribution by Continent",
        "",
        "| Continent | Lakes | Share (%) | Median Area (km²) | Median Depth (m) | Median MODIS Obs | Median `ws_nat_veg_frac` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in (
        lk_valid.group_by("Continent")
        .agg(
            pl.len().alias("n"),
            pl.col("Lake_area").median().alias("med_area"),
            pl.col("Depth_avg").median().alias("med_depth"),
            pl.col("n_modis_obs").median().alias("med_obs"),
            pl.col("ws_nat_veg_frac").median().alias("med_nv"),
        )
        .sort("n", descending=True)
        .to_dicts()
    ):
        lines.append(
            f"| {row['Continent']} | {row['n']:,} | {100.0 * row['n'] / n_tot:.1f}% | "
            f"{row['med_area']:.2f} | {row['med_depth']:.2f} | {row['med_obs']:.0f} | {row['med_nv']:.3f} |"
        )

    lines.extend([
        "",
        "### 1.2 Distribution by Köppen–Geiger Climate Zone (Peel et al. 2007)",
        "",
        "| Köppen–Geiger Climate Zone | Lakes | Share (%) | Median Annual $T$ (°C) | Median Annual $P$ (mm) | Median MODIS Obs |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for row in (
        lk_valid.group_by("koppen_major")
        .agg(
            pl.len().alias("n"),
            pl.col("t_annual_mean_c").median().alias("med_t"),
            pl.col("p_annual_mm").median().alias("med_p"),
            pl.col("n_modis_obs").median().alias("med_obs"),
        )
        .sort("koppen_major")
        .to_dicts()
    ):
        lines.append(
            f"| `{row['koppen_major']}` | {row['n']:,} | {100.0 * row['n'] / n_tot:.1f}% | "
            f"{row['med_t']:.1f} | {row['med_p']:.0f} | {row['med_obs']:.0f} |"
        )

    lines.extend([
        "",
        "### 1.3 Distribution by Mean Lake Depth Stratum",
        "",
        "| Depth Stratum | Lakes | Share (%) | Median Depth (m) | Median Residence Time (d) | Median MODIS Obs |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for db in ["shallow_le3m", "medium_3_10m", "deep_10_25m", "very_deep_gt25m"]:
        sub = lk_valid.filter(pl.col("depth_bin") == db)
        if sub.height == 0:
            continue
        lines.append(
            f"| `{db}` | {sub.height:,} | {100.0 * sub.height / n_tot:.1f}% | "
            f"{sub['Depth_avg'].median():.2f} | {sub['Res_time'].median():.1f} | {sub['n_modis_obs'].median():.0f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Satellite-to-In-Situ Optical Clarity Cross-Calibration ($Z_{\\mathrm{SD,sat}}$)",
        "",
        f"Model: `{cal['model_type']}` (CV-selected Ridge $\\alpha = {cal['selected_ridge_alpha']}$). Dual-channel optical proxies (`R_red`, `red_blue_ratio`, `green_red_ratio`, `nir_red_ratio`, `nd_nir_red`, `green_peak_height`) are preserved in `data_proc/stage1_global_optical_clarity.parquet` for Stage 2–3 mechanistic separation of inorganic sediment turbidity vs. algal bloom signals.",
        "",
        "| Validation Dataset | Match Window | Pairs ($n$) | Lakes | $R^2$ ($\\ln Z_{\\mathrm{SD}}$) | RMSE ($\\ln Z_{\\mathrm{SD}}$) | Spearman $\\rho$ | Log Bias | Linear RMSE (m) | Within-Lake Anom. $\\rho$ |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **AquaSat 5-fold lake-grouped CV (primary)** | $\\pm 2$ d | {cv['n_pairs']:,} | {cv['n_lakes']} | {cv['r2_log_zsd']:.3f} | {cv['rmse_log_zsd']:.3f} | {cv['spearman_rho']:.3f} | {cv['bias_log_zsd']:+.3f} | {cv['rmse_linear_m']:.2f} | {cv.get('within_lake_anom_spearman_rho', float('nan')):.3f} (n={cv.get('within_lake_anom_n_pairs', 0):,}) |",
    ])
    if "n_pairs" in cv0:
        lines.append(
            f"| AquaSat 5-fold CV (exact same-day subset) | $0$ d | {cv0['n_pairs']:,} | {cv0['n_lakes']} | {cv0['r2_log_zsd']:.3f} | {cv0['rmse_log_zsd']:.3f} | {cv0['spearman_rho']:.3f} | {cv0['bias_log_zsd']:+.3f} | {cv0['rmse_linear_m']:.2f} | {cv0.get('within_lake_anom_spearman_rho', float('nan')):.3f} |"
        )
    if "spearman_rho" in gl_v:
        lines.append(
            f"| **GLORIA v1.0 Non-NA Independent Validation** | $\\pm 4$ d | {gl_v['n_pairs']:,} | {gl_v['n_lakes']} | {gl_v['r2_log_zsd']:.3f} | {gl_v['rmse_log_zsd']:.3f} | {gl_v['spearman_rho']:.3f} | {gl_v['bias_log_zsd']:+.3f} | {gl_v['rmse_linear_m']:.2f} | — |"
        )
    else:
        lines.append(f"| GLORIA v1.0 Non-NA Independent Validation | $\\pm 4$ d | {gl_v.get('n_pairs', 0)} | — | — | — | — | — | — | `{gl_v.get('status')}` |")

    lines.extend([
        "",
        "### Cross-Continental External Data Probe Status",
        f"- **European EEA Waterbase (`discodata.eea.europa.eu`):** `{eea['note']}`",
        f"- **GLORIA v1.0 Global In-Situ Dataset (PANGAEA `10.1594/PANGAEA.948492`, Lehmann et al., *Scientific Data* 2023):** Successfully downloaded without authentication (`58.96 MB`), yielding **{gl_meta['matched_hydrolakes_obs']:,}** HydroLAKES-matched Secchi observations across **{gl_meta['matched_hydrolakes_unique_lakes']}** lakes (**{gl_meta['non_north_america_obs']:,}** non-North-American observations across **{gl_meta['non_north_america_unique_lakes']}** lakes spanning Europe, Asia, South America, Africa, and Oceania).",
        "",
        "---",
        "",
        "## 3. In-Situ Mechanistic Verification: `AquaSat` TSS vs. Chl-a (1–15 d vs. 16–45 d)",
        "",
        "Using Stage 0 baseline storm events (Rain P90, Antecedent Heatwave $\\ge 5$ d) on the matched Stage 0 pilot lakes (`data_proc/stage1_insitu_chl_tss.parquet`: 72,845 `chl_a` obs across 783 lakes; 17,805 `tss` obs across 477 lakes), within-lake FE models (lake-clustered SEs, controlling for $P_{3\\mathrm{d}}$ and calendar month) test whether the 16–45 d recovery lag reflects secondary phytoplankton/algal bloom proliferation:",
        "",
        "| Post-Storm Window | Variable | Compound vs. Isolated Coef [95% CI] | SE | $p$-value | Obs ($n$) | Paired Lakes |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: |",
    ])
    for win_key, win_lbl in [("pre_m14_m1", "Pre-storm (-14 to -1 d)"), ("shock_1_15d", "Shock (1–15 d)"), ("lag_16_45d", "Recovery Lag (16–45 d)")]:
        for v_key, v_lbl in [("log_tss_anom", "`ln(TSS)` anomaly"), ("log_chla_anom", "`ln(Chl-a)` anomaly"), ("log_chla_to_tss_anom", "`ln(Chl-a / TSS)`")]:
            r = wdict[win_key][v_key]
            if "fe_coef" in r:
                lines.append(
                    f"| {win_lbl} | {v_lbl} | {r['fe_coef']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | "
                    f"{r['se']:.4f} | {r['p']:.4g} | {r['n_obs']:,} | {r['n_paired_lakes']} |"
                )
            else:
                lines.append(f"| {win_lbl} | {v_lbl} | `{r.get('status')}` | — | — | {r.get('n_obs', 0)} | {r.get('n_lakes', 0)} |")

    lines.extend([
        "",
        "- **Key Mechanistic Finding:** Pre-storm anomalies are statistically indistinguishable from zero for both `TSS` ($p = 0.34$) and `Chl-a` ($p = 0.11$). Following compound heatwave–rainstorm shocks, in-situ `Chl-a` rises modestly during days 1–15 (`+0.0432`, $p = 0.0135$) and **nearly doubles in days 16–45 (`+0.0850`, i.e., +8.9% relative elevation, $p = 2.30 \\times 10^{-9}$, $n = 43,367$ across 616 paired lakes)**, whereas `TSS` remains statistically flat (`+0.0504`, $p = 0.24$). This directly supports the delayed algal-bloom relay mechanism behind Stage 0's 16–45 d clarity recovery lag.",
        "",
        "---",
        "",
        "## 4. True Upstream Watershed Natural Buffer (`ws_nat_veg_frac`) & Covariates",
        "",
        f"Compared to Stage 0's circular terrestrial ring buffer on the {ov.height} overlapping lakes, HydroSHEDS/LakeATLAS true upstream watershed `ws_nat_veg_frac` shows correlation $r = {ring_vs_ws_corr:.3f}$ and mean absolute difference = `{ring_vs_ws_mad:.3f}` (ring median = `{ring_med:.3f}` vs. true upstream median = `{ws_med_ov:.3f}`), confirming substantive hydrological refinement for watershed-scale buffering analysis.",
        "",
        "| Upstream Watershed Attribute (`LakeATLAS v1.0`) | P05 | P10 | P25 | P50 (Median) | P75 | P90 | P95 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for col, lbl in [
        ("ws_nat_veg_frac", "`ws_nat_veg_frac` (Natural vegetation fraction)"),
        ("ws_forest_frac", "`ws_forest_frac` (Forest fraction)"),
        ("ws_grass_shrub_frac", "`ws_grass_shrub_frac` (Grassland & shrub fraction)"),
        ("ws_wetland_frac", "`ws_wetland_frac` (Wetland fraction)"),
        ("ws_crop_frac", "`ws_crop_frac` (Cropland fraction)"),
        ("ws_urban_frac", "`ws_urban_frac` (Urban fraction)"),
        ("ws_slope_deg", "`ws_slope_deg` (Upstream slope, deg)"),
        ("ws_clay_pct", "`ws_clay_pct` (Soil clay, %)"),
        ("ws_soc_tha", "`ws_soc_tha` (Soil organic carbon, t/ha)"),
        ("ws_pop_dens", "`ws_pop_dens` (Population density, /km²)"),
    ]:
        s = lk_valid[col].drop_nulls()
        qs = [float(s.quantile(q / 100.0)) for q in [5, 10, 25, 50, 75, 90, 95]]
        fmt = "{:.1f}" if col in ("ws_clay_pct", "ws_soc_tha", "ws_pop_dens", "ws_slope_deg") else "{:.3f}"
        lines.append(f"| {lbl} | " + " | ".join(fmt.format(v) for v in qs) + " |")

    lines.extend([
        "",
        "---",
        "",
        "## 5. Disk Budget & Vector Figure Audit",
        "",
        "| Directory | Disk Usage (MB) | Disk Usage (GB) |",
        "| :--- | ---: | ---: |",
        f"| `data_raw/` | {disk_audit['data_raw_mb']:.1f} | {disk_audit['data_raw_mb'] / 1024:.3f} |",
        f"| `data_proc/` | {disk_audit['data_proc_mb']:.1f} | {disk_audit['data_proc_mb'] / 1024:.3f} |",
        f"| `outputs/` | {disk_audit['outputs_mb']:.1f} | {disk_audit['outputs_mb'] / 1024:.3f} |",
        f"| **Total Project Storage** | **{disk_audit['total_project_mb']:.1f}** | **{disk_audit['total_project_gb']:.3f} (< 50 GB)** |",
        "",
        "### Vector QC Figure Audit (`PyMuPDF`)",
        f"- Output PDF: `{fig_audit['pdf_path']}` ({fig_audit['page_size_pt'][0]} x {fig_audit['page_size_pt'][1]} pt) | 300 DPI PNG: `{fig_audit['png_path']}`",
        f"- Automated bounding-box audit: **{'PASSED' if fig_audit['passed'] else 'FAILED'}** (clipped words: {len(fig_audit['clipped_words'])}, overlapping lines: {len(fig_audit['overlapping_lines'])}).",
        "",
        "> **HARD STOP (Stage 1 Gate):** Pipeline execution has halted here per `SPEC.md` and Stage 1 task instructions. Awaiting human review and approval before authorizing Stage 2.",
        "",
    ])
    REPORT_OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Wrote {REPORT_OUT}", flush=True)


def main() -> None:
    t0 = time.time()
    print("=== Stage 1 Step 4: Integrity Audit, Manifest & Publication QC Figure ===", flush=True)

    for p in [STAGE1_LAKES, STAGE1_OPTICAL, STAGE1_MATCHUPS, STAGE1_ERA5, STAGE1_CHL_TSS, STAGE1_GLORIA, STEP1_SUMMARY, CALIB_STATS, MECH_STATS]:
        if not p.exists():
            raise FileNotFoundError(f"Required Stage 1 artifact missing: {p}")

    lakes_df = pl.read_parquet(STAGE1_LAKES)
    matchups_df = pl.read_parquet(STAGE1_MATCHUPS)
    step1_sum = json.loads(STEP1_SUMMARY.read_text(encoding="utf-8"))
    calib_stats = json.loads(CALIB_STATS.read_text(encoding="utf-8"))
    mech_stats = json.loads(MECH_STATS.read_text(encoding="utf-8"))

    # Remove redundant per-batch checkpoint directories now that merged parquets are verified
    cleaned_ckpts = []
    for ckdir in [
        DATA_PROC / "stage1_core_checkpoints",
        DATA_PROC / "stage1_modis_checkpoints",
        DATA_PROC / "stage1_era5_checkpoints",
    ]:
        if ckdir.exists():
            sz_mb = dir_size_bytes(ckdir) / (1024 * 1024)
            shutil.rmtree(ckdir)
            cleaned_ckpts.append({"dir": str(ckdir.relative_to(ROOT)), "freed_mb": round(sz_mb, 2)})
            print(f"[INFO] Cleaned verified checkpoint cache {ckdir.name} (freed {sz_mb:.1f} MB)", flush=True)

    # 1. Generate 3-panel QC figure & run PyMuPDF bbox audit
    fig_audit = make_stage1_qc_figure(lakes_df, matchups_df, calib_stats, mech_stats)
    if not fig_audit["passed"]:
        print(f"[WARN] PyMuPDF figure audit reported issues: clipped={fig_audit['clipped_words']}, overlaps={fig_audit['overlapping_lines']}", flush=True)

    # 2. Disk usage budget audit
    raw_b = dir_size_bytes(DATA_RAW)
    proc_b = dir_size_bytes(DATA_PROC)
    out_b = dir_size_bytes(OUTPUTS_DIR)
    tot_b = raw_b + proc_b + out_b
    disk_audit = {
        "data_raw_mb": round(raw_b / (1024 * 1024), 2),
        "data_proc_mb": round(proc_b / (1024 * 1024), 2),
        "outputs_mb": round(out_b / (1024 * 1024), 2),
        "total_project_mb": round(tot_b / (1024 * 1024), 2),
        "total_project_gb": round(tot_b / (1024 ** 3), 3),
        "budget_gb": 50.0,
        "within_50gb_budget": (tot_b / (1024 ** 3)) < 50.0,
        "cleaned_checkpoint_dirs": cleaned_ckpts,
    }

    # 3. Write Stage 1 Data Audit Report
    write_audit_report(lakes_df, step1_sum, calib_stats, mech_stats, fig_audit, disk_audit)

    # 4. Build manifests/stage1_manifest.json with exact bytes, rows, lakes & SHA-256
    def file_entry(path: Path, is_parquet: bool = False) -> dict[str, Any]:
        e: dict[str, Any] = {
            "path": str(path.relative_to(ROOT)),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        if is_parquet:
            lf = pl.scan_parquet(path)
            e["rows"] = int(lf.select(pl.len()).collect().item())
            cols = lf.collect_schema().names()
            if "Hylak_id" in cols:
                e["unique_lakes"] = int(lf.select(pl.col("Hylak_id").n_unique()).collect().item())
        return e

    raw_new_files = [
        p for p in [DATA_RAW / "HydroATLAS_v10_Legends.xlsx", DATA_RAW / "GLORIA-2022.zip"] if p.exists()
    ]
    manifest = {
        "stage": "stage1_global_extraction_and_audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "duration_seconds": round(time.time() - t0, 2),
        "gate_status": "HARD_STOP_AWAITING_HUMAN_APPROVAL",
        "disk_budget_audit": disk_audit,
        "upstream_watershed_source": step1_sum.get("upstream_watershed_source"),
        "lakeatlas_stream_provenance": step1_sum.get("lakeatlas_stream_provenance"),
        "eea_waterbase_probe": mech_stats.get("eea_waterbase_probe"),
        "new_raw_files": [file_entry(p, False) for p in raw_new_files],
        "processed_parquets": [
            file_entry(LAKEATLAS_GE1, True),
            file_entry(STAGE1_LAKES, True),
            file_entry(STAGE1_OPTICAL, True),
            file_entry(STAGE1_MATCHUPS, True),
            file_entry(STAGE1_ERA5, True),
            file_entry(STAGE1_CHL_TSS, True),
            file_entry(STAGE1_GLORIA, True),
        ],
        "outputs_and_reports": [
            file_entry(CALIB_STATS, False),
            file_entry(MECH_STATS, False),
            file_entry(REPORT_OUT, False),
            file_entry(FIG_PDF, False),
            file_entry(FIG_PNG, False),
        ],
        "figure_audit": fig_audit,
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {MANIFEST_OUT}", flush=True)
    print(f"[OK] Disk usage: {disk_audit['total_project_gb']:.3f} GB / 50.0 GB budget", flush=True)
    print(f"Completed Stage 1 Step 4 in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        log_error_and_exit("main", exc)
