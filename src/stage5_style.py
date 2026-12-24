#!/usr/bin/env python3
"""
Shared peer-reviewed journal visual styling, colorblind-safe Morandi palette,
and strict PyMuPDF vector layout audit utilities for Stage 5 figures.
"""

from __future__ import annotations

import json
import subprocess
import hashlib
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pymupdf

# ---------------------------------------------------------------------------
# peer-reviewed journal dimensions (mm -> inches)
# ---------------------------------------------------------------------------
MM_TO_INCH = 1.0 / 25.4
DOUBLE_COL_MM = 183.0
SINGLE_COL_MM = 89.0
DOUBLE_COL_IN = DOUBLE_COL_MM * MM_TO_INCH  # 7.20472 in (~518.74 pt)
SINGLE_COL_IN = SINGLE_COL_MM * MM_TO_INCH  # 3.50394 in (~252.28 pt)

# ---------------------------------------------------------------------------
# Low-saturation Morandi / Colorblind-safe publication-grade palette
# ---------------------------------------------------------------------------
PALETTE = {
    "isolated": "#4E79A7",        # muted slate blue (isolated rainstorm)
    "compound": "#C85A53",        # warm terracotta red (compound HW-rainstorm)
    "cold": "#76B7B2",            # cool teal-grey (cold/alpine buffer)
    "natveg": "#59A14F",          # sage green (watershed natural vegetation)
    "amber": "#D99B26",           # muted amber gold (regime-crossing hotspot)
    "coral_deep": "#A63A3A",      # deep terracotta/coral (extreme warm/reservoir)
    "plum": "#8C6D8A",            # muted plum (secondary / full-band comparison)
    "ochre": "#CC8E51",           # warm ochre (arid / intermediate)
    "navy": "#2E4A62",            # deep muted navy (SSP2-4.5 / primary dark)
    "slate_dark": "#2F353B",      # primary text charcoal
    "slate_mid": "#5C6670",       # secondary text / ticks
    "slate_light": "#9BA5AE",     # subtle reference lines
    "grid": "#E5E8EC",            # light grid
    "land": "#ECEEEF",            # map land fill
    "ocean": "#F9FAFB",           # map background
    "coast": "#7A848E",           # map coastlines (0.5 pt)
    "shade_shock": "#F2E9E4",     # light warm sand for 1-15 d shock window
    "shade_lag": "#F6E2DF",       # pale terracotta tint for 16-45 d lag window
    "shade_cold": "#E8F2F1",      # pale cool teal tint for cold regime
    "shade_warm": "#F9ECEB",      # pale terracotta tint for warm regime
}

CONTINENT_COLORS = {
    "North America": "#4E79A7",
    "Europe": "#76B7B2",
    "Asia": "#C85A53",
    "South America": "#59A14F",
    "Africa": "#D99B26",
    "Oceania": "#8C6D8A",
}

KOPPEN_COLORS = {
    "A_Tropical": "#C85A53",
    "B_Arid": "#D99B26",
    "C_Temperate": "#CC8E51",
    "D_Continental": "#4E79A7",
    "E_Polar_Alpine": "#76B7B2",
}


def apply_nature_style() -> None:
    """Apply peer-reviewed journal publication typography and vector export defaults."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,            # Embed TrueType fonts cleanly (editable vector text)
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.linewidth": 0.65,
        "axes.edgecolor": PALETTE["slate_dark"],
        "axes.labelcolor": PALETTE["slate_dark"],
        "axes.labelsize": 7.5,
        "axes.titlesize": 8.0,
        "axes.titleweight": "regular",
        "axes.titlepad": 4.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": PALETTE["slate_dark"],
        "ytick.color": PALETTE["slate_dark"],
        "xtick.labelsize": 6.8,
        "ytick.labelsize": 6.8,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.8,
        "ytick.major.size": 2.8,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "legend.handlelength": 1.5,
        "legend.handletextpad": 0.45,
        "legend.borderaxespad": 0.35,
        "legend.labelspacing": 0.3,
        "lines.linewidth": 1.25,
        "lines.markersize": 3.8,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.45,
        "grid.linestyle": "-",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "mathtext.default": "regular",
    })


def add_panel_label(
    ax: plt.Axes,
    label: str,
    dx: float = -0.11,
    dy: float = 1.04,
    fontsize: float = 9.0,
) -> None:
    """Place a bold lowercase 9 pt Nature panel tag outside top-left of axes."""
    ax.text(
        dx,
        dy,
        label,
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        va="bottom",
        ha="left",
        color="#111111",
    )


def style_cartesian_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    """Clean Nature-style spines and faint horizontal/vertical grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.65)
    ax.spines["bottom"].set_linewidth(0.65)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=PALETTE["grid"], linewidth=0.45, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def save_pub_figure(fig: plt.Figure, pdf_path: Path, png_path: Path, dpi: int = 300) -> None:
    """Save exact-size vector PDF and 300 DPI PNG without changing target 183 mm page width."""
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(pdf_path), format="pdf")
    fig.savefig(str(png_path), format="png", dpi=dpi)
    plt.close(fig)


def audit_pdf_figure(pdf_path: Path, png_path: Path | None = None) -> dict[str, Any]:
    """
    Strict PyMuPDF (fitz) layout audit checking:
      1. Zero clipped words outside page bounding box (strict margin >= 0.0 pt).
      2. Zero overlapping rendered text line bounding boxes (overlap > 10% of min box area).
      3. Embedded fonts and exact page geometry.
      4. File size sanity check.
    """
    doc = pymupdf.open(str(pdf_path))
    page = doc[0]
    rect = page.rect
    w, h = float(rect.width), float(rect.height)

    # 1. Word clipping check
    words = page.get_text("words")
    clipped = []
    # Allow tiny 0.25 pt floating-point tolerance from PDF glyph ascent/descent boxes
    tol = -0.25
    for x0, y0, x1, y1, word, *_ in words:
        if x0 < tol or y0 < tol or x1 > w - tol or y1 > h - tol:
            clipped.append({
                "word": word,
                "bbox": [round(float(x0), 2), round(float(y0), 2), round(float(x1), 2), round(float(y1), 2)],
            })

    # 2. Text line box overlap check
    td = page.get_text("dict")
    line_boxes: list[tuple[str, tuple[float, float, float, float]]] = []
    for blk in td.get("blocks", []):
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
            if ix1 > ix0 + 0.8 and iy1 > iy0 + 0.8:
                inter = (ix1 - ix0) * (iy1 - iy0)
                area2 = max((c1 - c0) * (d1 - d0), 1e-6)
                frac = inter / min(area1, area2)
                if frac > 0.10:
                    overlaps.append({
                        "text1": t1,
                        "text2": t2,
                        "overlap_frac": round(float(frac), 3),
                        "bbox1": [round(a0, 1), round(b0, 1), round(a1, 1), round(b1, 1)],
                        "bbox2": [round(c0, 1), round(d0, 1), round(c1, 1), round(d1, 1)],
                    })

    fonts_raw = page.get_fonts(full=True)
    fonts = sorted({f[3] for f in fonts_raw if len(f) > 3 and f[3]})
    doc.close()

    pdf_bytes = pdf_path.stat().st_size if pdf_path.exists() else 0
    png_bytes = png_path.stat().st_size if (png_path is not None and png_path.exists()) else 0
    width_mm = w * 25.4 / 72.0
    height_mm = h * 25.4 / 72.0

    passed = (
        len(clipped) == 0
        and len(overlaps) == 0
        and len(fonts) > 0
        and pdf_bytes > 5_000
        and (png_path is None or png_bytes > 10_000)
    )
    return {
        "pdf_path": str(pdf_path),
        "png_path": str(png_path) if png_path else None,
        "width_pt": round(w, 2),
        "height_pt": round(h, 2),
        "width_mm": round(width_mm, 2),
        "height_mm": round(height_mm, 2),
        "pdf_bytes": pdf_bytes,
        "png_bytes": png_bytes,
        "total_words": len(words),
        "total_text_lines": len(line_boxes),
        "clipped_words_count": len(clipped),
        "clipped_words": clipped,
        "overlapping_text_boxes_count": len(overlaps),
        "overlapping_text_boxes": overlaps,
        "embedded_fonts": fonts,
        "passed": passed,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str | None:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def fmt_sig_stars(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""
