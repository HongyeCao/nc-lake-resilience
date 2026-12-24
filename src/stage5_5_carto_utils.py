#!/usr/bin/env python3
"""
Stage 5.5 Cartographic Craftsmanship & Scientific Visualization Engine.

Implements:
  - publication-grade double-column (183 mm) typography & Morandi colorblind-safe palettes.
  - High-craft Equal-Earth / Robinson global maps with Natural Earth 50m land (#F3F2EE),
    pale ocean (#ECF2F7), 50m river network (#B5C7DA, 0.30 pt), coastlines (#4A5568, 0.45 pt),
    country borders (#CFD6DE, 0.25 pt), and ultra-fine 30-deg graticules.
  - Dual-layer anti-overplotting rendering: 2.5-deg spatial smoothed land-masked background
    mesh + sorted white-halo lake dots (edgecolor='white', lw=0.25-0.35, graded size/alpha).
  - 3x3 bivariate color palette & diamond legend inset (strictly placed in ocean voids).
  - Smooth Alluvial/Sankey flow ribbons and Ridgeline/Half-Raincloud density helpers.
  - Strict PyMuPDF (fitz) bounding-box clipping & text-overlap audit.
"""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pymupdf
from scipy.ndimage import gaussian_filter

# ---------------------------------------------------------------------------
# Dimensions & Palette
# ---------------------------------------------------------------------------
MM_TO_INCH = 1.0 / 25.4
DOUBLE_COL_MM = 183.0
DOUBLE_COL_IN = DOUBLE_COL_MM * MM_TO_INCH  # 7.20472 in

PALETTE = {
    "isolated": "#4E79A7",
    "compound": "#C85A53",
    "cold": "#5B9E9B",
    "cold_light": "#84BFB9",
    "natveg": "#59A14F",
    "amber": "#D99B26",
    "coral_deep": "#9B2C2C",
    "plum": "#7E5F82",
    "ochre": "#C9894B",
    "navy": "#26435A",
    "slate_dark": "#252B31",
    "slate_mid": "#54606B",
    "slate_light": "#93A0AC",
    "grid": "#E4E8EC",
    "land": "#F3F2EE",
    "ocean": "#EDF3F8",
    "coast": "#4A5568",
    "border": "#CFD6DE",
    "river": "#B5C7DA",
    "lakes_bg": "#DDE7F0",
    "graticule": "#C5D0DB",
}

# 3x3 Bivariate Palette (Colorblind-considered Morandi: X = Red Turbidity, Y = Green-Peak Algae)
# Rows = Y (low, mid, high algal green peak); Cols = X (low, mid, high red turbidity)
BIVARIATE_3X3 = [
    ["#E8E6E1", "#E2B2A2", "#C45B4D"],  # Y low (low algae): gray -> soft peach -> terracotta
    ["#B8D4C2", "#A9A59B", "#A65359"],  # Y mid: pale sage -> warm taupe -> dusty crimson
    ["#4E9465", "#4D796E", "#5C2A45"],  # Y high (high algae): sage green -> deep teal -> deep wine/plum
]


def apply_nature_carto_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.60,
        "axes.edgecolor": PALETTE["slate_dark"],
        "axes.labelcolor": PALETTE["slate_dark"],
        "axes.labelsize": 7.3,
        "axes.titlesize": 7.8,
        "axes.titleweight": "regular",
        "axes.titlepad": 4.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": PALETTE["slate_dark"],
        "ytick.color": PALETTE["slate_dark"],
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "legend.fontsize": 6.2,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "lines.linewidth": 1.2,
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.42,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 300,
        "mathtext.default": "regular",
    })


def add_tag(ax: plt.Axes, tag: str, dx: float = -0.06, dy: float = 1.02, fontsize: float = 9.2) -> None:
    ax.text(
        dx, dy, tag, transform=ax.transAxes,
        fontsize=fontsize, fontweight="bold", va="bottom", ha="left", color="#111111",
    )


def style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.6)
    ax.spines["bottom"].set_linewidth(0.6)
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color=PALETTE["grid"], linewidth=0.42, zorder=0)
    else:
        ax.grid(False)
    ax.set_axisbelow(True)


def make_div_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "morandi_div_55",
        ["#7E2222", "#C85A53", "#E8B8AA", "#F5F3EF", "#A5D0CB", "#4D9294", "#225368"],
        N=256,
    )


def make_seq_warm_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "morandi_warm_55",
        ["#F8F3EC", "#F0D39F", "#DF9D53", "#C85A53", "#7E2222"],
        N=256,
    )


def make_seq_green_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "morandi_green_55",
        ["#F3F7F2", "#CAE0C4", "#86BC7D", "#4D8E45", "#235320"],
        N=256,
    )


def make_seq_blue_cmap() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        "morandi_blue_55",
        ["#F2F6FA", "#C4D7E6", "#7BA2C2", "#406E96", "#1D3B56"],
        N=256,
    )


def setup_global_map_ax(
    ax: plt.Axes,
    rivers: bool = True,
    graticules: bool = True,
    extent: list[float] | None = None,
    scale: str = "50m",
) -> None:
    """Apply high-craftsmanship Nature cartographic basemap styling."""
    if extent is not None:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    else:
        ax.set_global()
    ax.set_facecolor(PALETTE["ocean"])
    ax.add_feature(cfeature.LAND.with_scale(scale), facecolor=PALETTE["land"], edgecolor="none", zorder=1)
    ax.add_feature(cfeature.LAKES.with_scale(scale), facecolor=PALETTE["lakes_bg"], edgecolor="#B7C8D8", linewidth=0.20, zorder=2)
    if rivers:
        ax.add_feature(
            cfeature.RIVERS.with_scale(scale),
            edgecolor=PALETTE["river"], linewidth=0.30, alpha=0.85, zorder=2.5,
        )
    ax.add_feature(cfeature.BORDERS.with_scale(scale), edgecolor=PALETTE["border"], linewidth=0.25, zorder=3)
    ax.add_feature(cfeature.COASTLINE.with_scale(scale), edgecolor=PALETTE["coast"], linewidth=0.45, zorder=3.5)
    if graticules:
        gl = ax.gridlines(
            crs=ccrs.PlateCarree(), draw_labels=False,
            linewidth=0.25, color=PALETTE["graticule"], alpha=0.55, linestyle="-", zorder=1.5,
        )
        gl.xlocator = mpl.ticker.FixedLocator(np.arange(-150, 181, 30))
        gl.ylocator = mpl.ticker.FixedLocator(np.arange(-60, 91, 30))
    for sp in ax.spines.values():
        sp.set_edgecolor("#8A97A4")
        sp.set_linewidth(0.55)


def plot_dual_layer_lakes(
    ax: plt.Axes,
    lon: np.ndarray,
    lat: np.ndarray,
    vals: np.ndarray,
    cmap: Any,
    norm: Normalize,
    grid_res: float = 2.5,
    bg_alpha: float = 0.42,
    s_min: float = 5.5,
    s_max: float = 16.0,
    halo_lw: float = 0.28,
    sort_by_abs: bool = True,
    zorder_base: float = 4.0,
) -> Any:
    """
    Two-layer anti-overplotting lake visualization:
      Layer 1: 2.5-deg Gaussian-smoothed spatial background field (masked to populated cells).
      Layer 2: Individual lake points sorted by |val| (or val) ascending, with crisp white halos
               and graded marker radius/alpha so dense regions remain legible and hotspots stand out.
    """
    valid = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(vals)
    lo, la, va = lon[valid], lat[valid], vals[valid]

    # Layer 1: 2.5-deg spatial smoothed aggregation field
    lon_edges = np.arange(-180.0, 180.0 + grid_res, grid_res)
    lat_edges = np.arange(-60.0, 75.0 + grid_res, grid_res)
    cnt, _, _ = np.histogram2d(la, lo, bins=[lat_edges, lon_edges])
    val_sum, _, _ = np.histogram2d(la, lo, bins=[lat_edges, lon_edges], weights=va)

    # Smooth numerator & denominator slightly (sigma=0.75 cell) to bridge adjacent clusters cleanly
    sm_cnt = gaussian_filter(cnt.astype(float), sigma=0.75)
    sm_sum = gaussian_filter(val_sum.astype(float), sigma=0.75)
    field = np.where(sm_cnt >= 0.35, sm_sum / np.maximum(sm_cnt, 1e-6), np.nan)

    lon_grid, lat_grid = np.meshgrid(lon_edges, lat_edges)
    ax.pcolormesh(
        lon_grid, lat_grid, np.ma.masked_invalid(field),
        cmap=cmap, norm=norm, alpha=bg_alpha, shading="flat",
        transform=ccrs.PlateCarree(), zorder=zorder_base, rasterized=True,
    )

    # Layer 2: Sorted white-halo lake markers
    if sort_by_abs:
        order = np.argsort(np.abs(va))
        mag = np.abs(va[order])
        m_ref = np.nanpercentile(mag, 92) if len(mag) > 10 else 1.0
        frac = np.clip(mag / max(m_ref, 1e-6), 0.0, 1.0)
    else:
        order = np.argsort(va)
        v_lo, v_hi = np.nanpercentile(va, 5), np.nanpercentile(va, 95)
        frac = np.clip((va[order] - v_lo) / max(v_hi - v_lo, 1e-6), 0.0, 1.0)

    sizes = s_min + (s_max - s_min) * (frac ** 1.15)
    sc = ax.scatter(
        lo[order], la[order],
        c=va[order], cmap=cmap, norm=norm,
        s=sizes, alpha=0.88,
        edgecolors="white", linewidths=halo_lw,
        transform=ccrs.PlateCarree(), zorder=zorder_base + 1.0,
    )
    return sc


def draw_bivariate_diamond_legend(
    fig: plt.Figure,
    bounds: list[float],
    xlabel: str = "Red turbidity",
    ylabel: str = "Green-peak algae",
) -> plt.Axes:
    """
    Draw a crisp rotated 3x3 diamond bivariate legend in an inset axes placed over ocean void.
    bounds = [left, bottom, width, height] in figure coordinates.
    """
    ax_leg = fig.add_axes(bounds)
    ax_leg.set_xlim(-2.6, 2.6)
    ax_leg.set_ylim(-2.5, 2.8)
    ax_leg.set_aspect("equal")
    ax_leg.axis("off")

    # Rotate 45 deg: cell (ix, iy) in {0,1,2}^2 -> diamond vertices
    # u = (ix - iy) * s, v = (ix + iy - 2) * s
    s = 0.62
    for iy in range(3):
        for ix in range(3):
            col = BIVARIATE_3X3[iy][ix]
            cx = (ix - iy) * s
            cy = (ix + iy - 2) * s
            poly = mpatches.Polygon(
                [(cx, cy - s), (cx + s, cy), (cx, cy + s), (cx - s, cy)],
                facecolor=col, edgecolor="white", linewidth=0.55, zorder=3,
            )
            ax_leg.add_patch(poly)

    # Arrows along lower-left -> lower-right (X) and lower-left -> upper-left (Y)
    # Bottom vertex is (0, -3*s) = (0, -1.86); right vertex is (3*s, 0); left vertex is (-3*s, 0)
    ax_leg.annotate(
        "", xy=(2.05, -0.05), xytext=(0.08, -2.02),
        arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color=PALETTE["slate_dark"], lw=0.75),
    )
    ax_leg.annotate(
        "", xy=(-2.05, -0.05), xytext=(-0.08, -2.02),
        arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.25", color=PALETTE["slate_dark"], lw=0.75),
    )
    ax_leg.text(1.38, -1.42, xlabel, fontsize=5.3, ha="left", va="top", color=PALETTE["slate_dark"], fontweight="bold")
    ax_leg.text(-1.38, -1.42, ylabel, fontsize=5.3, ha="right", va="top", color=PALETTE["slate_dark"], fontweight="bold")
    ax_leg.text(0.0, 2.02, "Dual relay\nhigh", fontsize=5.1, ha="center", va="bottom", color="#5C2A45", fontweight="bold")
    return ax_leg


def draw_sankey_ribbon(
    ax: plt.Axes,
    x0: float,
    x1: float,
    y0_bot: float,
    y0_top: float,
    y1_bot: float,
    y1_top: float,
    color: str,
    alpha: float = 0.48,
    zorder: float = 2.0,
) -> None:
    """Draw a smooth cubic Bezier alluvial/Sankey flow ribbon between two vertical bars."""
    xm = 0.5 * (x0 + x1)
    verts = [
        (x0, y0_bot),
        (xm, y0_bot), (xm, y1_bot), (x1, y1_bot),
        (x1, y1_top),
        (xm, y1_top), (xm, y0_top), (x0, y0_top),
        (x0, y0_bot),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.LINETO,
        MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4,
        MplPath.CLOSEPOLY,
    ]
    patch = mpatches.PathPatch(
        MplPath(verts, codes), facecolor=color, edgecolor="none", alpha=alpha, zorder=zorder
    )
    ax.add_patch(patch)


def save_pub_figure(fig: plt.Figure, pdf_path: Path, png_path: Path, dpi: int = 300) -> None:
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(pdf_path), format="pdf")
    fig.savefig(str(png_path), format="png", dpi=dpi)
    plt.close(fig)


def audit_pdf_figure(pdf_path: Path, png_path: Path | None = None) -> dict[str, Any]:
    """Strict PyMuPDF bounding-box check: zero clipped words & zero overlapping text boxes."""
    doc = pymupdf.open(str(pdf_path))
    page = doc[0]
    rect = page.rect
    w, h = float(rect.width), float(rect.height)

    words = page.get_text("words")
    clipped = []
    tol = -0.35
    for x0, y0, x1, y1, word, *_ in words:
        if x0 < tol or y0 < tol or x1 > w - tol or y1 > h - tol:
            clipped.append({
                "word": word,
                "bbox": [round(float(x0), 2), round(float(y0), 2), round(float(x1), 2), round(float(y1), 2)],
            })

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
    width_ok = abs(width_mm - 183.0) <= 0.6

    passed = (
        len(clipped) == 0
        and len(overlaps) == 0
        and len(fonts) > 0
        and width_ok
        and pdf_bytes > 5_000
        and (png_path is None or png_bytes > 10_000)
    )
    return {
        "pdf_path": str(pdf_path),
        "png_path": str(png_path) if png_path else None,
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


def fmt_sig(p: float | None) -> str:
    if p is None or not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""
