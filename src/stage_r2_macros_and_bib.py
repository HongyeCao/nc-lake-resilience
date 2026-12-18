#!/usr/bin/env python3
"""
Stage R2 — Module R2.1: Crossref-Verified Bibliography Upgrade & Zero-Drift LaTeX Macros
========================================================================================
1. Verifies 69 peer-reviewed references via Crossref REST API (HTTP 200) + OpenAlex cross-check:
   - Retains all 62 existing verified works.
   - Adds 3 key 2025–2026 neighboring studies:
       * Woolway et al. (2025) Nature Reviews Earth & Environment (10.1038/s43017-025-00710-w)
       * Zhang et al. (2025) Science Bulletin (10.1016/j.scib.2025.10.045)
       * Xue et al. (2026) Communications Earth & Environment (10.1038/s43247-026-03446-7)
   - Adds 4 foundational methodological classics:
       * Davies (2002) Biometrika (10.1093/biomet/89.2.484) — segmented breakpoint test
       * Cragg (1971) Econometrica (10.2307/1909582) — two-stage hurdle model
       * Royston & Parmar (2013) BMC Med Res Methodol (10.1186/1471-2288-13-152) — RMST
       * Cameron, Gelbach & Miller (2011) JBES (10.1198/jbes.2010.07136) — multiway clustering
   - Protects proper nouns & acronyms ({Yangtze River Valley}, {India}, {3D}, {OLI}, {PACE-OCI}, etc.).
   - Enforces 2022–2026 recency > 82.0% and 100% Crossref HTTP 200.

2. Computes exact continental & per-lake Two-Stage Hurdle RMST-45 burdens from real
   Stage 4 CMIP6 ensemble data + Stage R1.5 fitted Stage-1 Logit & Stage-2 Weibull AFT
   parameters (Zero-Mock-Data, cached to data_proc/stage_r2_hurdle_lakes.parquet).

3. Merges Stage R1 authoritative metrics into outputs/stats_summary.json and generates
   purely alphabetic camelCase LaTeX macros in manuscript/metrics_macros.tex.
"""

from __future__ import annotations

import concurrent.futures
import html
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import requests

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
DATA_PROC = ROOT / "data_proc"
MS_DIR = ROOT / "manuscript"
OUT_R1 = OUTPUTS / "review_rectification"
BIB_OUT = MS_DIR / "references.bib"
BIB_AUDIT_OUT = OUTPUTS / "stage_r2_bib_audit.json"
STATS_SUMMARY_PATH = OUTPUTS / "stats_summary.json"
R1_STATS_PATH = OUT_R1 / "stage_r1_rectification_stats.json"
MACROS_OUT = MS_DIR / "metrics_macros.tex"

MAILTO = "caohy@chd.edu.cn"
HEADERS = {"User-Agent": f"NC-Lake-Resilience-StageR2/1.0 (mailto:{MAILTO})"}

# ---------------------------------------------------------------------------
# 69 Curated Peer-Reviewed References: 57 recent (2022-2026, 82.61%) + 12 classics
# ---------------------------------------------------------------------------
CURATED_WORKS: list[dict[str, Any]] = [
    # --- Foundational Data & Statistical Classics (12 papers, <= 2021) ---
    {"key": "messager2016hydrolakes", "doi": "10.1038/ncomms13603", "theme": "foundational_data", "expected_year": 2016, "expected_hint": "HydroLAKES global lakes"},
    {"key": "pekel2016high", "doi": "10.1038/nature20584", "theme": "foundational_data", "expected_year": 2016, "expected_hint": "High-resolution mapping of global surface water"},
    {"key": "ross2019aquasat", "doi": "10.1029/2019WR024883", "theme": "foundational_data", "expected_year": 2019, "expected_hint": "AquaSat"},
    {"key": "munozsabater2021era5land", "doi": "10.5194/essd-13-4349-2021", "theme": "foundational_data", "expected_year": 2021, "expected_hint": "ERA5-Land"},
    {"key": "peel2007koppen", "doi": "10.5194/hess-11-1633-2007", "theme": "foundational_data", "expected_year": 2007, "expected_hint": "Koppen-Geiger climate classification"},
    {"key": "turnbull1976empirical", "doi": "10.1111/j.2517-6161.1976.tb01597.x", "theme": "foundational_stats", "expected_year": 1976, "expected_hint": "empirical distribution function arbitrarily grouped censored"},
    {"key": "davies2002hypothesis", "doi": "10.1093/biomet/89.2.484", "theme": "foundational_stats", "expected_year": 2002, "expected_hint": "Hypothesis testing nuisance parameter linear model"},
    {"key": "cragg1971hurdle", "doi": "10.2307/1909582", "theme": "foundational_stats", "expected_year": 1971, "expected_hint": "Limited Dependent Variables"},
    {"key": "royston2013rmst", "doi": "10.1186/1471-2288-13-152", "theme": "foundational_stats", "expected_year": 2013, "expected_hint": "Restricted mean survival time"},
    {"key": "cameron2011multiway", "doi": "10.1198/jbes.2010.07136", "theme": "foundational_stats", "expected_year": 2011, "expected_hint": "Robust Inference Multiway Clustering"},
    {"key": "woolway2021lake", "doi": "10.1038/s41586-020-03119-1", "theme": "foundational_lakes", "expected_year": 2021, "expected_hint": "Lake heatwaves under climate change"},
    {"key": "ho2019widespread", "doi": "10.1038/s41586-019-1648-7", "theme": "foundational_lakes", "expected_year": 2019, "expected_hint": "Widespread global increase in intense lake phytoplankton blooms"},

    # --- Cluster A: Compound Heatwave-Rainstorm & Hydroclimate Whiplash (2022-2026, 11 papers) ---
    {"key": "swain2025hydroclimate", "doi": "10.1038/s43017-024-00624-z", "theme": "compound_extremes", "expected_year": 2025, "expected_hint": "Hydroclimate volatility on a warming Earth"},
    {"key": "tan2023precipitation", "doi": "10.1038/s41467-023-38510-9", "theme": "compound_extremes", "expected_year": 2023, "expected_hint": "Increasing global precipitation whiplash"},
    {"key": "gu2022global", "doi": "10.1029/2022gl097726", "theme": "compound_extremes", "expected_year": 2022, "expected_hint": "Global increases in compound flood-hot extreme hazards"},
    {"key": "sauter2023compound", "doi": "10.1016/j.wace.2023.100563", "theme": "compound_extremes", "expected_year": 2023, "expected_hint": "Compound extreme hourly rainfall preconditioned by heatwaves"},
    {"key": "chen2022greater", "doi": "10.1029/2022gl099485", "theme": "compound_extremes", "expected_year": 2022, "expected_hint": "Greater flash flood risks from hourly precipitation extremes preconditioned by heatwaves"},
    {"key": "sauter2023fronts", "doi": "10.1029/2023jd038761", "theme": "compound_extremes", "expected_year": 2023, "expected_hint": "Compounding heatwave-extreme rainfall events driven by fronts"},
    {"key": "miao2024sequential", "doi": "10.1038/s41612-024-00613-5", "theme": "compound_extremes", "expected_year": 2024, "expected_hint": "sequential extreme precipitation-heatwave compounds"},
    {"key": "zhou2023concurrent", "doi": "10.1126/sciadv.abo1638", "theme": "compound_extremes", "expected_year": 2023, "expected_hint": "Global concurrent climate extremes exacerbated"},
    {"key": "bevacqua2022precipitation", "doi": "10.1038/s41558-022-01309-5", "theme": "compound_extremes", "expected_year": 2022, "expected_hint": "Precipitation trends determine future occurrences of compound hot-dry events"},
    {"key": "ganguli2024humid", "doi": "10.1029/2023ef004074", "theme": "compound_extremes", "expected_year": 2024, "expected_hint": "compound humid heat stress-extreme rainfall hotspots"},
    {"key": "fu2025whiplash", "doi": "10.1029/2025wr040607", "theme": "compound_extremes", "expected_year": 2025, "expected_hint": "Intensifying hydroclimate whiplash"},

    # --- Cluster B: Global Lake Warming, Compound Lake Extremes, Stratification & Deoxygenation (2022-2026, 13 papers) ---
    {"key": "woolway2025compound", "doi": "10.1038/s43017-025-00710-w", "theme": "lake_thermal", "expected_year": 2025, "expected_hint": "Extreme and compound events in lakes"},
    {"key": "tong2023global", "doi": "10.1038/s44221-023-00148-8", "theme": "lake_thermal", "expected_year": 2023, "expected_hint": "Global lakes are warming slower than surface air temperature"},
    {"key": "woolway2022severe", "doi": "10.1029/2021gl097031", "theme": "lake_thermal", "expected_year": 2022, "expected_hint": "Severe lake heatwaves attributable to human-induced global warming"},
    {"key": "woolway2024multivariate", "doi": "10.1038/s41467-024-49012-7", "theme": "lake_thermal", "expected_year": 2024, "expected_hint": "Multivariate extremes in lakes"},
    {"key": "wang2024disproportionate", "doi": "10.1038/s41558-024-02122-y", "theme": "lake_thermal", "expected_year": 2024, "expected_hint": "Disproportionate impact of atmospheric heat events on lake surface water temperature"},
    {"key": "woolway2025subsurface", "doi": "10.1038/s41558-025-02314-0", "theme": "lake_thermal", "expected_year": 2025, "expected_hint": "Subsurface heatwaves in lakes"},
    {"key": "fleischmann2025amazon", "doi": "10.1126/science.adr4029", "theme": "lake_thermal", "expected_year": 2025, "expected_hint": "Extreme warming of Amazon waters"},
    {"key": "zhang2025deoxygenation", "doi": "10.1126/sciadv.adt5369", "theme": "lake_thermal", "expected_year": 2025, "expected_hint": "Climate warming and heatwaves accelerate global lake deoxygenation"},
    {"key": "jansen2024deoxygenation", "doi": "10.1038/s41558-024-02058-3", "theme": "lake_thermal", "expected_year": 2024, "expected_hint": "Climate-driven deoxygenation of northern lakes"},
    {"key": "jane2022longer", "doi": "10.1111/gcb.16525", "theme": "lake_thermal", "expected_year": 2022, "expected_hint": "Longer duration of seasonal stratification contributes to widespread increases in lake hypoxia"},
    {"key": "li2022earlier", "doi": "10.1038/s41467-022-32830-y", "theme": "lake_thermal", "expected_year": 2022, "expected_hint": "Earlier ice loss accelerates lake warming"},
    {"key": "zhou2023controls", "doi": "10.1038/s41467-023-42262-x", "theme": "lake_thermal", "expected_year": 2023, "expected_hint": "Controls of thermal response of temperate lakes"},
    {"key": "mixing2026global", "doi": "10.1002/lno.70562", "theme": "lake_thermal", "expected_year": 2026, "expected_hint": "Mixing regimes of the world's lakes"},

    # --- Cluster C: Satellite Water Clarity, Optical Remote Sensing & Global Datasets (2022-2026, 13 papers) ---
    {"key": "zhang2025clarity", "doi": "10.1016/j.scib.2025.10.045", "theme": "remote_sensing_data", "expected_year": 2025, "expected_hint": "Spatiotemporal variations in global lake clarity climate landscape drivers"},
    {"key": "lehner2022lakeatlas", "doi": "10.1038/s41597-022-01425-z", "theme": "remote_sensing_data", "expected_year": 2022, "expected_hint": "Global hydro-environmental lake characteristics"},
    {"key": "lehmann2023gloria", "doi": "10.1038/s41597-023-01973-y", "theme": "remote_sensing_data", "expected_year": 2023, "expected_hint": "GLORIA globally representative hyperspectral"},
    {"key": "thrasher2022nex", "doi": "10.1038/s41597-022-01393-4", "theme": "remote_sensing_data", "expected_year": 2022, "expected_hint": "NASA Global Daily Downscaled Projections CMIP6"},
    {"key": "yang2022color", "doi": "10.1029/2022gl098925", "theme": "remote_sensing_data", "expected_year": 2022, "expected_hint": "The Color of Earth's Lakes"},
    {"key": "maciel2023transparency", "doi": "10.1016/j.rse.2023.113889", "theme": "remote_sensing_data", "expected_year": 2023, "expected_hint": "Towards global long-term water transparency products"},
    {"key": "he2022clarity", "doi": "10.1016/j.watres.2022.118241", "theme": "remote_sensing_data", "expected_year": 2022, "expected_hint": "Water clarity mapping of global lakes"},
    {"key": "zhang2022secchi", "doi": "10.1080/15481603.2022.2116102", "theme": "remote_sensing_data", "expected_year": 2022, "expected_hint": "Improving remote sensing estimation of Secchi disk depth"},
    {"key": "werther2022bayesian", "doi": "10.1016/j.rse.2022.113295", "theme": "remote_sensing_data", "expected_year": 2022, "expected_hint": "Bayesian approach for remote sensing of chlorophyll-a"},
    {"key": "oshea2023hyperspectral", "doi": "10.1016/j.rse.2023.113706", "theme": "remote_sensing_data", "expected_year": 2023, "expected_hint": "hyperspectral inversion framework"},
    {"key": "bai2026pace", "doi": "10.1016/j.rse.2026.115327", "theme": "remote_sensing_data", "expected_year": 2026, "expected_hint": "Hyperspectral retrieval of phytoplankton absorption PACE"},
    {"key": "cao2023viirs", "doi": "10.1016/j.rse.2023.113953", "theme": "remote_sensing_data", "expected_year": 2023, "expected_hint": "chlorophyll-a data record in lakes across China from VIIRS"},
    {"key": "yao2023storage", "doi": "10.1126/science.abo2812", "theme": "remote_sensing_data", "expected_year": 2023, "expected_hint": "Satellites reveal widespread decline in global lake water storage"},

    # --- Cluster D: Algal Blooms, Eutrophication & Sediment-Algal Coupling (2022-2026, 10 papers) ---
    {"key": "xue2026algal", "doi": "10.1038/s43247-026-03446-7", "theme": "algal_eutrophication", "expected_year": 2026, "expected_hint": "Anthropogenic and climatic factors regulate algal bloom intensity timing global lakes"},
    {"key": "hou2022global", "doi": "10.1038/s41561-021-00887-x", "theme": "algal_eutrophication", "expected_year": 2022, "expected_hint": "Global mapping reveals increase in lacustrine algal blooms"},
    {"key": "fang2022divergent", "doi": "10.1111/gcb.16077", "theme": "algal_eutrophication", "expected_year": 2022, "expected_hint": "Global divergent trends of algal blooms detected by satellite"},
    {"key": "gilarranz2022regime", "doi": "10.1073/pnas.2116413119", "theme": "algal_eutrophication", "expected_year": 2022, "expected_hint": "Regime shifts, trends, and variability of lake productivity"},
    {"key": "merz2023disruption", "doi": "10.1038/s41558-023-01615-6", "theme": "algal_eutrophication", "expected_year": 2023, "expected_hint": "Disruption of ecological networks in lakes"},
    {"key": "merder2023microcystin", "doi": "10.1038/s44221-023-00138-w", "theme": "algal_eutrophication", "expected_year": 2023, "expected_hint": "Geographic redistribution of microcystin hotspots"},
    {"key": "shi2023rainstorm", "doi": "10.1016/j.jhydrol.2023.129711", "theme": "algal_eutrophication", "expected_year": 2023, "expected_hint": "Rainstorm events trigger algal blooms in a large oligotrophic reservoir"},
    {"key": "kong2023synergistic", "doi": "10.1021/acs.est.2c07181", "theme": "algal_eutrophication", "expected_year": 2023, "expected_hint": "Synergistic effects of warming and internal nutrient loading"},
    {"key": "vanwijk2023critical", "doi": "10.1016/j.watres.2023.119950", "theme": "algal_eutrophication", "expected_year": 2023, "expected_hint": "Regime shifts in shallow lakes explained by critical turbidity"},
    {"key": "wang2025globalbloom", "doi": "10.1093/nsr/nwaf011", "theme": "algal_eutrophication", "expected_year": 2025, "expected_hint": "Global elevation of algal bloom frequency in large lakes"},

    # --- Cluster E: Watershed Buffers, Non-Point Nutrients, Reservoirs & Mitigation (2022-2026, 10 papers) ---
    {"key": "basu2022nitrogen", "doi": "10.1038/s41561-021-00889-9", "theme": "watershed_resilience", "expected_year": 2022, "expected_hint": "Managing nitrogen legacies to accelerate water quality improvement"},
    {"key": "schulte2022planetary", "doi": "10.1038/s41586-022-05158-2", "theme": "watershed_resilience", "expected_year": 2022, "expected_hint": "From planetary to regional boundaries for agricultural nitrogen pollution"},
    {"key": "leibowitz2023wetlands", "doi": "10.1038/s44221-023-00057-w", "theme": "watershed_resilience", "expected_year": 2023, "expected_hint": "National hydrologic connectivity classification links wetlands with stream water quality"},
    {"key": "kong2022deforestation", "doi": "10.1016/j.watres.2022.118721", "theme": "watershed_resilience", "expected_year": 2022, "expected_hint": "Reservoir water quality deterioration due to deforestation"},
    {"key": "xu2022riparian", "doi": "10.1016/j.watres.2022.119280", "theme": "watershed_resilience", "expected_year": 2022, "expected_hint": "Managing landscape patterns at the riparian zone and sub-basin scale"},
    {"key": "montefiore2024downstream", "doi": "10.1029/2023wr035590", "theme": "watershed_resilience", "expected_year": 2024, "expected_hint": "Downstream nutrient concentrations depend on watershed inputs"},
    {"key": "han2024resilience", "doi": "10.1029/2024gl109298", "theme": "watershed_resilience", "expected_year": 2024, "expected_hint": "Human impacts dominate global loss of lake ecosystem resilience"},
    {"key": "zhang2023sediment", "doi": "10.1126/sciadv.adi5019", "theme": "watershed_resilience", "expected_year": 2023, "expected_hint": "Shifted sediment-transport regimes by climate change"},
    {"key": "tigli2024future", "doi": "10.1016/j.watres.2024.122533", "theme": "watershed_resilience", "expected_year": 2024, "expected_hint": "The future of algal blooms in lakes globally is in our hands"},
    {"key": "zhang2025china", "doi": "10.1016/j.watres.2025.123307", "theme": "watershed_resilience", "expected_year": 2025, "expected_hint": "Climate change promotes harmful algal blooms in China's lakes and reservoirs"},
]

PROTECTED_TERMS = [
    "Yangtze River Valley", "Northern Hemisphere", "NEX-GDDP-CMIP6",
    "PACE-OCI", "ERA5-Land", "HydroLAKES", "LakeATLAS", "AquaSat",
    "Köppen–Geiger", "Köppen-Geiger", "GLORIA", "MODIS", "CMIP6",
    "Landsat", "Sentinel", "VIIRS", "NASA", "PACE", "SWOT", "Secchi",
    "Amazon", "China", "India", "Europe", "Arctic", "Earth's", "Earth",
    "Bayesian", "Köppen", "Geiger", "3D", "OLI", "OCI", "Variational Autoencoder",
]


def clean_text_for_bibtex(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = re.sub(r"<\s*(?:i|em)\s*>(.*?)<\s*/\s*(?:i|em)\s*>", r"\\textit{\1}", txt, flags=re.I | re.S)
    txt = re.sub(r"<\s*sub\s*>(.*?)<\s*/\s*sub\s*>", r"$_{\1}$", txt, flags=re.I | re.S)
    txt = re.sub(r"<\s*sup\s*>(.*?)<\s*/\s*sup\s*>", r"$^{\1}$", txt, flags=re.I | re.S)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    txt = txt.replace("\u2010", "-").replace("\u2011", "-").replace("\u00a0", " ")
    txt = txt.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    txt = re.sub(r"[\x00-\x1f\ufffd]", "", txt)
    txt = re.sub(r"(?<!\\)&", r"\\&", txt)
    txt = re.sub(r"(?<!\\)%", r"\\%", txt)
    txt = re.sub(r"(?<!\\)#", r"\\#", txt)
    return txt


def protect_title_caps(title: str) -> str:
    """Wrap acronyms and proper nouns in braces without double-wrapping."""
    out = title
    # Process longest terms first so PACE-OCI is wrapped whole before PACE or OCI
    for term in sorted(PROTECTED_TERMS, key=len, reverse=True):
        # Avoid replacing inside an already-braced segment
        parts = re.split(r"(\{[^{}]*\})", out)
        pattern = re.compile(r"\b" + re.escape(term) + r"\b")
        for idx in range(0, len(parts), 2):
            parts[idx] = pattern.sub("{" + term + "}", parts[idx])
        out = "".join(parts)
    return out


def format_authors(author_list: list[dict[str, Any]]) -> str:
    parts = []
    for a in author_list:
        fam = clean_text_for_bibtex(a.get("family", ""))
        giv = clean_text_for_bibtex(a.get("given", ""))
        if fam and giv:
            parts.append(f"{fam}, {giv}")
        elif fam:
            parts.append(f"{{{fam}}}")
        elif a.get("name"):
            parts.append(f"{{{clean_text_for_bibtex(a['name'])}}}")
    return " and ".join(parts)


def extract_year(msg: dict[str, Any]) -> int:
    for field in ("published-print", "published-online", "issued", "created"):
        obj = msg.get(field)
        if obj and "date-parts" in obj and obj["date-parts"] and obj["date-parts"][0]:
            yr = obj["date-parts"][0][0]
            if isinstance(yr, int) and 1900 <= yr <= 2027:
                return yr
    raise ValueError(f"Unable to extract publication year for DOI {msg.get('DOI')}")


def fetch_with_retry(url: str, params: dict[str, str] | None = None, retries: int = 3) -> requests.Response:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return r
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(1.5 * (2 ** attempt))
                continue
            return r
        except Exception as exc:
            last_err = exc
            time.sleep(1.5 * (2 ** attempt))
    if last_err:
        raise last_err
    raise RuntimeError(f"Failed to fetch {url}")


def verify_single_work(spec: dict[str, Any]) -> dict[str, Any]:
    doi = spec["doi"].strip()
    r_cr = fetch_with_retry(f"https://api.crossref.org/works/{doi}", params={"mailto": MAILTO})
    if r_cr.status_code != 200:
        raise RuntimeError(f"Crossref HTTP {r_cr.status_code} for {doi} ({spec['key']})")

    msg = r_cr.json()["message"]
    cr_title = clean_text_for_bibtex((msg.get("title") or [""])[0])
    cr_journal = clean_text_for_bibtex((msg.get("container-title") or [""])[0])
    cr_year = extract_year(msg)
    cr_vol = str(msg.get("volume", "")).strip()
    cr_issue = str(msg.get("issue", "")).strip()
    cr_pages = str(msg.get("page") or msg.get("article-number") or "").strip()
    cr_authors = format_authors(msg.get("author") or [])
    cr_doi = str(msg.get("DOI") or doi).strip()

    oa_status = None
    oa_cites = None
    oa_title = ""
    try:
        r_oa = fetch_with_retry(f"https://api.openalex.org/works/https://doi.org/{cr_doi}", params={"mailto": MAILTO}, retries=2)
        oa_status = r_oa.status_code
        if oa_status == 200:
            oa_json = r_oa.json()
            oa_cites = oa_json.get("cited_by_count")
            oa_title = clean_text_for_bibtex(oa_json.get("title") or "")
    except Exception:
        oa_status = -1

    title_sim = SequenceMatcher(None, cr_title.lower(), oa_title.lower()).ratio() if oa_title else 1.0
    hint_tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", spec["expected_hint"]) if len(t) >= 3]
    cr_lower = cr_title.lower()
    hint_hit = sum(1 for t in hint_tokens if t in cr_lower) / max(len(hint_tokens), 1)
    year_ok = abs(cr_year - spec["expected_year"]) <= 1
    match_score = round(0.55 * title_sim + 0.35 * min(1.0, hint_hit / 0.5) + (0.10 if year_ok else 0.0), 4)

    return {
        "key": spec["key"],
        "theme": spec["theme"],
        "doi": cr_doi,
        "crossref_http_status": r_cr.status_code,
        "openalex_http_status": oa_status,
        "openalex_cited_by_count": oa_cites,
        "match_score": match_score,
        "year": cr_year,
        "is_recent_2022_2026": 2022 <= cr_year <= 2026,
        "authors": cr_authors,
        "title": cr_title,
        "title_protected": protect_title_caps(cr_title),
        "journal": cr_journal,
        "volume": cr_vol,
        "number": cr_issue,
        "pages": cr_pages,
    }


def render_bibtex_entry(rec: dict[str, Any]) -> str:
    lines = [
        f"@article{{{rec['key']},",
        f"  author  = {{{rec['authors']}}},",
        f"  title   = {{{rec['title_protected']}}},",
        f"  journal = {{{rec['journal']}}},",
        f"  year    = {{{rec['year']}}},",
    ]
    if rec["volume"]:
        lines.append(f"  volume  = {{{rec['volume']}}},")
    if rec["number"]:
        lines.append(f"  number  = {{{rec['number']}}},")
    if rec["pages"]:
        lines.append(f"  pages   = {{{rec['pages']}}},")
    lines.append(f"  doi     = {{{rec['doi']}}}")
    lines.append("}")
    return "\n".join(lines)


def build_verified_bib() -> dict[str, Any]:
    t0 = time.time()
    print(f"[R2.1 / Bib] Verifying {len(CURATED_WORKS)} peer-reviewed works via Crossref + OpenAlex APIs...", flush=True)
    keys = [w["key"] for w in CURATED_WORKS]
    dois = [w["doi"].lower() for w in CURATED_WORKS]
    assert len(keys) == len(set(keys)), "Duplicate BibTeX keys!"
    assert len(dois) == len(set(dois)), "Duplicate DOIs!"

    verified: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(verify_single_work, spec): spec for spec in CURATED_WORKS}
        for fut in concurrent.futures.as_completed(futs):
            verified.append(fut.result())

    order_map = {w["key"]: idx for idx, w in enumerate(CURATED_WORKS)}
    verified.sort(key=lambda r: order_map[r["key"]])

    n_total = len(verified)
    n_http200 = sum(1 for r in verified if r["crossref_http_status"] == 200)
    n_recent = sum(1 for r in verified if r["is_recent_2022_2026"])
    recent_pct = 100.0 * n_recent / n_total
    min_match = min(r["match_score"] for r in verified)
    mean_match = sum(r["match_score"] for r in verified) / n_total

    assert n_http200 == n_total, f"Crossref HTTP 200 failed: {n_http200}/{n_total}"
    assert recent_pct > 82.0, f"2022-2026 recency {recent_pct:.2f}% <= 82.0%"
    assert min_match >= 0.70, f"Low match score: {min_match}"

    header = (
        "% ==========================================================================\n"
        "% AUTO-GENERATED & CROSSREF-VERIFIED BIBLIOGRAPHY (Stage R2 Module R2.1)\n"
        f"% Generated (UTC): {datetime.now(timezone.utc).isoformat()}\n"
        f"% Total verified entries: {n_total} | Crossref HTTP 200: {n_http200}/{n_total} (100.0%)\n"
        f"% 2022-2026 recency: {n_recent}/{n_total} ({recent_pct:.2f}%)\n"
        "% ==========================================================================\n\n"
    )
    BIB_OUT.write_text(header + "\n\n".join(render_bibtex_entry(r) for r in verified) + "\n", encoding="utf-8")

    year_counts: dict[str, int] = {}
    for r in verified:
        yk = str(r["year"])
        year_counts[yk] = year_counts.get(yk, 0) + 1

    audit_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "gates": {
            "all_crossref_http_200": True,
            "recent_2022_2026_gt_82pct": True,
            "all_passed": True,
        },
        "summary": {
            "total_references": n_total,
            "crossref_http_200_count": n_http200,
            "crossref_pass_rate_pct": 100.0,
            "recent_2022_2026_count": n_recent,
            "foundational_pre2022_count": n_total - n_recent,
            "recent_2022_2026_pct": round(recent_pct, 2),
            "mean_match_score": round(mean_match, 4),
            "min_match_score": round(min_match, 4),
            "year_distribution": dict(sorted(year_counts.items())),
        },
        "entries": [
            {
                "key": r["key"],
                "theme": r["theme"],
                "doi": r["doi"],
                "crossref_http_status": r["crossref_http_status"],
                "openalex_http_status": r["openalex_http_status"],
                "openalex_cited_by_count": r["openalex_cited_by_count"],
                "match_score": r["match_score"],
                "year": r["year"],
                "is_recent_2022_2026": r["is_recent_2022_2026"],
                "journal": r["journal"],
                "title": r["title"],
                "title_protected": r["title_protected"],
            }
            for r in verified
        ],
    }
    BIB_AUDIT_OUT.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [PASS] {n_http200}/{n_total} Crossref HTTP 200 | 2022-2026: {n_recent}/{n_total} ({recent_pct:.2f}%) | min_match={min_match:.4f}", flush=True)
    return audit_payload


# ---------------------------------------------------------------------------
# Exact Two-Stage Hurdle RMST-45 Per-Lake & Continental Calculator (for Fig 6)
# ---------------------------------------------------------------------------
_GL_NODES_UNIT, _GL_WEIGHTS_UNIT = np.polynomial.legendre.leggauss(32)
_GL_T = 22.5 * (_GL_NODES_UNIT + 1.0)
_GL_W = 22.5 * _GL_WEIGHTS_UNIT


def _weibull_rmst45(lam: np.ndarray, rho: float) -> np.ndarray:
    rmst = np.zeros_like(lam, dtype=np.float64)
    inv_lam = 1.0 / np.maximum(lam, 1e-6)
    for t_k, w_k in zip(_GL_T, _GL_W):
        u = np.power(t_k * inv_lam, rho)
        rmst += w_k * np.exp(-np.minimum(u, 700.0))
    return rmst


def compute_hurdle_per_lake_and_continent(r1: dict[str, Any]) -> dict[str, Any]:
    """
    Compute exact per-lake and continental Two-Stage Hurdle RMST-45 event-integrated
    burdens and offsets using the exact fitted Stage-1 Logit & Stage-2 Weibull AFT
    coefficients from Stage R1.5 and real Stage 4 CMIP6 ensemble metrics.
    """
    print("[R2.1 / Hurdle] Computing per-lake & continental Two-Stage Hurdle RMST-45 offsets...", flush=True)
    sys.path.insert(0, str(ROOT / "src"))
    import stage4_cmip6_proj as s4

    TW_STAR = 14.749
    m5 = r1["module_r1_5_hurdle_aft_and_cmip6"]
    s1_p = m5["part1_two_stage_hurdle_aft"]["stage1_shock_incidence_logit_clustered"]["params"]
    s2_p = m5["part1_two_stage_hurdle_aft"]["stage2_conditional_aft_lake_boot"]

    ens = pl.read_parquet(DATA_PROC / "stage4_cmip6_ensemble_metrics.parquet")
    lakes = (
        ens.filter((pl.col("period_key") == "historical") & (pl.col("model") == ens["model"][0]))
        .sort("Hylak_id")
    )
    rest = s4.build_bounded_restoration_states(lakes)
    is_target = rest["is_target"]
    assert int(is_target.sum()) == 1698, f"Expected 1698 target lakes, got {int(is_target.sum())}"

    b1 = {k: float(v["coef"]) for k, v in s1_p.items()}
    b2 = {k: float(v["coef"]) for k, v in s2_p.items() if isinstance(v, dict) and "coef" in v}
    rho_val = float(np.exp(float(s2_p["rho_intercept"])))

    # Compute exact sample means of nuisance covariates from Panel A enriched
    pa = pl.read_parquet(OUT_R1 / "cache" / "r1_panel_a_enriched.parquet")
    nuis1 = (
        b1.get("log_p3d", 0.0) * float(np.log1p(pa["p3d_mm"].to_numpy()).mean())
        + b1.get("log_p_ante14", 0.0) * float(np.log1p(pa["p_ante14_mm"].fill_null(0.0).to_numpy()).mean())
    )
    nuis2 = (
        b2.get("log_p3d", 0.0) * float(np.log1p(pa["p3d_mm"].to_numpy()).mean())
        + b2.get("log_p_ante14", 0.0) * float(np.log1p(pa["p_ante14_mm"].fill_null(0.0).to_numpy()).mean())
    )

    n_lakes = lakes.height
    models_u = sorted(ens["model"].unique().to_list())
    n_models = len(models_u)
    is_res = lakes["is_reservoir"].to_numpy().astype(np.float64)
    log_depth = lakes["log_depth"].to_numpy().astype(np.float64)
    vol_km3 = lakes["Vol_total"].fill_null(0.0).to_numpy().astype(np.float64) / 1000.0
    cont_arr = lakes["Continent"].to_numpy()

    def eval_state(tw_mat: np.ndarray, f_st: np.ndarray, f_cf: np.ndarray, act_d: np.ndarray, veg_arr: np.ndarray, cu_arr: np.ndarray):
        tw_c = tw_mat - TW_STAR
        veg = veg_arr[None, :]
        cu = cu_arr[None, :]
        res = is_res[None, :]
        ld = log_depth[None, :]

        eta_iso = (
            b1["Intercept"] + nuis1
            + b1["twarm_c"] * tw_c + b1["ws_nat_veg_frac"] * veg
            + b1["ws_crop_urb"] * cu + b1["is_reservoir"] * res + b1["log_depth"] * ld
        )
        eta_add = b1["compound"] + b1["cmp_x_twarm"] * tw_c + b1["cmp_x_cropurb"] * cu
        p_iso = 1.0 / (1.0 + np.exp(-np.clip(eta_iso, -20.0, 20.0)))
        p_cmp = 1.0 / (1.0 + np.exp(-np.clip(eta_iso + eta_add, -20.0, 20.0)))

        lin_iso = (
            b2["Intercept"] + nuis2
            + b2["twarm_c"] * tw_c + b2["ws_nat_veg_frac"] * veg
            + b2["ws_crop_urb"] * cu + b2["is_reservoir"] * res + b2["log_depth"] * ld
        )
        lin_add = b2["compound"] + b2["cmp_x_twarm"] * tw_c + b2["cmp_x_cropurb"] * cu
        lam_iso = np.exp(np.clip(lin_iso, -3.0, 6.0))
        lam_cmp = np.exp(np.clip(lin_iso + lin_add, -3.0, 6.0))
        r_iso = _weibull_rmst45(lam_iso, rho_val)
        r_cmp = _weibull_rmst45(lam_cmp, rho_val)

        e_iso = p_iso * r_iso
        e_cmp = p_cmp * r_cmp
        f_iso = np.maximum(f_st - f_cf, 0.0)
        b_all = f_iso * e_iso + f_cf * e_cmp
        b_ex = f_cf * np.maximum(0.0, e_cmp - e_iso)
        w_dec = np.maximum(act_d * 10.0, 300.0)
        b_cap = w_dec * (1.0 - np.exp(-np.maximum(b_all, 0.0) / w_dec))
        return b_all, b_ex, b_cap

    mats: dict[str, dict[str, np.ndarray]] = {}
    for pk in ["historical", "ssp245_mid", "ssp245_end", "ssp585_mid", "ssp585_end"]:
        sub = ens.filter(pl.col("period_key") == pk).sort(["model", "Hylak_id"])
        mats[pk] = {
            c: sub[c].to_numpy().reshape(n_models, n_lakes).astype(np.float64)
            for c in ["t_warm_proj_c", "f_storm_dec", "f_cmp_fix_dec", "act_days_yr"]
        }

    veg0, cu0 = rest["BAU"]["veg"], rest["BAU"]["cu"]
    veg1, cu1 = rest["R1"]["veg"], rest["R1"]["cu"]
    veg2, cu2 = rest["R2"]["veg"], rest["R2"]["cu"]

    b_hist_all, b_hist_ex, b_hist_cap = eval_state(mats["historical"]["t_warm_proj_c"], mats["historical"]["f_storm_dec"], mats["historical"]["f_cmp_fix_dec"], mats["historical"]["act_days_yr"], veg0, cu0)
    b_245_all, b_245_ex, b_245_cap = eval_state(mats["ssp245_end"]["t_warm_proj_c"], mats["ssp245_end"]["f_storm_dec"], mats["ssp245_end"]["f_cmp_fix_dec"], mats["ssp245_end"]["act_days_yr"], veg0, cu0)
    b_245_r2_all, b_245_r2_ex, _ = eval_state(mats["ssp245_end"]["t_warm_proj_c"], mats["ssp245_end"]["f_storm_dec"], mats["ssp245_end"]["f_cmp_fix_dec"], mats["ssp245_end"]["act_days_yr"], veg2, cu2)
    b_585_all, b_585_ex, b_585_cap = eval_state(mats["ssp585_end"]["t_warm_proj_c"], mats["ssp585_end"]["f_storm_dec"], mats["ssp585_end"]["f_cmp_fix_dec"], mats["ssp585_end"]["act_days_yr"], veg0, cu0)
    b_585_r1_all, _, _ = eval_state(mats["ssp585_end"]["t_warm_proj_c"], mats["ssp585_end"]["f_storm_dec"], mats["ssp585_end"]["f_cmp_fix_dec"], mats["ssp585_end"]["act_days_yr"], veg1, cu1)
    b_585_r2_all, b_585_r2_ex, _ = eval_state(mats["ssp585_end"]["t_warm_proj_c"], mats["ssp585_end"]["f_storm_dec"], mats["ssp585_end"]["f_cmp_fix_dec"], mats["ssp585_end"]["act_days_yr"], veg2, cu2)

    lake_df = lakes.select([
        "Hylak_id", "Continent", "Lake_area", "Vol_total", "Depth_avg", "core_lon", "core_lat",
        "t_warmest_mo_c", "ws_nat_veg_frac", "ws_crop_urb", "is_reservoir",
    ]).to_pandas()
    lake_df["is_target"] = is_target
    lake_df["dveg_r1_pp"] = (veg1 - veg0) * 100.0
    lake_df["dveg_r2_pp"] = (veg2 - veg0) * 100.0
    lake_df["hurdle_all_hist"] = np.median(b_hist_all, axis=0)
    lake_df["hurdle_all_245_end"] = np.median(b_245_all, axis=0)
    lake_df["hurdle_all_585_end"] = np.median(b_585_all, axis=0)
    lake_df["hurdle_all_245_r2"] = np.median(b_245_r2_all, axis=0)
    lake_df["hurdle_all_585_r1"] = np.median(b_585_r1_all, axis=0)
    lake_df["hurdle_all_585_r2"] = np.median(b_585_r2_all, axis=0)
    lake_df["avoided_all_comb_245_r2"] = np.median(b_585_all - b_245_r2_all, axis=0)
    lake_df["avoided_all_r1_585"] = np.median(b_585_all - b_585_r1_all, axis=0)
    lake_df["avoided_all_r2_585"] = np.median(b_585_all - b_585_r2_all, axis=0)
    lake_df["avoided_all_mit_only"] = np.median(b_585_all - b_245_all, axis=0)
    lake_df["inc_585_all"] = np.median(b_585_all - b_hist_all, axis=0)
    lake_df["hurdle_ex_hist"] = np.median(b_hist_ex, axis=0)
    lake_df["hurdle_ex_585_end"] = np.median(b_585_ex, axis=0)
    lake_df["avoided_ex_comb_245_r2"] = np.median(b_585_ex - b_245_r2_ex, axis=0)
    lake_df.to_parquet(DATA_PROC / "stage_r2_hurdle_lakes.parquet", index=False)

    # Check global Target_Disturbed consistency against R1.5
    inc_g = (b_585_all[:, is_target] - b_hist_all[:, is_target]).sum(axis=1)
    mit_g = 100.0 * (b_585_all[:, is_target] - b_245_all[:, is_target]).sum(axis=1) / inc_g
    r2_g = 100.0 * (b_585_all[:, is_target] - b_585_r2_all[:, is_target]).sum(axis=1) / inc_g
    comb_g = 100.0 * (b_585_all[:, is_target] - b_245_r2_all[:, is_target]).sum(axis=1) / inc_g
    print(f"    Global Target_Disturbed check (10-GCM med): Mit={np.median(mit_g):.1f}%, R2={np.median(r2_g):.1f}%, Comb={np.median(comb_g):.1f}%", flush=True)

    cont_stats: dict[str, Any] = {}
    for cont in ["Asia", "Europe", "North America", "South America", "Africa", "Oceania"]:
        mask = is_target & (cont_arr == cont)
        n_c = int(mask.sum())
        vol_c = float(vol_km3[mask].sum())
        inc_c = (b_585_all[:, mask] - b_hist_all[:, mask]).sum(axis=1)
        valid_m = inc_c > 1e-6
        mit_c = 100.0 * (b_585_all[valid_m][:, mask] - b_245_all[valid_m][:, mask]).sum(axis=1) / inc_c[valid_m]
        r2_c = 100.0 * (b_585_all[valid_m][:, mask] - b_585_r2_all[valid_m][:, mask]).sum(axis=1) / inc_c[valid_m]
        comb_c = 100.0 * (b_585_all[valid_m][:, mask] - b_245_r2_all[valid_m][:, mask]).sum(axis=1) / inc_c[valid_m]
        cont_stats[cont] = {
            "n_target_lakes": n_c,
            "total_vol_km3": round(vol_c, 1),
            "mit_alone_pct_med": round(float(np.median(mit_c)), 1),
            "r2_alone_pct_med": round(float(np.median(r2_c)), 1),
            "combined_pct_med": round(float(np.median(comb_c)), 1),
            "combined_p10_p90": [round(float(np.percentile(comb_c, 10)), 1), round(float(np.percentile(comb_c, 90)), 1)],
        }
        print(f"    {cont:14s} (n={n_c:3d}): Mit={cont_stats[cont]['mit_alone_pct_med']:5.1f}%, R2={cont_stats[cont]['r2_alone_pct_med']:5.1f}%, Comb={cont_stats[cont]['combined_pct_med']:5.1f}%", flush=True)

    return cont_stats


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------
def fmt_int(v: float | int) -> str:
    return f"{int(round(v)):,}"


def fmt_dec(v: float, nd: int = 2, signed: bool = False) -> str:
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def fmt_p_latex(p: float) -> str:
    if p == 0.0 or p < 1e-16:
        return r"< 10^{-16}"
    if p < 0.001:
        exp = int(math.floor(math.log10(p)))
        mant = p / (10.0 ** exp)
        if mant >= 9.95:
            mant = 1.0
            exp += 1
        return rf"{mant:.2f} \times 10^{{{exp}}}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.3f}"


def parse_existing_macros(path: Path) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", ln.strip())
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def export_merged_stats_and_macros(bib_audit: dict[str, Any], cont_hurdle: dict[str, Any]) -> None:
    ss = json.loads(STATS_SUMMARY_PATH.read_text(encoding="utf-8"))
    r1 = json.loads(R1_STATS_PATH.read_text(encoding="utf-8"))

    # Merge into stats_summary.json
    ss["stage_r2_updated_utc"] = datetime.now(timezone.utc).isoformat()
    ss["stage_r1_rectification"] = r1
    ss["stage_r2_hurdle_continental"] = cont_hurdle
    ss["stage_r2_bib_summary"] = bib_audit["summary"]
    STATS_SUMMARY_PATH.write_text(json.dumps(ss, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [OUT] Updated {STATS_SUMMARY_PATH}", flush=True)

    # Start from existing verified macros so nothing breaks, then update & append Stage R1/R2 macros
    existing = dict(parse_existing_macros(MACROS_OUT))

    m1 = r1["module_r1_1_lineage_and_null_attribution"]
    m2 = r1["module_r1_2_thermal_dynamics_and_lswt"]
    m3 = r1["module_r1_3_causal_identification"]
    m4 = r1["module_r1_4_remote_sensing_and_biochemistry"]
    m5 = r1["module_r1_5_hurdle_aft_and_cmip6"]

    lin = m1["lineage_summary"]
    null_s2 = m1["historical_compound_null_attribution"]["stage2_optical_matched_p90"]
    null_era = m1["historical_compound_null_attribution"]["full_era5_meteorological_p90"]

    p2_1 = m2["part1_model_structure_and_spatial_inference"]
    p2_2 = m2["part2_gee_lswt_physical_anchoring"]
    p2_3 = m2["part3_within_lake_warm_vs_cool_summer"]

    p3_1 = m3["part1_nearyear_and_detrending"]
    p3_2 = m3["part2_drought_and_additive_interaction"]
    p3_3 = m3["part3_storm_truncation_and_obs_reuse"]
    p3_4 = m3["part4_psm_h2_fdr"]

    p4_1 = m4["part1_rs_anomaly_error_and_gloria"]
    p4_2 = m4["part2_colocated_biochem_mechanism"]

    p5_1 = m5["part1_two_stage_hurdle_aft"]
    p5_2 = m5["part2_cmip6_burden_uncertainty_and_synergy"]

    # Updates to existing macros for strict Stage R1 reconciliation
    updates: dict[str, str] = {
        "nEraFiveRows": fmt_int(lin["discrepancy_1_era5_3570_vs_3559"]["expected_3559_x_8401"]),  # 29,899,159
        "nEraFiveCompleteLakes": fmt_int(lin["discrepancy_1_era5_3570_vs_3559"]["era5_parquet_lakes"]),  # 3,570
        "nEraFiveAllCompleteRows": fmt_int(lin["discrepancy_1_era5_3570_vs_3559"]["era5_parquet_rows"]),  # 29,991,570
        "nModisZeroDroppedLakes": fmt_int(lin["discrepancy_1_era5_3570_vs_3559"]["difference_lakes"]),  # 11
        "nCandidateEventObs": fmt_int(lin["discrepancy_2_straddling_16_28_vs_16_79"]["candidate_event_obs_in_m16_p45_all_p90_events"]),
        "nCleanPninetyObs": fmt_int(lin["discrepancy_2_straddling_16_28_vs_16_79"]["clean_obs_retained_274559_p90_events"]),
        "nBaselinePninetyEvents": fmt_int(lin["global_pipeline_funnel"][8]["n_rows_or_events"]),
        "nSupplementaryFigures": "18",
        "nSupplementaryTables": "10",
        "nVerifiedRefs": fmt_int(bib_audit["summary"]["total_references"]),
        "pctRecentRefs": fmt_dec(bib_audit["summary"]["recent_2022_2026_pct"], 1),

        # Module R1.1 Null Attribution
        "nullWarmingContribPct": fmt_dec(null_s2["null_a_circular_shift_marginal_preserving"]["marginal_warming_contribution_pct"], 1),
        "nullWarmingContribExactPct": fmt_dec(null_s2["null_a_circular_shift_marginal_preserving"]["marginal_warming_contribution_pct"], 2),
        "nullCircTrendPpDec": fmt_dec(null_s2["null_a_circular_shift_marginal_preserving"]["null_trend_mean_pp_per_decade"], 2, signed=True),
        "nullResidualCouplingPpDec": fmt_dec(null_s2["null_a_circular_shift_marginal_preserving"]["residual_coupling_trend_pp_per_decade"], 2, signed=True),
        "nullResidualCouplingP": fmt_p_latex(null_s2["null_a_circular_shift_marginal_preserving"]["perm_p_two_sided_coupling"]),
        "nullDoyWarmingContribPct": fmt_dec(null_s2["null_b_seasonal_doy_marginal_preserving"]["marginal_warming_contribution_pct"], 1),
        "detrendTmaxTrendPpDec": fmt_dec(null_s2["detrended_tmax_baseline"]["ols_slope_pp_per_decade"], 2, signed=True),
        "detrendTmaxTrendP": fmt_p_latex(null_s2["detrended_tmax_baseline"]["ols_p"]),
        "movingBaselineTrendPpDec": fmt_dec(null_s2["moving_9yr_baseline"]["ols_slope_pp_per_decade"], 2, signed=True),
        "movingBaselineTrendP": fmt_p_latex(null_s2["moving_9yr_baseline"]["ols_p"]),
        "nullFullEraWarmingContribPct": fmt_dec(null_era["null_a_circular_shift_marginal_preserving"]["marginal_warming_contribution_pct"], 1),
        "fullEraTrendPpDec": fmt_dec(null_era["observed_fixed_baseline"]["ols_slope_pp_per_decade"], 2, signed=True),

        # Module R1.2 Davies, Spatial Block CI, Two-Way CGM, GEE MOD11A2 LSWT, Within-Lake
        "daviesSupT": fmt_dec(p2_1["davies_breakpoint_test"]["sup_abs_t"], 2),
        "daviesPsiC": fmt_dec(p2_1["davies_breakpoint_test"]["psi_at_sup_t_c"], 2),
        "daviesP": fmt_dec(p2_1["davies_breakpoint_test"]["davies_upper_bound_p"], 3),
        "slopeTwarmCellFiveSe": fmt_dec(p2_1["clustered_se_and_twoway_cgm"]["Spatial_5deg_Clustered"]["slope_se"], 5),
        "slopeTwarmCellFiveP": fmt_p_latex(p2_1["clustered_se_and_twoway_cgm"]["Spatial_5deg_Clustered"]["slope_p"]),
        "slopeTwarmCellFiveCiLo": fmt_dec(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["linear_slope_boot_ci95"][0], 5, signed=True),
        "slopeTwarmCellFiveCiHi": fmt_dec(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["linear_slope_boot_ci95"][1], 5, signed=True),
        "slopeTwarmTwoWayCgmP": fmt_p_latex(p2_1["clustered_se_and_twoway_cgm"]["TwoWay_Lake_Year_CGM"]["slope_p"]),
        "slopeTwarmTwoWayCellFiveYearP": fmt_p_latex(p2_1["clustered_se_and_twoway_cgm"]["TwoWay_Spatial5deg_Year_CGM"]["slope_p"]),
        "slopeTwarmHybasP": fmt_p_latex(p2_1["clustered_se_and_twoway_cgm"]["HydroBASINS_L4_Clustered"]["slope_p"]),
        "nSpatialFiveDegBlocks": fmt_int(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["n_blocks"]),
        "linearZeroCrossC": fmt_dec(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["linear_zc_hat_c"], 1),
        "linearZeroCrossExactC": fmt_dec(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["linear_zc_hat_c"], 2),
        "linearZeroCrossCellFiveLoC": fmt_dec(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["linear_zc_boot_ci95_c"][0], 1),
        "linearZeroCrossCellFiveHiC": fmt_dec(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["linear_zc_boot_ci95_c"][1], 1),
        "splineFourZeroCrossC": fmt_dec(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["spline_df4_zc_hat_c"], 1),
        "splineFourZeroCrossExactC": fmt_dec(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["spline_df4_zc_hat_c"], 2),
        "splineFourZeroCrossCellFiveLoC": fmt_dec(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["spline_df4_zc_boot_ci95_c"][0], 1),
        "splineFourZeroCrossCellFiveHiC": fmt_dec(p2_1["block_bootstraps_1000"]["Spatial_5deg_Block"]["spline_df4_zc_boot_ci95_c"][1], 1),

        # GEE MOD11A2 LSWT & ERA5-Land LMLT
        "lswtAirCorrR": fmt_dec(p2_2["lswt_climatology_correlations"]["air_vs_mod11a2_lswt_r"], 3),
        "lmltAirCorrR": fmt_dec(p2_2["lswt_climatology_correlations"]["air_vs_era5_lmlt_r"], 3),
        "lswtPreheatPairs": fmt_int(p2_2["pre_storm_14d_lswt_preheating"]["Global_All"]["n_pairs_with_both_pre_lswt"]),
        "lswtPreheatLakes": fmt_int(p2_2["pre_storm_14d_lswt_preheating"]["Global_All"]["n_lakes"]),
        "lswtPreheatGlobalC": fmt_dec(p2_2["pre_storm_14d_lswt_preheating"]["Global_All"]["twfe_diff_c"], 2, signed=True),
        "lswtPreheatGlobalCiLoC": fmt_dec(p2_2["pre_storm_14d_lswt_preheating"]["Global_All"]["twfe_ci95_c"][0], 2),
        "lswtPreheatGlobalCiHiC": fmt_dec(p2_2["pre_storm_14d_lswt_preheating"]["Global_All"]["twfe_ci95_c"][1], 2),
        "lswtPreheatGlobalP": fmt_p_latex(p2_2["pre_storm_14d_lswt_preheating"]["Global_All"]["twfe_p"]),
        "lswtPreheatWarmC": fmt_dec(p2_2["pre_storm_14d_lswt_preheating"]["Warm_Air_ge_14_75"]["twfe_diff_c"], 2, signed=True),
        "lswtPreheatWarmP": fmt_p_latex(p2_2["pre_storm_14d_lswt_preheating"]["Warm_Air_ge_14_75"]["twfe_p"]),
        "lswtPreheatColdC": fmt_dec(p2_2["pre_storm_14d_lswt_preheating"]["Cold_Air_lt_14_75"]["twfe_diff_c"], 2, signed=True),
        "lswtPreheatColdP": fmt_p_latex(p2_2["pre_storm_14d_lswt_preheating"]["Cold_Air_lt_14_75"]["twfe_p"]),
        "slopeModLswt": fmt_dec(p2_2["thermal_modulation_with_real_water_temp"]["MOD11A2_LSWT"]["slope_per_degC"], 5, signed=True),
        "slopeModLswtCellFiveP": fmt_p_latex(p2_2["thermal_modulation_with_real_water_temp"]["MOD11A2_LSWT"]["slope_p_cell5"]),
        "slopeModLswtCgmP": fmt_p_latex(p2_2["thermal_modulation_with_real_water_temp"]["MOD11A2_LSWT"]["slope_p_twoway_lake_year"]),
        "lswtModelLakes": fmt_int(p2_2["thermal_modulation_with_real_water_temp"]["MOD11A2_LSWT"]["n_lakes"]),
        "lswtModelPairs": fmt_int(p2_2["thermal_modulation_with_real_water_temp"]["MOD11A2_LSWT"]["n_pairs"]),
        "lswtLinearZeroCrossC": fmt_dec(p2_2["thermal_modulation_with_real_water_temp"]["MOD11A2_LSWT"]["linear_zero_crossing_c"], 1),
        "slopeEraLmlt": fmt_dec(p2_2["thermal_modulation_with_real_water_temp"]["ERA5_Land_LMLT"]["slope_per_degC"], 5, signed=True),
        "slopeEraLmltCellFiveP": fmt_p_latex(p2_2["thermal_modulation_with_real_water_temp"]["ERA5_Land_LMLT"]["slope_p_cell5"]),
        "lmltLinearZeroCrossC": fmt_dec(p2_2["thermal_modulation_with_real_water_temp"]["ERA5_Land_LMLT"]["linear_zero_crossing_c"], 1),

        # Within-lake temporal vs spatial
        "withinLakeTempSlope": fmt_dec(p2_3["panel_a_mundlak_within_vs_between_ws_mean_twfe_cell5"]["within_lake_temporal_slope_cmp_x_dT_ws"]["coef"], 5, signed=True),
        "withinLakeTempSlopeP": fmt_p_latex(p2_3["panel_a_mundlak_within_vs_between_ws_mean_twfe_cell5"]["within_lake_temporal_slope_cmp_x_dT_ws"]["p"]),
        "betweenLakeSpatialSlope": fmt_dec(p2_3["panel_a_mundlak_within_vs_between_ws_mean_twfe_cell5"]["between_lake_spatial_slope_cmp_x_Tclim_ws"]["coef"], 5, signed=True),
        "betweenLakeSpatialSlopeP": fmt_p_latex(p2_3["panel_a_mundlak_within_vs_between_ws_mean_twfe_cell5"]["between_lake_spatial_slope_cmp_x_Tclim_ws"]["p"]),
        "withinOverBetweenPct": fmt_int(100.0 * p2_3["panel_a_mundlak_within_vs_between_ws_mean_twfe_cell5"]["ratio_within_over_between"]),
        "withinLakePanelBSlope": fmt_dec(p2_3["panel_b_within_lake_fe_warm_vs_cool_summer"]["d_ws_yr_c_slope"]["coef"], 5, signed=True),
        "withinLakePanelBSlopeP": fmt_p_latex(p2_3["panel_b_within_lake_fe_warm_vs_cool_summer"]["d_ws_yr_c_slope"]["p"]),

        # Module R1.3 Causal identification: near-year, detrending, 2x2 drought, 4-state additive, truncation, PSM, H2, FDR
        "nearYearThreePowerPct": fmt_dec(100.0 * p3_1["near_year_distribution_and_power_audit"]["NearYear_le3"]["warm_abc_power_for_0327"], 1),
        "nearYearThreeMde": fmt_dec(p3_1["near_year_distribution_and_power_audit"]["NearYear_le3"]["warm_abc_mde_80pct"], 3),
        "nearYearThreeWarmAbcCoef": fmt_dec(p3_1["near_year_distribution_and_power_audit"]["NearYear_le3"]["warm_abc_twfe_coef"], 4, signed=True),
        "nearYearThreeWarmAbcP": fmt_p_latex(p3_1["near_year_distribution_and_power_audit"]["NearYear_le3"]["warm_abc_twfe_p"]),
        "nearYearThreeThermalSlope": fmt_dec(p3_1["near_year_distribution_and_power_audit"]["NearYear_le3"]["thermal_slope_twfe"], 5, signed=True),
        "nearYearThreeThermalSlopeP": fmt_p_latex(p3_1["near_year_distribution_and_power_audit"]["NearYear_le3"]["thermal_slope_twfe_p"]),
        "nearYearFiveWarmAbcCoef": fmt_dec(p3_1["near_year_distribution_and_power_audit"]["NearYear_le5"]["warm_abc_twfe_coef"], 4, signed=True),
        "nearYearFiveWarmAbcP": fmt_p_latex(p3_1["near_year_distribution_and_power_audit"]["NearYear_le5"]["warm_abc_twfe_p"]),
        "nearYearFivePairs": fmt_int(p3_1["near_year_distribution_and_power_audit"]["NearYear_le5"]["n_pairs"]),

        "detrendLinPanelBWarmAbc": fmt_dec(p3_1["per_lake_pre_detrended_regressions"]["PerLake_Linear_Detrended"]["panel_b_warm_abc"]["coef"], 4, signed=True),
        "detrendLinPanelBWarmAbcP": fmt_p_latex(p3_1["per_lake_pre_detrended_regressions"]["PerLake_Linear_Detrended"]["panel_b_warm_abc"]["p"]),
        "detrendLinPanelBSlope": fmt_dec(p3_1["per_lake_pre_detrended_regressions"]["PerLake_Linear_Detrended"]["panel_b_thermal_slope"]["coef"], 5, signed=True),
        "detrendLinPanelBSlopeP": fmt_p_latex(p3_1["per_lake_pre_detrended_regressions"]["PerLake_Linear_Detrended"]["panel_b_thermal_slope"]["p"]),
        "detrendSplPanelBWarmAbc": fmt_dec(p3_1["per_lake_pre_detrended_regressions"]["PerLake_Spline3_Detrended"]["panel_b_warm_abc"]["coef"], 4, signed=True),
        "detrendSplPanelBWarmAbcP": fmt_p_latex(p3_1["per_lake_pre_detrended_regressions"]["PerLake_Spline3_Detrended"]["panel_b_warm_abc"]["p"]),
        "detrendSplPanelBSlope": fmt_dec(p3_1["per_lake_pre_detrended_regressions"]["PerLake_Spline3_Detrended"]["panel_b_thermal_slope"]["coef"], 5, signed=True),
        "detrendSplPanelBSlopeP": fmt_p_latex(p3_1["per_lake_pre_detrended_regressions"]["PerLake_Spline3_Detrended"]["panel_b_thermal_slope"]["p"]),
        "detrendLinPanelAWarmAbc": fmt_dec(p3_1["per_lake_pre_detrended_regressions"]["PerLake_Linear_Detrended"]["panel_a_warm_abc"]["coef"], 4, signed=True),
        "detrendLinPanelAWarmAbcP": fmt_p_latex(p3_1["per_lake_pre_detrended_regressions"]["PerLake_Linear_Detrended"]["panel_a_warm_abc"]["p"]),

        "twoByTwoHwWetCoef": fmt_dec(p3_2["four_quadrant_hw_x_drought"]["Warm_ABC_MedianSplit"]["B_HW_Wet_vs_A"]["coef"], 4, signed=True),
        "twoByTwoHwWetP": fmt_p_latex(p3_2["four_quadrant_hw_x_drought"]["Warm_ABC_MedianSplit"]["B_HW_Wet_vs_A"]["p"]),
        "twoByTwoNetHwDryCoef": fmt_dec(p3_2["four_quadrant_hw_x_drought"]["Warm_ABC_MedianSplit"]["Net_HW_within_Dry_D_minus_C"]["coef"], 4, signed=True),
        "twoByTwoNetHwDryP": fmt_p_latex(p3_2["four_quadrant_hw_x_drought"]["Warm_ABC_MedianSplit"]["Net_HW_within_Dry_D_minus_C"]["p"]),
        "twoByTwoInterP": fmt_p_latex(p3_2["four_quadrant_hw_x_drought"]["Warm_ABC_MedianSplit"]["HW_x_Dry_Interaction_DminusC_minus_BminusA"]["p"]),
        "moistureCaliperPairs": fmt_int(p3_2["strict_moisture_caliper_panel_b"]["caliper_le_10mm"]["n_pairs_all"]),
        "moistureCaliperSlope": fmt_dec(p3_2["strict_moisture_caliper_panel_b"]["caliper_le_10mm"]["thermal_slope"]["coef"], 5, signed=True),
        "moistureCaliperSlopeP": fmt_p_latex(p3_2["strict_moisture_caliper_panel_b"]["caliper_le_10mm"]["thermal_slope"]["p"]),
        "moistureCaliperWarmTstar": fmt_dec(p3_2["strict_moisture_caliper_panel_b"]["caliper_le_10mm"]["warm_tstar_effect"]["coef"], 4, signed=True),
        "moistureCaliperWarmTstarP": fmt_p_latex(p3_2["strict_moisture_caliper_panel_b"]["caliper_le_10mm"]["warm_tstar_effect"]["p"]),

        "fourStateWarmEvents": fmt_int(p3_2["additive_excess_interaction_hw_rain_neither"]["Warm_Tge14_75"]["n_total"]),
        "fourStateWarmHwBeta": fmt_dec(p3_2["additive_excess_interaction_hw_rain_neither"]["Warm_Tge14_75"]["beta_HW_isolated"]["coef"], 4, signed=True),
        "fourStateWarmHwP": fmt_p_latex(p3_2["additive_excess_interaction_hw_rain_neither"]["Warm_Tge14_75"]["beta_HW_isolated"]["p"]),
        "fourStateWarmRainBeta": fmt_dec(p3_2["additive_excess_interaction_hw_rain_neither"]["Warm_Tge14_75"]["beta_Rain_isolated"]["coef"], 4, signed=True),
        "fourStateWarmRainP": fmt_p_latex(p3_2["additive_excess_interaction_hw_rain_neither"]["Warm_Tge14_75"]["beta_Rain_isolated"]["p"]),
        "fourStateWarmInter": fmt_dec(p3_2["additive_excess_interaction_hw_rain_neither"]["Warm_Tge14_75"]["beta_Interaction_I_lake_cl"]["coef"], 4, signed=True),
        "fourStateWarmInterLakeP": fmt_p_latex(p3_2["additive_excess_interaction_hw_rain_neither"]["Warm_Tge14_75"]["beta_Interaction_I_lake_cl"]["p"]),
        "fourStateWarmInterCellFiveP": fmt_p_latex(p3_2["additive_excess_interaction_hw_rain_neither"]["Warm_Tge14_75"]["beta_Interaction_I_cell5_cl"]["p"]),
        "threeWayHwRainTempCoef": fmt_dec(p3_2["three_way_hw_x_rain_x_twarm_cell5"]["hw_x_rain_x_tw"]["coef"], 5, signed=True),
        "threeWayHwRainTempP": fmt_p_latex(p3_2["three_way_hw_x_rain_x_twarm_cell5"]["hw_x_rain_x_tw"]["p"]),

        "obsReusePct": fmt_dec(p3_3["observation_reuse_audit"]["post_storm_1_45d"]["pct_unique_obs_reused_ge2"], 1),
        "truncDropPct": fmt_dec(p3_3["observation_reuse_audit"]["pct_post_obs_removed_by_truncation"], 1),
        "exclNoReusePanelBWarmAbc": fmt_dec(p3_3["contamination_control_comparison"]["3_Exclusive_NoObsReuse"]["panel_b_warm_abc"]["coef"], 4, signed=True),
        "exclNoReusePanelBWarmAbcP": fmt_p_latex(p3_3["contamination_control_comparison"]["3_Exclusive_NoObsReuse"]["panel_b_warm_abc"]["p"]),
        "exclNoReusePanelBSlope": fmt_dec(p3_3["contamination_control_comparison"]["3_Exclusive_NoObsReuse"]["panel_b_thermal_slope"]["coef"], 5, signed=True),
        "exclNoReusePanelBSlopeP": fmt_p_latex(p3_3["contamination_control_comparison"]["3_Exclusive_NoObsReuse"]["panel_b_thermal_slope"]["p"]),
        "truncNextStormPanelAWarmAbc": fmt_dec(p3_3["contamination_control_comparison"]["2_Truncated_At_Next_Storm"]["panel_a_warm_abc"]["coef"], 4, signed=True),
        "truncNextStormPanelAWarmAbcP": fmt_p_latex(p3_3["contamination_control_comparison"]["2_Truncated_At_Next_Storm"]["panel_a_warm_abc"]["p"]),
        "truncNextStormPanelBWarmAbc": fmt_dec(p3_3["contamination_control_comparison"]["2_Truncated_At_Next_Storm"]["panel_b_warm_abc"]["coef"], 4, signed=True),
        "truncNextStormPanelBWarmAbcP": fmt_p_latex(p3_3["contamination_control_comparison"]["2_Truncated_At_Next_Storm"]["panel_b_warm_abc"]["p"]),
        "truncNextStormPanelBSlope": fmt_dec(p3_3["contamination_control_comparison"]["2_Truncated_At_Next_Storm"]["panel_b_thermal_slope"]["coef"], 5, signed=True),
        "truncNextStormPanelBSlopeP": fmt_p_latex(p3_3["contamination_control_comparison"]["2_Truncated_At_Next_Storm"]["panel_b_thermal_slope"]["p"]),

        "psmMatchedLakePairs": fmt_int(p3_4["reservoir_psm_analysis"]["n_matched_lake_pairs_1to1"]),
        "psmMaxPostSmd": fmt_dec(max(abs(v) for v in p3_4["reservoir_psm_analysis"]["smd_after_psm"].values()), 3),
        "psmGlobalDiff": fmt_dec(p3_4["reservoir_psm_analysis"]["psm_global"]["interaction_diff_res_minus_nat"]["coef"], 4, signed=True),
        "psmGlobalDiffP": fmt_p_latex(p3_4["reservoir_psm_analysis"]["psm_global"]["interaction_diff_res_minus_nat"]["p"]),
        "psmWarmResTwfe": fmt_dec(p3_4["reservoir_psm_analysis"]["psm_warm_tge14_75"]["reservoir_twfe"]["coef"], 4, signed=True),
        "psmWarmNatTwfe": fmt_dec(p3_4["reservoir_psm_analysis"]["psm_warm_tge14_75"]["natural_twfe"]["coef"], 4, signed=True),
        "psmWarmDiff": fmt_dec(p3_4["reservoir_psm_analysis"]["psm_warm_tge14_75"]["interaction_diff_res_minus_nat"]["coef"], 4, signed=True),
        "psmWarmDiffP": fmt_p_latex(p3_4["reservoir_psm_analysis"]["psm_warm_tge14_75"]["interaction_diff_res_minus_nat"]["p"]),
        "hTwoBilinearP": fmt_p_latex(p3_4["h2_continuous_morphometric_surface"]["warm_regime"]["bilinear_interaction_term"]["p"]),
        "hTwoQuadWaldP": fmt_p_latex(p3_4["h2_continuous_morphometric_surface"]["warm_regime"]["joint_wald_3df_surface_vs_linear"]["p"]),
        "fdrRegimesSurvive": fmt_int(sum(1 for x in p3_4["bh_fdr_multiplicity_correction"]["family1_16_regime_strata"] if x["sig_fdr_05"])),
        "fdrRegimesTotal": fmt_int(len(p3_4["bh_fdr_multiplicity_correction"]["family1_16_regime_strata"])),
        "fdrModsSurvive": fmt_int(sum(1 for x in p3_4["bh_fdr_multiplicity_correction"]["family2_8_continuous_moderators"] if x["sig_fdr_05"])),
        "fdrModsTotal": fmt_int(len(p3_4["bh_fdr_multiplicity_correction"]["family2_8_continuous_moderators"])),
        "fdrHTwoCellsSurvive": fmt_int(sum(1 for x in p3_4["bh_fdr_multiplicity_correction"]["family3_9_h2_phase_space_cells"] if x["sig_fdr_05"])),
        "fdrHTwoCellsTotal": fmt_int(len(p3_4["bh_fdr_multiplicity_correction"]["family3_9_h2_phase_space_cells"])),

        # Module R1.4 Remote sensing error, fair GLORIA, co-located biochemistry
        "eventErrOverlapLakes": fmt_int(p4_1["same_storm_overlap_event_audit_147_lakes"]["n_overlap_lakes"]),
        "eventErrOverlapEvents": fmt_int(p4_1["same_storm_overlap_event_audit_147_lakes"]["n_overlap_events_both_lag"]),
        "eventErrRmse": fmt_dec(p4_1["same_storm_overlap_event_audit_147_lakes"]["lag_vis_vs_insitu_overall"]["rmse"], 3),
        "eventErrPearsonR": fmt_dec(p4_1["same_storm_overlap_event_audit_147_lakes"]["lag_vis_vs_insitu_overall"]["pearson_r"], 3),
        "eventErrDiffBias": fmt_dec(p4_1["same_storm_overlap_event_audit_147_lakes"]["differential_bias_cmp_minus_iso_twfe"]["Overall_147_Lakes"]["coef"], 4, signed=True),
        "eventErrDiffBiasP": fmt_p_latex(p4_1["same_storm_overlap_event_audit_147_lakes"]["differential_bias_cmp_minus_iso_twfe"]["Overall_147_Lakes"]["p"]),
        "gloriaFairPairs": fmt_int(p4_1["fair_gloria_pure_water_core_89"]["n_pairs"]),
        "gloriaFairLakes": fmt_int(p4_1["fair_gloria_pure_water_core_89"]["n_lakes"]),
        "gloriaFairVisRsq": fmt_dec(p4_1["fair_gloria_pure_water_core_89"]["visible_ridge_zero_nir"]["r2"], 3),
        "gloriaFairFullRsq": fmt_dec(p4_1["fair_gloria_pure_water_core_89"]["fullband_with_nir"]["r2"], 3),
        "gloriaFairVisRho": fmt_dec(p4_1["fair_gloria_pure_water_core_89"]["visible_ridge_zero_nir"]["spearman_rho"], 3),
        "gloriaFairFullRho": fmt_dec(p4_1["fair_gloria_pure_water_core_89"]["fullband_with_nir"]["spearman_rho"], 3),

        "colocChlaEvents": fmt_int(p4_2["same_storm_secchi_chla_intersection"]["lag_16_45d"]["n_events"]),
        "colocChlaLakes": fmt_int(p4_2["same_storm_secchi_chla_intersection"]["lag_16_45d"]["n_paired_lakes"]),
        "colocChlaSecchiCoef": fmt_dec(p4_2["same_storm_secchi_chla_intersection"]["lag_16_45d"]["ev_dz"]["twfe"]["coef"], 4, signed=True),
        "colocChlaSecchiP": fmt_p_latex(p4_2["same_storm_secchi_chla_intersection"]["lag_16_45d"]["ev_dz"]["twfe"]["p"]),
        "colocChlaCoef": fmt_dec(p4_2["same_storm_secchi_chla_intersection"]["lag_16_45d"]["ev_chl"]["twfe"]["coef"], 4, signed=True),
        "colocChlaP": fmt_p_latex(p4_2["same_storm_secchi_chla_intersection"]["lag_16_45d"]["ev_chl"]["twfe"]["p"]),
        "colocChlaMediationPct": fmt_dec(p4_2["mediation_attenuation_decomposition"]["same_day_secchi_chla_lag_panel"]["pct_secchi_deficit_mediated_by_chla"], 1),
        "colocChlaSameDayEvents": fmt_int(p4_2["mediation_attenuation_decomposition"]["same_day_secchi_chla_lag_panel"]["n_events"]),
        "colocChlaSameDayLakes": fmt_int(p4_2["mediation_attenuation_decomposition"]["same_day_secchi_chla_lag_panel"]["n_lakes"]),

        "colocTripleEvents": fmt_int(p4_2["same_storm_secchi_chla_tss_triple"]["lag_16_45d"]["n_events"]),
        "colocTripleLakes": fmt_int(p4_2["same_storm_secchi_chla_tss_triple"]["lag_16_45d"]["n_paired_lakes"]),
        "colocTripleSecchiCoef": fmt_dec(p4_2["same_storm_secchi_chla_tss_triple"]["lag_16_45d"]["ev_dz"]["twfe"]["coef"], 4, signed=True),
        "colocTripleSecchiP": fmt_p_latex(p4_2["same_storm_secchi_chla_tss_triple"]["lag_16_45d"]["ev_dz"]["twfe"]["p"]),
        "colocTripleTssCoef": fmt_dec(p4_2["same_storm_secchi_chla_tss_triple"]["lag_16_45d"]["ev_tss"]["twfe"]["coef"], 4, signed=True),
        "colocTripleTssP": fmt_p_latex(p4_2["same_storm_secchi_chla_tss_triple"]["lag_16_45d"]["ev_tss"]["twfe"]["p"]),
        "colocTripleChlaCoef": fmt_dec(p4_2["same_storm_secchi_chla_tss_triple"]["lag_16_45d"]["ev_chl"]["twfe"]["coef"], 4, signed=True),
        "colocTripleChlaP": fmt_p_latex(p4_2["same_storm_secchi_chla_tss_triple"]["lag_16_45d"]["ev_chl"]["twfe"]["p"]),
        "colocTripleBothMedPct": fmt_dec(p4_2["mediation_attenuation_decomposition"]["same_storm_secchi_chla_tss_lag_panel"]["pct_explained_by_both"], 1),

        # Module R1.5 Two-Stage Hurdle, RMST-45 Burdens, Joint Crossing, Combined Offsets
        "hurdleStageOneEvents": fmt_int(p5_1["stage1_shock_incidence_logit_clustered"]["n_events"]),
        "hurdleStageOneShockRatePct": fmt_dec(100.0 * p5_1["stage1_shock_incidence_logit_clustered"]["overall_shock_rate"], 1),
        "hurdleStageOneCmpTwarmOr": fmt_dec(p5_1["stage1_shock_incidence_logit_clustered"]["params"]["cmp_x_twarm"]["or"], 3),
        "hurdleStageOneCmpTwarmP": fmt_p_latex(p5_1["stage1_shock_incidence_logit_clustered"]["params"]["cmp_x_twarm"]["p"]),
        "hurdleStageOneWarmCmpPct": fmt_dec(100.0 * p5_1["stage1_shock_incidence_logit_clustered"]["empirical_shock_rates"]["Warm_Tge14_75"]["p_shock_compound"], 1),
        "hurdleStageOneWarmIsoPct": fmt_dec(100.0 * p5_1["stage1_shock_incidence_logit_clustered"]["empirical_shock_rates"]["Warm_Tge14_75"]["p_shock_isolated"], 1),
        "hurdleStageTwoBootInfl": fmt_dec(p5_1["stage2_conditional_aft_lake_boot"]["cmp_x_twarm"]["se_inflation_factor"], 2),
        "hurdleStageTwoCmpTwarmCoef": fmt_dec(p5_1["stage2_conditional_aft_lake_boot"]["cmp_x_twarm"]["coef"], 5, signed=True),
        "hurdleStageTwoCmpTwarmP": fmt_p_latex(p5_1["stage2_conditional_aft_lake_boot"]["cmp_x_twarm"]["p_lake_block_boot"]),
        "hurdleStageTwoVegBeta": fmt_dec(p5_1["stage2_conditional_aft_lake_boot"]["ws_nat_veg_frac"]["coef"], 3, signed=True),
        "hurdleStageTwoVegP": fmt_p_latex(p5_1["stage2_conditional_aft_lake_boot"]["ws_nat_veg_frac"]["p_lake_block_boot"]),
        "hurdleUncondWarmDelayDays": fmt_dec(p5_1["threshold_and_competing_risk_sensitivity"]["Threshold_-0.10_Primary"]["hurdle_warm_uncond_delta_med_d"], 2),
        "hurdleCensoredNextStormDelayDays": fmt_dec(p5_1["threshold_and_competing_risk_sensitivity"]["Threshold_-0.10_CensoredAtNextStorm"]["hurdle_warm_uncond_delta_med_d"], 2),

        "hurdleBurdenHistKDays": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["historical"]["hurdle_extra_rmst45_fix"]["global_median_1e3_lakedays_per_dec"], 1),
        "hurdleBurdenSspTwoFourFiveEndKDays": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["ssp245_end"]["hurdle_extra_rmst45_fix"]["global_median_1e3_lakedays_per_dec"], 1),
        "hurdleBurdenSspFiveEightFiveEndKDays": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["ssp585_end"]["hurdle_extra_rmst45_fix"]["global_median_1e3_lakedays_per_dec"], 1),
        "hurdleBurdenRatioSspTwoFourFiveEnd": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["ssp245_end"]["hurdle_extra_rmst45_fix"]["median_of_ratios_vs_hist"], 2),
        "hurdleBurdenRatioSspFiveEightFiveEnd": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["ssp585_end"]["hurdle_extra_rmst45_fix"]["median_of_ratios_vs_hist"], 2),
        "hurdleBurdenRatOfMedSspFiveEightFiveEnd": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["ssp585_end"]["hurdle_extra_rmst45_fix"]["ratio_of_medians_vs_hist"], 2),
        "hurdleBurdenMovEndKDays": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["ssp585_end"]["hurdle_extra_rmst45_mov"]["global_median_1e3_lakedays_per_dec"], 1),
        "hurdleBurdenMovRatio": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["ssp585_end"]["hurdle_extra_rmst45_mov"]["median_of_ratios_vs_hist"], 2),

        "hurdleCapBurdenHistKDays": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["historical"]["hurdle_overlap_capped_extra_cmp_fix"]["global_median_1e3_lakedays_per_dec"], 1),
        "hurdleCapBurdenSspTwoFourFiveEndKDays": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["ssp245_end"]["hurdle_overlap_capped_extra_cmp_fix"]["global_median_1e3_lakedays_per_dec"], 1),
        "hurdleCapBurdenSspFiveEightFiveEndKDays": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["ssp585_end"]["hurdle_overlap_capped_extra_cmp_fix"]["global_median_1e3_lakedays_per_dec"], 1),
        "hurdleCapBurdenRatioSspFiveEightFiveEnd": fmt_dec(p5_2["event_integrated_hurdle_burden_summary"]["ssp585_end"]["hurdle_overlap_capped_extra_cmp_fix"]["median_of_ratios_vs_hist"], 2),

        "jointBootFlipSspFiveEightFiveMed": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Spline4_TwarmStar"]["periods"]["ssp585_end"]["n_flipped_joint_median"]),
        "jointBootFlipSspFiveEightFiveLo": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Spline4_TwarmStar"]["periods"]["ssp585_end"]["n_flipped_joint_p10_p90"][0]),
        "jointBootFlipSspFiveEightFiveHi": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Spline4_TwarmStar"]["periods"]["ssp585_end"]["n_flipped_joint_p10_p90"][1]),
        "jointBootFlipSspTwoFourFiveMed": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Spline4_TwarmStar"]["periods"]["ssp245_end"]["n_flipped_joint_median"]),
        "jointBootFlipSspTwoFourFiveLo": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Spline4_TwarmStar"]["periods"]["ssp245_end"]["n_flipped_joint_p10_p90"][0]),
        "jointBootFlipSspTwoFourFiveHi": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Spline4_TwarmStar"]["periods"]["ssp245_end"]["n_flipped_joint_p10_p90"][1]),
        "jointBootFlipVolMed": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Spline4_TwarmStar"]["periods"]["ssp585_end"]["vol_km3_joint_median"]),
        "jointBootFlipVolLo": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Spline4_TwarmStar"]["periods"]["ssp585_end"]["vol_km3_joint_p10_p90"][0]),
        "jointBootFlipVolHi": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Spline4_TwarmStar"]["periods"]["ssp585_end"]["vol_km3_joint_p10_p90"][1]),
        "jointBootLinFlipMed": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Linear_TwarmStar"]["periods"]["ssp585_end"]["n_flipped_joint_median"]),
        "jointBootLinFlipLo": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Linear_TwarmStar"]["periods"]["ssp585_end"]["n_flipped_joint_p10_p90"][0]),
        "jointBootLinFlipHi": fmt_int(p5_2["joint_regime_crossing_with_spatial_boot_twarm_star"]["Spatial_5deg_Boot_Linear_TwarmStar"]["periods"]["ssp585_end"]["n_flipped_joint_p10_p90"][1]),

        "figFiveModerateAgreeLakes": fmt_int(lin["discrepancy_4_fig5_and_fig6b"]["fig5a_emerging_moderate_flip_50_to_74pct"]),
        "figFiveRemainColdLakes": fmt_int(lin["discrepancy_4_fig5_and_fig6b"]["fig5a_remaining_cold_lt50pct"]),
        "figFiveNonHcColdSum": fmt_int(lin["discrepancy_4_fig5_and_fig6b"]["fig5b_not_reaching_hc_flip_sum"]),

        "hurdleMitAloneAllStormPct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_all_storm_rmst45_fix"]["Target_Disturbed"]["mitigation_alone_pct_med"], 1),
        "hurdleRtwoAloneAllStormPct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_all_storm_rmst45_fix"]["Target_Disturbed"]["restoration_R2_alone_pct_med"], 1),
        "hurdleCombinedAllStormPct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_all_storm_rmst45_fix"]["Target_Disturbed"]["combined_SSP245_R2_pct_med"], 1),
        "hurdleSuperAddAllStormPct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_all_storm_rmst45_fix"]["Target_Disturbed"]["super_additivity_pct_med"], 1, signed=True),
        "hurdleSuperAddAllStormLo": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_all_storm_rmst45_fix"]["Target_Disturbed"]["super_additivity_pct_ci95"][0], 1, signed=True),
        "hurdleSuperAddAllStormHi": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_all_storm_rmst45_fix"]["Target_Disturbed"]["super_additivity_pct_ci95"][1], 1, signed=True),
        "hurdleCapMitAlonePct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_overlap_capped_all_storm_fix"]["Target_Disturbed"]["mitigation_alone_pct_med"], 1),
        "hurdleCapRtwoAlonePct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_overlap_capped_all_storm_fix"]["Target_Disturbed"]["restoration_R2_alone_pct_med"], 1),
        "hurdleCapCombinedPct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_overlap_capped_all_storm_fix"]["Target_Disturbed"]["combined_SSP245_R2_pct_med"], 1),
        "hurdleMitAloneExtraCmpPct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_extra_rmst45_fix"]["Target_Disturbed"]["mitigation_alone_pct_med"], 1),
        "hurdleRtwoAloneExtraCmpPct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_extra_rmst45_fix"]["Target_Disturbed"]["restoration_R2_alone_pct_med"], 1),
        "hurdleCombinedExtraCmpPct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_extra_rmst45_fix"]["Target_Disturbed"]["combined_SSP245_R2_pct_med"], 1),
        "hurdleSuperAddExtraCmpPct": fmt_dec(p5_2["mitigation_plus_restoration_synergy_test"]["hurdle_extra_rmst45_fix"]["Target_Disturbed"]["super_additivity_pct_med"], 1, signed=True),

        # Continental Hurdle RMST-45 Combined Offsets
        "asiaHurdleCombOffsetPct": fmt_dec(cont_hurdle["Asia"]["combined_pct_med"], 1),
        "europeHurdleCombOffsetPct": fmt_dec(cont_hurdle["Europe"]["combined_pct_med"], 1),
        "northAmericaHurdleCombOffsetPct": fmt_dec(cont_hurdle["North America"]["combined_pct_med"], 1),
        "southAmericaHurdleCombOffsetPct": fmt_dec(cont_hurdle["South America"]["combined_pct_med"], 1),
        "africaHurdleCombOffsetPct": fmt_dec(cont_hurdle["Africa"]["combined_pct_med"], 1),
        "oceaniaHurdleCombOffsetPct": fmt_dec(cont_hurdle["Oceania"]["combined_pct_med"], 1),
    }

    existing.update(updates)

    # Verify all macro names are strictly alphabetic
    for k in existing:
        assert re.fullmatch(r"[A-Za-z]+", k), f"Invalid non-alphabetic macro name: {k}"

    lines = [
        "% ==========================================================================",
        "% AUTO-GENERATED BY Stage R2 Module R2.1 — DO NOT EDIT MANUALLY",
        f"% Updated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "% Source: outputs/stats_summary.json + outputs/review_rectification/stage_r1_rectification_stats.json",
        f"% Total verified quantitative macros: {len(existing)}",
        "% ==========================================================================",
        "",
    ]
    for k, v in existing.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    MACROS_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  [OUT] Exported {len(existing)} purely alphabetic macros to {MACROS_OUT}", flush=True)


def main() -> None:
    t0 = time.time()
    if "--reuse-bib" in sys.argv and BIB_AUDIT_OUT.exists() and BIB_OUT.exists():
        bib_audit = json.loads(BIB_AUDIT_OUT.read_text(encoding="utf-8"))
        print(f"[R2.1 / Bib] Reusing freshly Crossref-verified {bib_audit['summary']['total_references']} refs ({bib_audit['summary']['recent_2022_2026_pct']}% recent).", flush=True)
    else:
        bib_audit = build_verified_bib()
    r1 = json.loads(R1_STATS_PATH.read_text(encoding="utf-8"))
    cont_hurdle = compute_hurdle_per_lake_and_continent(r1)
    export_merged_stats_and_macros(bib_audit, cont_hurdle)
    print(f"[Module R2.1 DONE] Completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
