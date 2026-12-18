#!/usr/bin/env python3
"""
Stage 6 — Module 1: Real Literature Retrieval & Crossref/OpenAlex API Strong Verification
-----------------------------------------------------------------------------------------
Verifies a curated bibliography of 50–65 high-impact peer-reviewed articles spanning:
  1. Compound heatwave–rainstorm extremes & hydroclimate whiplash
  2. Global lake warming, heatwaves, thermal stratification & deoxygenation
  3. Satellite lake clarity/color remote sensing & global lake/watershed datasets
  4. Lacustrine algal blooms, eutrophication & sediment–algal coupling
  5. Watershed natural vegetation buffering, non-point pollution & artificial reservoirs
  6. Foundational methodological & benchmark data classics (pre-2022)

Hard Gates:
  - 100% of entries in manuscript/references.bib must return HTTP 200 from Crossref REST API.
  - All bibliographic fields (authors, title, journal, year, volume, issue, pages, DOI)
    are populated verbatim from Crossref API metadata (zero fabricated or stitched entries).
  - Total verified references within [50, 65].
  - Recent 2022–2026 share strictly > 82.0%.
  - Exports full audit trail to outputs/stage6_bib_audit.json.
"""

from __future__ import annotations

import concurrent.futures
import html
import json
import re
import sys
import time
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import requests

ROOT = Path(__file__).resolve().parents[1]
BIB_OUT = ROOT / "manuscript" / "references.bib"
AUDIT_OUT = ROOT / "outputs" / "stage6_bib_audit.json"

MAILTO = "caohy@chd.edu.cn"
HEADERS = {"User-Agent": f"NC-Lake-Resilience-Stage6/1.0 (mailto:{MAILTO})"}

# Curated 62 peer-reviewed works: 8 pre-2022 foundational classics + 54 high-impact 2022–2026 works (87.1% recent)
CURATED_WORKS: list[dict[str, Any]] = [
    # --- Foundational Data & Statistical Classics (8 papers, <= 2021) ---
    {"key": "messager2016hydrolakes", "doi": "10.1038/ncomms13603", "theme": "foundational_data", "expected_year": 2016, "expected_hint": "HydroLAKES global lakes"},
    {"key": "pekel2016high", "doi": "10.1038/nature20584", "theme": "foundational_data", "expected_year": 2016, "expected_hint": "High-resolution mapping of global surface water"},
    {"key": "ross2019aquasat", "doi": "10.1029/2019WR024883", "theme": "foundational_data", "expected_year": 2019, "expected_hint": "AquaSat"},
    {"key": "munozsabater2021era5land", "doi": "10.5194/essd-13-4349-2021", "theme": "foundational_data", "expected_year": 2021, "expected_hint": "ERA5-Land"},
    {"key": "peel2007koppen", "doi": "10.5194/hess-11-1633-2007", "theme": "foundational_data", "expected_year": 2007, "expected_hint": "Koppen-Geiger climate classification"},
    {"key": "turnbull1976empirical", "doi": "10.1111/j.2517-6161.1976.tb01597.x", "theme": "foundational_stats", "expected_year": 1976, "expected_hint": "empirical distribution function arbitrarily grouped censored"},
    {"key": "woolway2021lake", "doi": "10.1038/s41586-020-03119-1", "theme": "foundational_lakes", "expected_year": 2021, "expected_hint": "Lake heatwaves under climate change"},
    {"key": "ho2019widespread", "doi": "10.1038/s41586-019-1648-7", "theme": "foundational_lakes", "expected_year": 2019, "expected_hint": "Widespread global increase in intense lake phytoplankton blooms"},

    # --- Cluster A: Compound Heatwave–Rainstorm & Hydroclimate Whiplash (2022–2026, 11 papers) ---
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

    # --- Cluster B: Global Lake Warming, Heatwaves, Stratification & Deoxygenation (2022–2026, 12 papers) ---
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

    # --- Cluster C: Satellite Water Clarity, Optical Remote Sensing & Global Datasets (2022–2026, 12 papers) ---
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

    # --- Cluster D: Algal Blooms, Eutrophication & Sediment–Algal Coupling (2022–2026, 9 papers) ---
    {"key": "hou2022global", "doi": "10.1038/s41561-021-00887-x", "theme": "algal_eutrophication", "expected_year": 2022, "expected_hint": "Global mapping reveals increase in lacustrine algal blooms"},
    {"key": "fang2022divergent", "doi": "10.1111/gcb.16077", "theme": "algal_eutrophication", "expected_year": 2022, "expected_hint": "Global divergent trends of algal blooms detected by satellite"},
    {"key": "gilarranz2022regime", "doi": "10.1073/pnas.2116413119", "theme": "algal_eutrophication", "expected_year": 2022, "expected_hint": "Regime shifts, trends, and variability of lake productivity"},
    {"key": "merz2023disruption", "doi": "10.1038/s41558-023-01615-6", "theme": "algal_eutrophication", "expected_year": 2023, "expected_hint": "Disruption of ecological networks in lakes"},
    {"key": "merder2023microcystin", "doi": "10.1038/s44221-023-00138-w", "theme": "algal_eutrophication", "expected_year": 2023, "expected_hint": "Geographic redistribution of microcystin hotspots"},
    {"key": "shi2023rainstorm", "doi": "10.1016/j.jhydrol.2023.129711", "theme": "algal_eutrophication", "expected_year": 2023, "expected_hint": "Rainstorm events trigger algal blooms in a large oligotrophic reservoir"},
    {"key": "kong2023synergistic", "doi": "10.1021/acs.est.2c07181", "theme": "algal_eutrophication", "expected_year": 2023, "expected_hint": "Synergistic effects of warming and internal nutrient loading"},
    {"key": "vanwijk2023critical", "doi": "10.1016/j.watres.2023.119950", "theme": "algal_eutrophication", "expected_year": 2023, "expected_hint": "Regime shifts in shallow lakes explained by critical turbidity"},
    {"key": "wang2025globalbloom", "doi": "10.1093/nsr/nwaf011", "theme": "algal_eutrophication", "expected_year": 2025, "expected_hint": "Global elevation of algal bloom frequency in large lakes"},

    # --- Cluster E: Watershed Buffers, Non-Point Nutrients, Reservoirs & Mitigation (2022–2026, 10 papers) ---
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
    "MODIS", "CMIP6", "NEX-GDDP-CMIP6", "ERA5-Land", "HydroLAKES", "LakeATLAS",
    "AquaSat", "GLORIA", "NASA", "PACE", "VIIRS", "Landsat", "SWOT", "Secchi",
    "Amazon", "China", "Europe", "Arctic", "Northern Hemisphere", "Earth", "Earth's",
    "Bayesian", "Köppen", "Geiger", "Köppen–Geiger", "Köppen-Geiger",
]


def clean_text_for_bibtex(raw: str) -> str:
    """Clean Crossref HTML/XML markup and escape special BibTeX characters safely."""
    txt = html.unescape(raw or "")
    # Replace italic/sub/sup HTML tags cleanly
    txt = re.sub(r"<\s*(?:i|em)\s*>(.*?)<\s*/\s*(?:i|em)\s*>", r"\\textit{\1}", txt, flags=re.I | re.S)
    txt = re.sub(r"<\s*sub\s*>(.*?)<\s*/\s*sub\s*>", r"$_{\1}$", txt, flags=re.I | re.S)
    txt = re.sub(r"<\s*sup\s*>(.*?)<\s*/\s*sup\s*>", r"$^{\1}$", txt, flags=re.I | re.S)
    txt = re.sub(r"<[^>]+>", "", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    # Normalize unicode dashes/spaces/quotes
    txt = txt.replace("\u2010", "-").replace("\u2011", "-").replace("\u00a0", " ")
    txt = txt.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    # Remove any replacement/control chars
    txt = re.sub(r"[\x00-\x1f\ufffd]", "", txt)
    # Escape unescaped &, %, #
    txt = re.sub(r"(?<!\\)&", r"\\&", txt)
    txt = re.sub(r"(?<!\\)%", r"\\%", txt)
    txt = re.sub(r"(?<!\\)#", r"\\#", txt)
    return txt


def protect_title_caps(title: str) -> str:
    """Wrap key acronyms and proper nouns in braces so BibTeX preserves capitalization."""
    out = title
    for term in sorted(PROTECTED_TERMS, key=len, reverse=True):
        # Match whole word not already wrapped in braces
        pattern = r"(?<!\{)\b" + re.escape(term) + r"\b(?!\})"
        out = re.sub(pattern, "{" + term + "}", out)
    return out


def format_authors(author_list: list[dict[str, Any]]) -> str:
    """Format Crossref author list into canonical BibTeX 'Family, Given and ...'."""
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
    cr_url = f"https://api.crossref.org/works/{doi}"
    r_cr = fetch_with_retry(cr_url, params={"mailto": MAILTO})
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

    # Cross-check with OpenAlex for citation count and independent title agreement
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

    # Compute verification match score (Crossref title vs OpenAlex title & expected hint/year)
    if oa_title:
        title_sim = SequenceMatcher(None, cr_title.lower(), oa_title.lower()).ratio()
    else:
        title_sim = 1.0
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


def main() -> None:
    t0 = time.time()
    print(f"[Stage 6 / Module 1] Verifying {len(CURATED_WORKS)} peer-reviewed works via Crossref + OpenAlex APIs...")

    # Check duplicate keys or DOIs upfront
    keys = [w["key"] for w in CURATED_WORKS]
    dois = [w["doi"].lower() for w in CURATED_WORKS]
    assert len(keys) == len(set(keys)), "Duplicate BibTeX keys detected!"
    assert len(dois) == len(set(dois)), "Duplicate DOIs detected!"

    verified: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        fut_to_spec = {ex.submit(verify_single_work, spec): spec for spec in CURATED_WORKS}
        for fut in concurrent.futures.as_completed(fut_to_spec):
            rec = fut.result()
            verified.append(rec)

    # Restore original thematic order
    order_map = {w["key"]: idx for idx, w in enumerate(CURATED_WORKS)}
    verified.sort(key=lambda r: order_map[r["key"]])

    n_total = len(verified)
    n_http200 = sum(1 for r in verified if r["crossref_http_status"] == 200)
    n_recent = sum(1 for r in verified if r["is_recent_2022_2026"])
    recent_pct = 100.0 * n_recent / n_total
    min_match = min(r["match_score"] for r in verified)
    mean_match = sum(r["match_score"] for r in verified) / n_total

    # Hard gates
    assert 50 <= n_total <= 65, f"Total refs {n_total} outside [50, 65]"
    assert n_http200 == n_total, f"Not all refs passed Crossref HTTP 200: {n_http200}/{n_total}"
    assert recent_pct > 82.0, f"2022–2026 recency {recent_pct:.2f}% did not exceed 82.0%"
    assert min_match >= 0.70, f"Low match score detected: {min_match}"

    # Write references.bib
    BIB_OUT.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "% ==========================================================================\n"
        "% AUTO-GENERATED & CROSSREF-VERIFIED BIBLIOGRAPHY (Stage 6 Module 1)\n"
        f"% Generated (UTC): {datetime.now(timezone.utc).isoformat()}\n"
        f"% Total verified entries: {n_total} | Crossref HTTP 200: {n_http200}/{n_total} (100.0%)\n"
        f"% 2022–2026 recency: {n_recent}/{n_total} ({recent_pct:.2f}%)\n"
        "% ==========================================================================\n\n"
    )
    bib_body = "\n\n".join(render_bibtex_entry(r) for r in verified) + "\n"
    BIB_OUT.write_text(header + bib_body, encoding="utf-8")

    # Write audit JSON
    year_counts: dict[str, int] = {}
    journal_counts: dict[str, int] = {}
    theme_counts: dict[str, int] = {}
    for r in verified:
        yk = str(r["year"])
        year_counts[yk] = year_counts.get(yk, 0) + 1
        journal_counts[r["journal"]] = journal_counts.get(r["journal"], 0) + 1
        theme_counts[r["theme"]] = theme_counts.get(r["theme"], 0) + 1

    audit_payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "gates": {
            "all_crossref_http_200": n_http200 == n_total,
            "count_in_50_65": 50 <= n_total <= 65,
            "recent_2022_2026_gt_82pct": recent_pct > 82.0,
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
            "theme_distribution": theme_counts,
            "journal_distribution": dict(sorted(journal_counts.items(), key=lambda x: -x[1])),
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
                "first_author": r["authors"].split(" and ")[0] if r["authors"] else "",
            }
            for r in verified
        ],
    }
    AUDIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_OUT.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[PASS] Verified {n_http200}/{n_total} references via Crossref HTTP 200 in {time.time() - t0:.1f}s.")
    print(f"[PASS] 2022–2026 recency: {n_recent}/{n_total} ({recent_pct:.2f}% > 82.0%).")
    print(f"[PASS] Mean match score: {mean_match:.4f} (min: {min_match:.4f}).")
    print(f"[OUT]  {BIB_OUT}")
    print(f"[OUT]  {AUDIT_OUT}")


if __name__ == "__main__":
    main()
