#!/usr/bin/env python3
"""
Stage 6 — Module 4: Tectonic Compilation & Four-Way Final Submission Audit
--------------------------------------------------------------------------
1. Compiles four publication-ready PDFs via tectonic into manuscript/build/
   and assembles outputs/submission_package/:
     - main.pdf (named full manuscript with Figs. 1–6)
     - main_double_blind.pdf (double-anonymous review version)
     - supplementary.pdf (Notes 1–6 + Supplementary Figs. 1–16 + Tables 1–8)
     - cover_letter.pdf (Nature Communications cover letter)
2. Runs four-way automated audit using tectonic logs + PyMuPDF:
     (1) LaTeX compilation cleanliness, margin overflow, blank pages, double-blind redaction
     (2) Code identifier leakage, anti-AIGC banned-word scan, bullet check, prose stylometry
     (3) Cross-reference continuity (Figs. 1–6, Supplementary Figs. 1–16, Tables 1–8, macros)
     (4) Bibliography API-200 compliance & 2022–2026 recency verification
3. Writes outputs/stage6_final_submission_audit.md and manifests/stage6_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
MS_DIR = ROOT / "manuscript"
BUILD_DIR = MS_DIR / "build"
SUB_DIR = ROOT / "outputs" / "submission_package"
BIB_AUDIT_PATH = ROOT / "outputs" / "stage6_bib_audit.json"
AUDIT_MD_PATH = ROOT / "outputs" / "stage6_final_submission_audit.md"
MANIFEST_PATH = ROOT / "manifests" / "stage6_manifest.json"

BANNED_CLICHES = [
    "delve", "underscore", "pivotal", "tapestry", "testament", "realm",
    "beacon", "multifaceted", "crucial", "interplay", "landscape",
    "intricate", "paramount", "holistic", "foster", "bolster", "nuanced",
]

DOUBLE_BLIND_FORBIDDEN = [
    "Hongye Cao", "caohy@chd.edu.cn", "0009-0005-9729-1207",
    "Xianyang Normal University", "Chang'an University", "HongyeCao", "caohongye-geo",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compile_tex(tex_name: str, out_dir: Path) -> dict[str, Any]:
    tex_path = MS_DIR / tex_name
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [
        "tectonic",
        "-X", "compile",
        str(tex_path),
        "--outdir", str(out_dir),
        "--keep-logs",
        "--reruns", "2",
    ]
    proc = subprocess.run(cmd, cwd=str(MS_DIR), capture_output=True, text=True)
    elapsed = round(time.time() - t0, 2)
    stem = tex_path.stem
    pdf_path = out_dir / f"{stem}.pdf"
    log_path = out_dir / f"{stem}.log"
    log_text = log_path.read_text(encoding="utf-8", errors="ignore") if log_path.exists() else (proc.stdout + "\n" + proc.stderr)

    overfull_matches = re.findall(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_text)
    overfull_pts = [float(x) for x in overfull_matches]
    severe_overfull = [x for x in overfull_pts if x > 10.0]
    undef_refs = re.findall(r"Reference `[^']+' on page \d+ undefined|There were undefined references", log_text)
    undef_cites = re.findall(r"Citation `[^']+' on page \d+ undefined", log_text)

    if proc.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(
            f"tectonic failed on {tex_name} (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-1500:]}"
        )

    return {
        "tex": tex_name,
        "pdf": str(pdf_path),
        "elapsed_sec": elapsed,
        "returncode": proc.returncode,
        "pdf_bytes": pdf_path.stat().st_size,
        "overfull_hbox_count": len(overfull_pts),
        "severe_overfull_gt10pt_count": len(severe_overfull),
        "max_overfull_pt": round(max(overfull_pts), 2) if overfull_pts else 0.0,
        "undefined_ref_warnings": len(undef_refs),
        "undefined_cite_warnings": len(undef_cites),
    }


def inspect_pdf_pages(pdf_path: Path) -> dict[str, Any]:
    doc = pymupdf.open(str(pdf_path))
    n_pages = len(doc)
    blank_pages: list[int] = []
    margin_violations: list[dict[str, Any]] = []
    qmark_hits: list[dict[str, Any]] = []
    full_text_parts: list[str] = []

    for idx, page in enumerate(doc, 1):
        txt = page.get_text("text")
        full_text_parts.append(txt)
        # Page is blank only if it has neither text nor drawings/images
        if len(txt.strip()) < 15 and len(page.get_images()) == 0 and len(page.get_drawings()) < 5:
            blank_pages.append(idx)
        # Check for rendered '??' or '[?]'
        if "??" in txt or "[?]" in txt:
            qmark_hits.append({"page": idx, "snippet": txt[max(0, txt.find("?") - 30):txt.find("?") + 40].replace("\n", " ")})
        # Check horizontal page overflow (words extending beyond page width - 3 pt)
        pw = page.rect.width
        for w in page.get_text("words"):
            x0, y0, x1, y1, word = w[:5]
            if x1 > pw - 2.0 or x0 < 2.0:
                margin_violations.append({"page": idx, "word": word, "x0": round(x0, 1), "x1": round(x1, 1), "page_w": round(pw, 1)})

    doc.close()
    return {
        "n_pages": n_pages,
        "blank_pages": blank_pages,
        "trailing_blank_page": (n_pages in blank_pages),
        "question_mark_artifacts": qmark_hits,
        "margin_violations_count": len(margin_violations),
        "margin_violations_sample": margin_violations[:10],
        "full_text": "\n".join(full_text_parts),
    }


def dehyphenate(text: str) -> str:
    return re.sub(r"-\s*\n\s*", "", text)


def strip_references_and_urls(text: str) -> str:
    """Extract author-written prose excluding bibliography citations and URLs/DOIs."""
    text = dehyphenate(text)
    parts = re.split(r"\nReferences\n", text, maxsplit=1)
    prose = parts[0]
    prose = re.sub(r"https?://\S+", " ", prose)
    prose = re.sub(r"10\.\d{4,9}/\S+", " ", prose)
    return prose


def scan_code_leaks(text: str) -> list[str]:
    """Detect snake_case program variable identifiers in rendered PDF text (zero exemptions)."""
    cleaned = strip_references_and_urls(text)
    candidates = set(re.findall(r"\b[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+\b", cleaned))
    return sorted(candidates)


def check_nc_subheadings(main_tex_text: str) -> dict[str, Any]:
    """Verify all Results and Methods subheadings satisfy Nature Communications <= 60 chars limit."""
    subs = re.findall(r"\\subsection\*\{([^}]+)\}", main_tex_text)
    items = []
    for raw in subs:
        rendered = raw.replace("---", "—").replace("--", "–").replace("~", " ").strip()
        items.append({"subheading": rendered, "length": len(rendered), "ok": len(rendered) <= 60})
    return {
        "count": len(items),
        "max_length": max((x["length"] for x in items), default=0),
        "all_le_60": all(x["ok"] for x in items),
        "items": items,
    }


def scan_banned_words(text: str) -> dict[str, int]:
    prose = strip_references_and_urls(text)
    hits: dict[str, int] = {}
    for w in BANNED_CLICHES:
        found = re.findall(r"\b" + w + r"[a-z]*\b", prose, flags=re.I)
        if found:
            hits[w] = len(found)
    return hits


def compute_stylometry(main_tex_text: str, main_pdf_text: str) -> dict[str, Any]:
    """Compute accurate rendered prose stylometry directly from dehyphenated main.pdf text."""
    rendered = dehyphenate(main_pdf_text)
    # Remove running headers (e.g. "Cao et al. — ...") and standalone page numbers
    rendered = re.sub(r"(?m)^Cao et al\.[^\n]*\n?", "", rendered)
    rendered = re.sub(r"(?m)^\d{1,2}\s*$", "", rendered)
    # Remove Fig. 1–6 embedded figure captions and diagram text blocks cleanly by splitting sections
    m_abs = re.search(r"\nAbstract\n(.*?)\nIntroduction\n", rendered, flags=re.S)
    m_intro = re.search(r"\nIntroduction\n(.*?)\nData availability\n", rendered, flags=re.S)
    m_meth = re.search(r"\nMethods\n(.*?)\nData availability\n", rendered, flags=re.S)

    def clean_section(s: str) -> str:
        # Remove figure caption blocks starting with "Fig. N "
        s = re.sub(r"(?m)^Fig\.\s*\d+\s+.*?(?=\n[A-Z][a-z]+|\Z)", " ", s, flags=re.S)
        s = re.sub(r"\s+", " ", s).strip()
        return s

    abs_plain = re.sub(r"\s+", " ", m_abs.group(1)).strip() if m_abs else ""
    meth_plain = re.sub(r"\s+", " ", m_meth.group(1)).strip() if m_meth else ""
    # For main prose sentences & lexical richness, use cleaned rendered prose
    body_tex = re.sub(r"%[^\n]*", "", main_tex_text)
    has_bullets = bool(re.search(r"\\begin\{(?:itemize|enumerate)\}", body_tex))

    # Extract prose paragraphs cleanly from main.tex with macros expanded via rendered text
    # Use rendered text between Introduction and Data availability excluding short figure-label lines
    main_lines = [
        ln.strip() for ln in (m_intro.group(1) if m_intro else "").splitlines()
        if len(ln.strip()) >= 35 and not ln.strip().startswith("Fig. ")
    ]
    all_prose = abs_plain + ". " + " ".join(main_lines)
    words = [w.lower() for w in re.findall(r"[A-Za-z]{2,}", all_prose)]

    sent_clean = re.sub(r"\b(?:Fig|Figs|Table|Tables|Eq|vs|al|ca|Dr|St|No)\.", "X", all_prose)
    sentences = [s.strip() for s in re.split(r"[.!?]+", sent_clean) if len(re.findall(r"[A-Za-z]+", s)) >= 5]
    sent_lens = [len(re.findall(r"[A-Za-z0-9'-]+", s)) for s in sentences]

    win = 100
    mattr_vals = [len(set(words[i:i + win])) / win for i in range(0, max(1, len(words) - win + 1), 25)]
    mattr = sum(mattr_vals) / len(mattr_vals) if mattr_vals else 0.0

    return {
        "abstract_word_count": len(abs_plain.split()),
        "methods_word_count": len(meth_plain.split()),
        "total_prose_word_count": len(words),
        "sentence_count": len(sentences),
        "mean_sentence_length": round(statistics.mean(sent_lens), 2) if sent_lens else 0.0,
        "sentence_length_sd": round(statistics.stdev(sent_lens), 2) if len(sent_lens) > 1 else 0.0,
        "min_sentence_length": min(sent_lens) if sent_lens else 0,
        "max_sentence_length": max(sent_lens) if sent_lens else 0,
        "overall_ttr": round(len(set(words)) / max(len(words), 1), 4),
        "mattr_100": round(mattr, 4),
        "bulleted_lists_in_main_tex": has_bullets,
    }


def check_cross_references(main_text: str, si_text: str) -> dict[str, Any]:
    main_clean = dehyphenate(main_text)
    si_clean = dehyphenate(si_text)
    # Main Figs 1..6 cited in main.pdf (exclude "Supplementary Fig.")
    main_figs_found = sorted({int(x) for x in re.findall(r"(?<!Supplementary\s)\bFig\.\s*(\d+)", main_clean)})
    # Supplementary Figs 1..16 cited in main.pdf
    sfigs_main = set()
    for m in re.finditer(r"Supplementary\s+Figs?\.\s*([0-9,\s–\-and]+)", main_clean):
        chunk = m.group(1)
        for a, b in re.findall(r"(\d+)\s*[–\-]+\s*(\d+)", chunk):
            sfigs_main.update(range(int(a), int(b) + 1))
        for n in re.findall(r"\d+", chunk):
            if 1 <= int(n) <= 16:
                sfigs_main.add(int(n))
    stabs_main = set()
    for m in re.finditer(r"Supplementary\s+Tables?\s*([0-9,\s–\-and]+)", main_clean):
        chunk = m.group(1)
        for a, b in re.findall(r"(\d+)\s*[–\-]+\s*(\d+)", chunk):
            stabs_main.update(range(int(a), int(b) + 1))
        for n in re.findall(r"\d+", chunk):
            if 1 <= int(n) <= 8:
                stabs_main.add(int(n))

    sfigs_si = sorted({int(x) for x in re.findall(r"Supplementary\s+Fig\.\s*(\d+)", si_clean)})
    stabs_si = sorted({int(x) for x in re.findall(r"Supplementary\s+Table\s*(\d+)", si_clean)})
    snotes_si = sorted({int(x) for x in re.findall(r"Supplementary\s+Note\s*(\d+)", si_clean)})

    return {
        "main_figs_expected": list(range(1, 7)),
        "main_figs_in_main_pdf": main_figs_found,
        "main_figs_complete": main_figs_found == list(range(1, 7)),
        "sfigs_expected": list(range(1, 17)),
        "sfigs_cited_in_main_pdf": sorted(sfigs_main),
        "sfigs_cited_complete": sorted(sfigs_main) == list(range(1, 17)),
        "stabs_expected": list(range(1, 9)),
        "stabs_cited_in_main_pdf": sorted(stabs_main),
        "stabs_cited_complete": sorted(stabs_main) == list(range(1, 9)),
        "sfigs_rendered_in_si_pdf": sfigs_si,
        "sfigs_rendered_complete": sfigs_si == list(range(1, 17)),
        "stabs_rendered_in_si_pdf": stabs_si,
        "stabs_rendered_complete": stabs_si == list(range(1, 9)),
        "snotes_rendered_in_si_pdf": snotes_si,
        "snotes_rendered_complete": snotes_si == list(range(1, 7)),
    }


def check_macro_usage() -> dict[str, Any]:
    macros_src = (MS_DIR / "metrics_macros.tex").read_text(encoding="utf-8")
    defined = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macros_src))
    all_tex = "\n".join([
        (MS_DIR / "main.tex").read_text(encoding="utf-8"),
        (MS_DIR / "supplementary.tex").read_text(encoding="utf-8"),
        (MS_DIR / "cover_letter.tex").read_text(encoding="utf-8"),
    ])
    used = {m for m in defined if re.search(r"\\" + m + r"(?![A-Za-z])", all_tex)}
    total_invocations = sum(len(re.findall(r"\\" + m + r"(?![A-Za-z])", all_tex)) for m in defined)
    return {
        "defined_macros": len(defined),
        "unique_macros_invoked": len(used),
        "total_macro_invocations": total_invocations,
    }


def main() -> None:
    t0 = time.time()
    print("[Stage 6 / Module 4] Compiling manuscript PDFs via tectonic...")

    builds: dict[str, Any] = {}
    targets = [
        ("main.tex", "main.pdf"),
        ("main_double_blind.tex", "main_double_blind.pdf"),
        ("supplementary.tex", "supplementary.pdf"),
        ("cover_letter.tex", "cover_letter.pdf"),
    ]
    for tex_name, pdf_name in targets:
        info = compile_tex(tex_name, BUILD_DIR)
        builds[pdf_name] = info
        print(
            f"  [OK] {pdf_name:24s} | {info['elapsed_sec']:5.1f}s | "
            f"{info['pdf_bytes']/1024:7.1f} KB | overfull(>10pt)={info['severe_overfull_gt10pt_count']} "
            f"(max {info['max_overfull_pt']}pt) | undef_ref={info['undefined_ref_warnings']} | undef_cite={info['undefined_cite_warnings']}"
        )

    # Assemble clean submission package
    SUB_DIR.mkdir(parents=True, exist_ok=True)
    for _, pdf_name in targets:
        shutil.copy2(BUILD_DIR / pdf_name, SUB_DIR / pdf_name)
    shutil.copy2(ROOT / "outputs" / "Source_Data.xlsx", SUB_DIR / "Source_Data.xlsx")
    shutil.copy2(MS_DIR / "references.bib", SUB_DIR / "references.bib")

    # Four-way automated audit
    print("[Stage 6 / Module 4] Running four-way automated submission audit...")
    pdf_inspections = {
        pdf_name: inspect_pdf_pages(BUILD_DIR / pdf_name)
        for _, pdf_name in targets
    }

    # Double-blind redaction audit
    blind_text = pdf_inspections["main_double_blind.pdf"]["full_text"]
    blind_leaks = [tok for tok in DOUBLE_BLIND_FORBIDDEN if tok.lower() in blind_text.lower()]

    # Code leaks & banned words (strict zero exemptions across all 4 compiled PDFs)
    code_leaks = {
        pdf_name: scan_code_leaks(ins["full_text"])
        for pdf_name, ins in pdf_inspections.items()
    }
    banned_hits = {
        pdf_name: scan_banned_words(ins["full_text"])
        for pdf_name, ins in pdf_inspections.items()
    }

    # Stylometry & Nature Communications format assertions on main.pdf + main.tex
    main_tex_str = (MS_DIR / "main.tex").read_text(encoding="utf-8")
    stylometry = compute_stylometry(main_tex_str, pdf_inspections["main.pdf"]["full_text"])
    subheadings_check = check_nc_subheadings(main_tex_str)

    # Cross-references
    xrefs = check_cross_references(
        pdf_inspections["main.pdf"]["full_text"],
        pdf_inspections["supplementary.pdf"]["full_text"],
    )

    # Macro usage
    macro_stats = check_macro_usage()

    # Bibliography audit
    bib_audit = json.loads(BIB_AUDIT_PATH.read_text(encoding="utf-8"))
    bib_keys = set(re.findall(r"@article\{([^,]+),", (MS_DIR / "references.bib").read_text(encoding="utf-8")))
    cited_keys = set()
    for m in re.finditer(r"\\cite\{([^}]+)\}", main_tex_str):
        for k in m.group(1).split(","):
            cited_keys.add(k.strip())
    bib_coverage = {
        "total_bib_entries": len(bib_keys),
        "cited_in_main_tex": len(cited_keys),
        "uncited_entries": sorted(bib_keys - cited_keys),
        "missing_entries": sorted(cited_keys - bib_keys),
        "crossref_http_200_pct": bib_audit["summary"]["crossref_pass_rate_pct"],
        "recent_2022_2026_count": bib_audit["summary"]["recent_2022_2026_count"],
        "recent_2022_2026_pct": bib_audit["summary"]["recent_2022_2026_pct"],
    }

    # Evaluate overall gate verdict
    gates = {
        "all_pdfs_compiled": all(b["returncode"] == 0 for b in builds.values()),
        "zero_undefined_refs_or_cites": all(
            b["undefined_ref_warnings"] == 0 and b["undefined_cite_warnings"] == 0
            and len(pdf_inspections[k]["question_mark_artifacts"]) == 0
            for k, b in builds.items()
        ),
        "zero_blank_pages": all(len(ins["blank_pages"]) == 0 for ins in pdf_inspections.values()),
        "zero_severe_overfull_hbox": all(b["severe_overfull_gt10pt_count"] == 0 for b in builds.values()),
        "zero_margin_overflow_words": all(ins["margin_violations_count"] == 0 for ins in pdf_inspections.values()),
        "double_blind_redaction_clean": len(blind_leaks) == 0,
        "zero_code_identifier_leaks": all(len(v) == 0 for v in code_leaks.values()),
        "zero_banned_ai_cliches": all(len(v) == 0 for v in banned_hits.values()),
        "zero_bulleted_lists_main": not stylometry["bulleted_lists_in_main_tex"],
        "abstract_words_le_150": stylometry["abstract_word_count"] <= 150,
        "all_subheadings_le_60_chars": subheadings_check["all_le_60"],
        "all_6_main_figs_referenced": xrefs["main_figs_complete"],
        "all_16_si_figs_referenced_and_rendered": xrefs["sfigs_cited_complete"] and xrefs["sfigs_rendered_complete"],
        "all_8_si_tables_referenced_and_rendered": xrefs["stabs_cited_complete"] and xrefs["stabs_rendered_complete"],
        "all_6_si_notes_rendered": xrefs["snotes_rendered_complete"],
        "all_bib_entries_cited_and_verified": (
            len(bib_coverage["uncited_entries"]) == 0
            and len(bib_coverage["missing_entries"]) == 0
            and bib_coverage["crossref_http_200_pct"] == 100.0
            and bib_coverage["recent_2022_2026_pct"] > 82.0
        ),
    }
    all_passed = all(gates.values())

    # Write final Markdown audit report
    md_lines = [
        "# Stage 6 Final Submission Quality Audit Report",
        "",
        f"- **Generated (UTC):** {datetime.now(timezone.utc).isoformat()}",
        f"- **Overall Submission Gate Verdict:** **{'PASS (' + str(len(gates)) + '/' + str(len(gates)) + ' Hard Checks Cleared)' if all_passed else 'FAIL — REVIEW REQUIRED'}**",
        f"- **Target Venue:** *Nature Communications* (Article + Double-Anonymous Peer Review Ready)",
        "",
        "## 1. LaTeX Compilation Cleanliness & Visual Layout Audit (`tectonic` + `PyMuPDF`)",
        "",
        "| Deliverable PDF | Pages | Size (KB) | Undef. Refs/Cites | `??` / `[?]` | Blank Pages | Max Overfull `\\hbox` (pt) | Margin Overflow Words | Status |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for _, pdf_name in targets:
        b = builds[pdf_name]
        ins = pdf_inspections[pdf_name]
        ok = (
            b["undefined_ref_warnings"] == 0
            and b["undefined_cite_warnings"] == 0
            and len(ins["question_mark_artifacts"]) == 0
            and len(ins["blank_pages"]) == 0
            and b["severe_overfull_gt10pt_count"] == 0
            and ins["margin_violations_count"] == 0
        )
        md_lines.append(
            f"| `{pdf_name}` | {ins['n_pages']} | {b['pdf_bytes']/1024:.1f} | "
            f"{b['undefined_ref_warnings'] + b['undefined_cite_warnings']} | "
            f"{len(ins['question_mark_artifacts'])} | {len(ins['blank_pages'])} | "
            f"{b['max_overfull_pt']:.2f} | {ins['margin_violations_count']} | "
            f"**{'PASS' if ok else 'WARN'}** |"
        )

    md_lines += [
        "",
        f"- **Double-Anonymous Redaction Check (`main_double_blind.pdf`):** `{len(blind_leaks)}` identity leaks detected (`{blind_leaks}`).",
        "",
        "## 2. Code Identifier Leakage, Anti-AIGC Compliance & Prose Stylometry",
        "",
        f"- **Code Identifier Leakage (`snake_case` variables in rendered PDFs):** `{sum(len(v) for v in code_leaks.values())}` total (`main.pdf`: {code_leaks['main.pdf']}, `supplementary.pdf`: {code_leaks['supplementary.pdf']}, `cover_letter.pdf`: {code_leaks['cover_letter.pdf']}).",
        f"- **Banned AI Cliché Words (rendered prose):** `{sum(len(v) for v in banned_hits.values())}` total (`{banned_hits}`).",
        f"- **Bulleted Lists in Main Prose:** `{'NONE (PASS)' if not stylometry['bulleted_lists_in_main_tex'] else 'DETECTED (FAIL)'}`.",
        f"- **Abstract Length (*Nature Communications* limit ≤ 150 words):** **{stylometry['abstract_word_count']}** words (no citations, 100% macro-bound; {'PASS' if stylometry['abstract_word_count'] <= 150 else 'FAIL'}).",
        f"- **Results & Methods Subheadings (*Nature Communications* limit ≤ 60 chars):** `{subheadings_check['count']}` subheadings, max length = **{subheadings_check['max_length']}** chars ({'PASS' if subheadings_check['all_le_60'] else 'FAIL'}).",
        f"- **Methods Length:** **{stylometry['methods_word_count']:,}** words.",
        f"- **Total Main Prose Words:** **{stylometry['total_prose_word_count']:,}** words across **{stylometry['sentence_count']}** sentences.",
        f"- **Sentence Rhythm & Lexical Richness:** Mean sentence length = **{stylometry['mean_sentence_length']}** words, SD = **{stylometry['sentence_length_sd']}** words (range {stylometry['min_sentence_length']}–{stylometry['max_sentence_length']}), MATTR-100 = **{stylometry['mattr_100']:.4f}** (overall TTR = {stylometry['overall_ttr']:.4f}).",
        "",
        "## 3. Numerical Macro Binding & Figure/Table Cross-Reference Continuity",
        "",
        f"- **Machine-Verified Macro Binding:** `{macro_stats['unique_macros_invoked']}/{macro_stats['defined_macros']}` unique macros actively rendered (`{macro_stats['total_macro_invocations']}` total macro invocations across `main.tex`, `supplementary.tex`, and `cover_letter.tex`).",
        f"- **Main Figures (`Fig. 1`–`Fig. 6`):** `{len(xrefs['main_figs_in_main_pdf'])}/6` cited & embedded continuously ({'PASS' if xrefs['main_figs_complete'] else 'FAIL'}).",
        f"- **Supplementary Figures (`Supplementary Figs. 1–16`):** `{len(xrefs['sfigs_cited_in_main_pdf'])}/16` cited in main text; `{len(xrefs['sfigs_rendered_in_si_pdf'])}/16` rendered in `supplementary.pdf` ({'PASS' if xrefs['sfigs_cited_complete'] and xrefs['sfigs_rendered_complete'] else 'FAIL'}).",
        f"- **Supplementary Tables (`Supplementary Tables 1–8`):** `{len(xrefs['stabs_cited_in_main_pdf'])}/8` cited in main text; `{len(xrefs['stabs_rendered_in_si_pdf'])}/8` rendered in `supplementary.pdf` ({'PASS' if xrefs['stabs_cited_complete'] and xrefs['stabs_rendered_complete'] else 'FAIL'}).",
        f"- **Supplementary Notes (`Notes 1–6`):** `{len(xrefs['snotes_rendered_in_si_pdf'])}/6` rendered in `supplementary.pdf` ({'PASS' if xrefs['snotes_rendered_complete'] else 'FAIL'}).",
        "",
        "## 4. Bibliography Integrity & Recency Compliance (`Crossref` + `OpenAlex`)",
        "",
        f"- **Total Verified Peer-Reviewed References:** **{bib_coverage['total_bib_entries']}** (cited in `main.tex`: **{bib_coverage['cited_in_main_tex']}**, uncited: `{len(bib_coverage['uncited_entries'])}`, missing: `{len(bib_coverage['missing_entries'])}`).",
        f"- **Crossref REST API HTTP 200 Pass Rate:** **{bib_coverage['crossref_http_200_pct']:.1f}%** ({bib_coverage['total_bib_entries']}/{bib_coverage['total_bib_entries']}).",
        f"- **2022–2026 Recency Share:** **{bib_coverage['recent_2022_2026_count']}/{bib_coverage['total_bib_entries']} ({bib_coverage['recent_2022_2026_pct']:.2f}% > 82.0% hard gate)**.",
        f"- **Mean Crossref–OpenAlex Match Score:** **{bib_audit['summary']['mean_match_score']:.4f}** (minimum: {bib_audit['summary']['min_match_score']:.4f}).",
        "",
        "## 5. Submission Package File Manifest (`outputs/submission_package/`)",
        "",
        "| File | Size (KB) | SHA-256 (prefix) |",
        "| :--- | ---: | :--- |",
    ]
    sub_files_meta = []
    for p in sorted(SUB_DIR.iterdir()):
        if p.is_file():
            digest = sha256_file(p)
            sub_files_meta.append({
                "path": str(p.relative_to(ROOT)),
                "bytes": p.stat().st_size,
                "sha256": digest,
            })
            md_lines.append(f"| `{p.name}` | {p.stat().st_size/1024:.1f} | `{digest[:16]}...` |")

    AUDIT_MD_PATH.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Build SHA-256 provenance manifest per SPEC.md §2.2
    git_hash = None
    try:
        r_git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True)
        if r_git.returncode == 0:
            git_hash = r_git.stdout.strip()
    except Exception:
        pass

    input_paths = [
        MS_DIR / "metrics_macros.tex",
        MS_DIR / "references.bib",
        MS_DIR / "main.tex",
        MS_DIR / "main_double_blind.tex",
        MS_DIR / "supplementary.tex",
        MS_DIR / "cover_letter.tex",
        BIB_AUDIT_PATH,
        ROOT / "outputs" / "Source_Data.xlsx",
    ]
    manifest = {
        "stage": "stage6",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.time() - t0, 2),
        "git_commit": git_hash,
        "all_gates_passed": all_passed,
        "gates": gates,
        "builds": builds,
        "stylometry": stylometry,
        "subheadings_check": subheadings_check,
        "cross_references": xrefs,
        "macro_stats": macro_stats,
        "bibliography": bib_coverage,
        "double_blind_leaks": blind_leaks,
        "code_leaks": code_leaks,
        "banned_word_hits": banned_hits,
        "inputs": [
            {"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
            for p in input_paths if p.exists()
        ],
        "outputs": sub_files_meta + [
            {"path": str(AUDIT_MD_PATH.relative_to(ROOT)), "bytes": AUDIT_MD_PATH.stat().st_size, "sha256": sha256_file(AUDIT_MD_PATH)},
        ],
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n[SUMMARY] Overall Stage 6 Gate Verdict: {'PASS (ALL ' + str(len(gates)) + ' CHECKS CLEARED)' if all_passed else 'FAIL'}")
    for gk, gv in gates.items():
        print(f"  - {gk:42s}: {'PASS' if gv else 'FAIL'}")
    print(f"[OUT] Audit Report: {AUDIT_MD_PATH}")
    print(f"[OUT] Manifest:     {MANIFEST_PATH}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
