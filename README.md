[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25386658.svg)](https://doi.org/10.5281/zenodo.25386658) [![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25386865.svg)](https://doi.org/10.5281/zenodo.25386865)

# Thermal legacies shape global lake clarity recovery after extreme rainstorms

Official reproducible code, statistical pipeline, data dictionary, and *Nature Portfolio* Reporting Summary accompanying the manuscript:

> **Title:** *Thermal legacies shape global lake clarity recovery after extreme rainstorms*
> 
> **License:** MIT License (code); CC-BY-4.0 (derived summary tables and Source Data)

## Scientific Overview

This repository couples **1,357,928** ice-free pure-water MODIS Terra (`MOD09A1`) optical clarity retrievals across **3,559** globally stratified lakes and reservoirs (2002–2024; **29,899,159** complete ERA5-Land daily catchment records), **3,338,805** MODIS `MOD11A2` 8-day lake surface water temperature (LSWT) retrievals, **281,584** North American in-situ AquaSat water-quality observations (**791** lakes), and independent cross-continental GLORIA optical matchups (**87** non-North-American lakes) through **18,258** within-lake 1:1 matched storm pairs (**3,444** lakes) and **10** bias-corrected NASA NEX-GDDP-CMIP6 climate models.

### Key Verified Quantitative Results (Zero-Drift JSON-Bound)

| Analytical Dimension | Verified Metric | Uncertainty / Inference |
| :--- | :--- | :--- |
| Fixed-threshold compound storm share (2002–2024) | `4.9% → 14.3%` (`+3.35 pp/dec`) | 500-perm null reproduces `96.8%` (`P = 2.17e-6`) |
| Continuous thermal slope (Air $T_{\mathrm{warm}}$) | `-0.00403 /°C` (Davies `P = 0.197`) | $5^\circ$ block `P = 2.25e-8`; Two-way CGM `P = 5.53e-4` |
| Direct `MOD11A2` pre-storm water preheating (`0.00%` leak) | `+2.48 °C` (`+2.53 °C` fully inside `[-14,-1]` d) | Pure core `≥ 2.0 km²` (`1,654` L): `+2.12 °C`, slope `-0.00501 /°C` |
| Warm-regime 16–45 d clarity deficit (Köppen A–C) | `-0.0327` (`P = 9.83e-5`) | Fresh Panel A rematch `|Δyr| ≤ 3 yr` (`14,737` pairs): `-0.0209 (P = 0.0091)` |
| Four-state 30 d non-overlapping `Lake × Month` FE | `β_HW = -0.0268` (`P_5deg = 2.26e-7`) | Excess `I = -0.0018` (`P = 0.773`, `MDE_80 = 0.0173`, `n = 211,215`) |
| Strict 5-fold lake-grouped OOF event error (`154` L, `7,629` ev.) | `RMSE = 0.257`, `r = 0.334` | Diff. bias `+0.0109 [-0.0183, +0.0401]` (`P = 0.463`) |
| Same-day in-situ `Chl-a` statistical attenuation (`20,693` ev.) | `49.0%` | 1,000-rep whole-lake boot 95% CI `[24.5%, 96.8%]` |
| Warm two-stage hurdle recovery (`B = 500` whole-lake boot) | Cond. `Δτ50 = +2.20 d`; Uncond. `ΔE = +1.51 d/storm` | Cond. `[+1.64, +2.80]`; Uncond. `[+1.16, +1.87]` (`P = 1.58e-16`) |
| SSP5-8.5 empirical boundary crossing (2081–2100) | BIC-opt. Linear `874` `[567–1,379]` (`1,273 km³`) | AIC-opt. Spline-4 `840` `[587–1,214]` (`1,945 km³`) |
| Uncapped hurdle burden & combined scenario sensitivity | `10.3k → 139.2k` lake-days/dec (`14.13×`) | SSP2-4.5 + R2 combined offset `56.7%` (no super-additivity, `NS`) |

## Repository Structure

```text
.
├── env/environment.yml                     # Pinned conda environment (Python 3.11 + tectonic)
├── src/                                    # End-to-end zero-mock-data pipeline (Stages 0–R3B)
│   ├── stage0_*.py                         # North American AquaSat pilot & survival validation
│   ├── stage1_*.py                         # Global 3,559-lake selection, GEE MOD09A1/ERA5 extraction & calibration
│   ├── stage2_event_match.py               # Declustering, straddling exclusion & 1:1 Mahalanobis matching
│   ├── stage3a_regime_diagnostic.py        # Thermal & watershed regime diagnostics
│   ├── stage3b_formal_modeling.py          # TWFE, GAMM, 12-spec sensitivity, interval-censored AFT
│   ├── stage4_cmip6_proj.py                # 10-GCM NEX-GDDP-CMIP6 delta bias-correction & scenarios
│   ├── stage_r1_*.py                       # Null models, MOD11A2 LSWT, 4-state, PSM, hurdle & CMIP6
│   ├── stage_r3a_final_p0_audit.py         # 6 P0 strict recomputations (B=500 boot, OOF, 30d non-overlap)
│   └── stage_r3b_*.py                      # Zero-drift macro sync, 24 vector figures, 10 SI tables, 25-gate build
├── manuscript/                             # Zero-drift LaTeX source (main, SI, cover letter, macros, bib)
├── outputs/submission_package/             # Compiled PDFs, Source_Data.xlsx, Crossref-verified references.bib
├── manifests/                              # SHA-256 provenance manifests for every pipeline stage
└── release_package/                        # README, REPRODUCIBILITY, DATA_DICTIONARY & Reporting Summary
```

## Quickstart Verification

See [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) for full end-to-end instructions, [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md) for physical units and field definitions across derived Parquet files and `Source_Data.xlsx`, and [`Nature_Reporting_Summary_Draft.md`](Nature_Reporting_Summary_Draft.md) for the pre-filled *Nature Portfolio* Reporting Summary.
