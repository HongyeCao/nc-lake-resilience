# Reproducibility Guide & Software Provenance

## 1. Computational Environment

All tabular analytics, matching, econometric regressions, whole-lake block bootstraps, CMIP6 propagations, and publication figure renderings run on a single Linux workstation (16–32 GB RAM) inside the pinned conda environment `lake_nc` (`Python 3.11`, `DuckDB`, `Polars`, `NumPy`, `SciPy`, `statsmodels`, `lifelines`, `Cartopy`, `Matplotlib`, `PyMuPDF`, `tectonic`).

```bash
conda env create -f env/environment.yml
conda activate lake_nc
```

### Pinned `env/environment.yml`
```yaml
name: lake_nc
channels:
  - conda-forge
  - defaults
dependencies:
  - _openmp_mutex=4.5
  - brotli=1.2.1
  - brotli-bin=1.2.1
  - bzip2=1.0.8
  - c-ares=1.34.9
  - ca-certificates=2026.11.20
  - cairo=1.18.6
  - cartopy=0.26.0
  - certifi=2026.11.20
  - contourpy=1.3.3
  - cycler=0.12.1
  - font-ttf-dejavu-sans-mono=2.37
  - font-ttf-inconsolata=3.000
  - font-ttf-source-code-pro=2.038
  - font-ttf-ubuntu=0.83
  - fontconfig=2.18.4
  - fonts-conda-ecosystem=1
  - fonts-conda-forge=1
  - fonttools=4.69.1
  - freetype=2.15.0
  - fribidi=1.0.18
  - geos=3.15.1
  - graphite2=1.3.15
  - harfbuzz=15.2.0
  - icu=79.1
  - keyutils=1.6.3
  - kiwisolver=1.5.1
  - krb5=1.22.3
  - lcms2=2.20
  - ld_impl_linux-64=2.46.1
  - lerc=4.3.0
  - libblas=3.11.0
  - libbrotlicommon=1.2.1
  - libbrotlidec=1.2.1
  - libbrotlienc=1.2.1
  - libcblas=3.11.0
  - libcurl=8.23.0
  - libdeflate=1.26
  - libedit=3.1.20260512
  - libev=4.33
  - libexpat=2.11.0
  - libffi=3.7.0
  - libfreetype=2.15.0
  - libfreetype6=2.15.0
  - libgcc=16.2.0
  - libgfortran=16.2.0
  - libgfortran5=16.2.0
  - libglib=2.90.2
  - libgomp=16.2.0
  - libharfbuzz=15.2.0
  - libharfbuzz-devel=15.2.0
  - libiconv=1.18
  - libjpeg-turbo=3.2.1
  - liblapack=3.11.0
  - liblzma=5.8.5
  - libnghttp2=1.71.0
  - libnsl=2.0.1
  - libopenblas=0.3.34
  - libpng=1.6.59
  - libpsl=0.23.1
  - libpython=3.11.18
  - libraqm=0.11.0
  - libsqlite=3.55.0
  - libssh2=1.11.1
  - libstdcxx=16.2.0
  - libtiff=4.7.2
  - libuuid=2.42.4
  - libwebp-base=1.6.0
  - libxcb=1.17.0
  - libxcrypt=4.4.38
  - libzlib=1.3.2
  - matplotlib-base=3.11.2
  - munkres=1.1.4
  - ncurses=6.6
  - numpy=2.4.6
  - openjpeg=2.5.4
  - openssl=3.6.5
  - packaging=26.4
  - pcre2=10.49
  - pillow=13.0.0
  - pip=26.3.1
  - pixman=0.46.4
  - proj=9.8.1
  - pthread-stubs=0.4
  - pyparsing=3.3.4
  - pyproj=3.7.2
  - pyshp=3.2.0
  - python=3.11.18
  - python-dateutil=4.0.0
  - python-tzdata=2026.6
  - python_abi=3.11
  - qhull=2020.2
  - readline=8.3
  - setuptools=84.2.1
  - shapely=2.2.0
  - sqlite=3.55.0
  - tectonic=0.17.0
  - tk=8.6.13
  - tzdata=2026e
  - unicodedata2=18.0.0
  - wheel=0.48.0
  - xorg-libice=1.1.2
  - xorg-libsm=1.2.6
  - xorg-libx11=1.8.14
  - xorg-libxau=1.0.12
  - xorg-libxdmcp=1.1.5
  - xorg-libxext=1.3.7
  - xorg-libxrender=0.9.13
  - zlib=1.3.2
  - zlib-ng=2.3.3
  - zstd=1.5.7
  - pip:
      - autograd==1.9.1
      - autograd-gamma==0.5.0
      - cffi==2.1.1
      - charset-normalizer==3.5.3
      - cryptography==51.0.1
      - duckdb==2.0.1
      - earthengine-api==1.7.57
      - et-xmlfile==2.0.0
      - flatbuffers==26.12.11
      - formulaic==1.2.2
      - google-api-core==2.46.2
      - google-api-python-client==2.204.1
      - google-auth==2.63.7
      - google-auth-httplib2==0.4.4
      - google-cloud-core==2.9.2
      - google-cloud-storage==3.18.2
      - google-crc32c==1.9.1
      - google-resumable-media==2.11.1
      - googleapis-common-protos==1.76.0
      - httplib2==0.32.1
      - idna==3.22
      - interface-meta==2.0.1
      - lifelines==0.30.3
      - narwhals==2.31.0
      - networkx==3.6.1
      - onnxruntime==1.32.0
      - openpyxl==3.1.5
      - opentelemetry-api==1.46.1
      - pandas==2.3.3
      - patsy==1.0.3
      - polars==2.2.0
      - polars-runtime-32==2.2.0
      - proto-plus==1.29.0
      - protobuf==7.37.0
      - psutil==7.2.2
      - pyarrow==26.0.1
      - pyasn1==0.6.5
      - pyasn1-modules==0.4.2
      - pycparser==3.12
      - pymupdf==2.2
      - pymupdf-layout==2.2
      - pymupdf4llm==2.2
      - pytz==2026.6
      - pyyaml==6.0.5
      - requests==2.34.2
      - scipy==1.17.1
      - statsmodels==0.15.0
      - tabulate==0.10.0
      - tqdm==4.70.2
      - typing-extensions==4.16.0
      - uritemplate==4.2.0
      - urllib3==2.8.1
      - wrapt==2.5.2
prefix: /home/hong1233718/miniconda3/envs/lake_nc
```

## 2. Authoritative External Data Sources & GEE Versions

All raw datasets are publicly accessible (zero proprietary or mock data):

| Dataset | Version / GEE Asset ID | Role & Spatial/Temporal Scope | Persistent Identifier / Source |
| :--- | :--- | :--- | :--- |
| HydroLAKES | v1.0 | Lake polygons, area, depth, volume, residence time | `https://www.hydrosheds.org/products/hydrolakes` |
| LakeATLAS | v1.0 | HydroSHEDS-routed upstream land cover & HFT | `doi:10.6084/m9.figshare.19312001.v1` |
| JRC Global Surface Water | `JRC/GSW1_4/GlobalSurfaceWater` | Permanent water mask (`occurrence >= 80%`) for `-500 m` cores | Pekel et al. (2016) *Nature* |
| MODIS Terra Surface Reflectance | `MODIS/061/MOD09A1` | 500 m 8-day clear-sky surface reflectance (2002–2024) | NASA LP DAAC / GEE |
| MODIS Terra Land Surface Temp. | `MODIS/061/MOD11A2` | 1 km 8-day daytime LSWT (`LST_Day_1km`, `QC_Day` bits 0–1 `<= 1`) | NASA LP DAAC / GEE |
| ERA5-Land Daily & Monthly | `ECMWF/ERA5_LAND/DAILY_AGGR` | Catchment daily `Tmax`, `P`, and monthly `LMLT` (2002–2024) | Copernicus CDS / GEE |
| AquaSat | v1.0 (2019) | North American in-situ Secchi, Chl-a, TSS calibration & pilot | `doi:10.6084/m9.figshare.8139362.v1` |
| GLORIA | v1.0 (2023) | Independent cross-continental optical validation (`87` non-NA lakes) | `doi:10.1594/PANGAEA.948492` |
| NASA NEX-GDDP-CMIP6 | `NASA/GDDP-CMIP6` | 10 independent GCMs (1995–2014, 2041–2060, 2081–2100; SSP2-4.5/5-8.5) | Thrasher et al. (2022) *Sci. Data* |

## 3. End-to-End Pipeline Execution Order

Each stage writes a machine-verified JSON summary and SHA-256 manifest under `manifests/`. No statistical numbers are ever typed manually into LaTeX (`Parquet → JSON → manuscript/metrics_macros.tex → tectonic PDF`).

```bash
# 1. Stage 0: North American AquaSat in-situ pilot & Turnbull survival
python3 src/stage0_download.py
python3 src/stage0_prepare_panel.py
python3 src/stage0_pilot_gate.py

# 2. Stage 1: Global 3,559-lake stratification, GEE MOD09A1/ERA5 extraction & optical calibration
python3 src/stage1_select_global_lakes.py
python3 src/stage1_gee_extract.py
python3 src/stage1_insitu_enrichment.py
python3 src/stage1_audit_and_plot.py

# 3. Stage 2: Event declustering, straddling composite exclusion & 1:1 bipartite matching
python3 src/stage2_event_match.py

# 4. Stage 3 & Stage 4: Thermal/watershed modeling, survival & 10-GCM CMIP6 coupling
python3 src/stage3a_regime_diagnostic.py
python3 src/stage3b_formal_modeling.py
python3 src/stage4_cmip6_proj.py

# 5. Stage R1: Null models, GEE MOD11A2 LSWT, 4-state, PSM, hurdle RMST-45 & joint CMIP6
python3 src/stage_r1_lineage_audit.py
python3 src/stage_r1_thermal_dynamics.py
python3 src/stage_r1_causal_identification.py
python3 src/stage_r1_remote_sensing_mech.py
python3 src/stage_r1_hurdle_cmip6.py

# 6. Stage R3A: 6 P0 strict recomputations (30d non-overlap Lake×Month FE, core >=2 km² LSWT,
#    B=500 genuine whole-lake bootstrap across all 13 strata, fresh near-year rematch,
#    6-model AIC/BIC/CV comparison, strict 5-fold lake-grouped OOF error, Chl-a bootstrap CI)
python3 src/stage_r3a_final_p0_audit.py

# 7. Stage R3B: Zero-drift macro synchronization, 24 vector figures, 10 SI tables,
#    Source_Data.xlsx, release_package docs, 5 tectonic PDFs & 25-gate sign-off
python3 src/stage_r3b_update_macros.py
python3 src/stage_r3b_plot_main_figs.py
python3 src/stage_r3b_plot_si_and_tables.py
python3 src/stage_r3b_build_and_audit.py
```

## 4. Typical Runtimes (Single Workstation)

- `stage_r3a_final_p0_audit.py` (including `B = 500` whole-lake block bootstraps across 13 strata + global continuous AFT): `~10.8 min`
- `stage_r3b_plot_main_figs.py` (6 full-width Equal-Earth vector figures + Turnbull curves + PyMuPDF audit): `~51 s`
- `stage_r3b_plot_si_and_tables.py` (18 SI vector figures + 10 LaTeX SI tables): `~5 min`
- `stage_r3b_build_and_audit.py` (5 `tectonic` PDF builds + `Source_Data.xlsx` + 25 hard acceptance gates): `~35 s`
