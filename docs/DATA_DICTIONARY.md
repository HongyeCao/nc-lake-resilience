# Data Dictionary — Derived Parquet Panels & `Source_Data.xlsx`

Generated automatically (UTC): `2026-12-18T05:43:31.355091+00:00`.

## Part 1: Core Derived Parquet Tables (`data_proc/` & `outputs/review_rectification/cache/`)

| Table Path | Rows | Columns | Primary Key & Description |
| :--- | ---: | ---: | :--- |
| `data_proc/stage1_global_lakes.parquet` | 3,579 | 79 | Global lake universe attributes (HydroLAKES + LakeATLAS + pure-water core geometry) |
| `data_proc/stage4_cmip6_ensemble_metrics.parquet` | 177,950 | 59 | 10-GCM Delta-bias-corrected NEX-GDDP-CMIP6 lake projections (5 period-scenarios × 10 GCMs × 3,559 lakes) |
| `data_proc/stage_r2_hurdle_lakes.parquet` | 3,559 | 28 | Per-lake Two-Stage Hurdle RMST-45 burdens & R1/R2/SSP2-4.5 scenario offsets |
| `outputs/review_rectification/cache/r1_mod11a2_lswt_8day.parquet` | 3,338,805 | 3 | GEE MODIS/061/MOD11A2 8-day daytime LSWT retrievals (3,338,805 obs, 3,461 lakes) |
| `outputs/review_rectification/cache/r1_panel_a_enriched.parquet` | 268,580 | 169 | Panel A enriched with visible clarity, MOD11A2 LSWT, and LakeATLAS covariates |
| `outputs/review_rectification/cache/r1_panel_b_enriched.parquet` | 18,258 | 257 | Panel B enriched with visible clarity, MOD11A2 LSWT, and 5-deg spatial block IDs |

### Standard Physical Units & Key Variable Definitions

| Field / Pattern | Physical Unit | Definition |
| :--- | :--- | :--- |
| `Hylak_id` | integer ID | Unique HydroLAKES v1.0 lake identifier |
| `core_lon`, `core_lat` | degrees (°E, °N) | WGS84 centroid of `-500 m` inward-buffered pure-water core (`JRC >= 80%`) |
| `Lake_area`, `core_area_km2` | `km²` | Total lake polygon area and verified pure-water core area |
| `Vol_total`, `vol_km3` | `10⁶ m³` / `km³` | Total lake storage volume (`vol_km3 = Vol_total / 1000`) |
| `Depth_avg`, `Elevation` | `m` | Mean lake depth and water-surface elevation above sea level |
| `Res_time` | `days` | Hydraulic residence time (LakeATLAS / HydroLAKES) |
| `t_warmest_mo_c`, `t_ann_c` | `°C` | Warmest-month and annual-mean catchment air temperature climatology |
| `lswt_c`, `lswt_warm_c` | `°C` | MODIS `MOD11A2` daytime lake surface water temperature (`0.02 * DN - 273.15`) |
| `p3d_mm`, `p_ante14_mm` | `mm` | 3-day storm cumulative rainfall and antecedent 14-day cumulative rainfall |
| `ws_nat_veg_frac`, `ws_crop_urb` | fraction `[0, 1]` | HydroSHEDS-routed upstream natural vegetation and cropland+urban cover fractions |
| `delta_zsd_vis_star`, `mean_d_lag_vis_twfe` | dimensionless ratio | Relative pure-visible Secchi clarity anomaly `(Z_SD - μ_lake,mo) / μ_lake,mo` (`16–45 d` lag) |
| `z_R_red`, `z_green_peak` | z-score (`SD`) | Standardized lake-month anomalies of red particulate reflectance & green-peak algal height |
| `weibull_tr`, `lognormal_tr` | time ratio (`TR`) | Stage 2 AFT recovery time ratio (`>1` indicates prolonged turbidity recovery) |
| `cond_delta_tau50_days` | `days` | Stage 2 conditional median recovery prolongation given initial shock (`ΔZ* < -0.10`) |
| `uncond_delta_E_days` | `days / storm` | Two-stage unconditional expected turbid-day increment `ΔE = P(shock)·RMST_45 (Cmp − Iso)` |
| `hurdle_*_k`, `avoided_*` | `10³ lake-days / dec` or `lake-days / dec` | Event-integrated two-stage hurdle recovery burden (`N · P(shock) · RMST_45`) |

## Part 2: Complete `outputs/Source_Data.xlsx` Sheet & Column Directory (32 Sheets)

| Sheet Name | Rows | Columns | Column Fields |
| :--- | ---: | ---: | :--- |
| `Fig1a` | 3,551 | 11 | `Hylak_id`, `core_lon`, `core_lat`, `Continent`, `koppen_major`, `n_storms_total`, `share_early_pct`, `share_late_pct`, `trend_pp_per_decade`, `trend_p`, `is_sig` |
| `Fig1b` | 621 | 5 | `lat_bin_mid`, `year`, `n_storms`, `n_compound`, `compound_share_pct` |
| `Fig1c` | 23 | 8 | `year`, `n_storms`, `n_cmp_fixed`, `share_fixed_pct`, `share_detrend_pct`, `share_mov9_pct`, `share_null_circ_mean_pct`, `share_null_doy_mean_pct` |
| `Fig2a` | 3,444 | 8 | `Hylak_id`, `core_lon`, `core_lat`, `Continent`, `koppen_major`, `t_warmest_mo_c`, `n_pairs`, `mean_d_lag_vis_twfe` |
| `Fig2_zonal` | 123 | 5 | `lat_deg`, `mean_lag_vis`, `ci95_lo`, `ci95_hi`, `eff_n` |
| `Fig2b_bins` | 10 | 4 | `x`, `y`, `se`, `n` |
| `Fig2b_curves` | 120 | 4 | `temp_c`, `air_linear_fit`, `air_ci95_lo`, `air_ci95_hi` |
| `Fig2c` | 9 | 5 | `specification`, `slope_per_degC`, `ci95_lo`, `ci95_hi`, `p_value` |
| `Fig3a` | 3,409 | 7 | `Hylak_id`, `core_lon`, `core_lat`, `mean_d_lag_z_R_red`, `mean_d_lag_z_green_peak`, `bivar_ix`, `bivar_iy` |
| `Fig3b` | 3 | 11 | `window`, `secchi_events`, `secchi_lakes`, `secchi_twfe`, `secchi_se`, `chla_twfe`, `chla_se`, `triple_events`, `triple_lakes`, `tss_twfe`, `tss_se` |
| `Fig3c` | 6 | 6 | `contrast`, `n_windows`, `coef`, `ci95_lo`, `ci95_hi`, `p_value` |
| `Fig4a` | 3,444 | 7 | `Hylak_id`, `core_lon`, `core_lat`, `t_warmest_mo_c`, `ws_nat_veg_frac`, `lake_type_label`, `mean_d_lag_vis_twfe` |
| `Fig4b_surface` | 1,718 | 3 | `t_warmest_mo_c`, `ws_nat_veg_pct`, `lag_vis_masked` |
| `Fig4c` | 480 | 3 | `regime_group`, `day`, `weibull_surv` |
| `Fig4d` | 6 | 10 | `regime`, `weibull_tr`, `tr_boot500_ci95_lo`, `tr_boot500_ci95_hi`, `cond_delta_tau50_days`, `cond_boot500_ci95_lo`, `cond_boot500_ci95_hi`, `uncond_delta_E_days`, `uncond_boot500_ci95_lo`, `uncond_boot500_ci95_hi` |
| `Fig5a` | 3,559 | 9 | `Hylak_id`, `core_lon`, `core_lat`, `Continent`, `Elevation`, `vol_km3`, `trajectory_class`, `flip_prob_ssp245_end`, `flip_prob_ssp585_end` |
| `Fig5b` | 2 | 5 | `scenario`, `persistent_warm`, `hc_ge8`, `moderate_5to7`, `remaining_cold_lt5` |
| `Fig5c` | 18 | 6 | `lat_idx`, `elev_idx`, `n_cold`, `k_hc`, `pct_hc_flip`, `lat_band` |
| `Fig6a` | 1,698 | 11 | `Hylak_id`, `core_lon`, `core_lat`, `Continent`, `is_reservoir`, `Vol_total`, `dveg_r2_pp`, `avoided_all_r1_585`, `avoided_all_r2_585`, `avoided_all_mit_only`, `avoided_all_comb_245_r2` |
| `Fig6b` | 3 | 7 | `mid_year`, `ssp585_uncapped_k`, `ssp585_uncapped_p10`, `ssp585_uncapped_p90`, `ssp585_capped_k`, `ssp245_uncapped_k`, `ssp585_moving_k` |
| `Fig6c` | 6 | 6 | `Continent`, `n_target`, `vol_km3`, `r2_alone_pct`, `mit_alone_pct`, `combined_offset_pct` |
| `SI_Lineage_Funnel` | 14 | 4 | `stage`, `n_lakes`, `n_rows_or_events`, `note` |
| `SI_6Model_Thermal` | 6 | 11 | `model`, `k_total`, `k_thermal`, `aic`, `delta_aic`, `bic`, `delta_bic`, `cv_5deg_rmse`, `zero_crossing_c`, `zc_boot5deg_lo`, `zc_boot5deg_hi` |
| `SI_LSWT_Size_Audit` | 5 | 9 | `subset`, `n_lakes`, `n_pairs_slope`, `median_core_km2`, `preheat_m20_m10_c`, `preheat_m16_m10_c`, `lswt_slope_per_degC`, `lswt_slope_se_5deg`, `lswt_slope_p_5deg` |
| `SI_4State_NonOverlap` | 9 | 12 | `spec`, `n_windows`, `min_gap_d`, `beta_HW`, `p_HW_5deg`, `beta_Rain`, `p_Rain_5deg`, `interaction_I`, `I_ci95_lo`, `I_ci95_hi`, `p_I_5deg`, `mde_80pct_5deg` |
| `SI_NearYear_Rematch` | 5 | 10 | `scheme`, `n_pairs`, `match_rate_pct`, `n_lakes`, `warm_abc_twfe`, `warm_abc_twfe_p`, `warm_abc_no_yrfe`, `warm_abc_no_yrfe_p`, `thermal_slope`, `thermal_slope_p` |
| `SI_OOF_Event_Error` | 11 | 11 | `group`, `stratum`, `coef`, `se`, `t`, `p`, `n_events`, `n_lakes`, `n_cmp`, `ci95_lo`, `ci95_hi` |
| `SI_Chla_Boot_Atten` | 4 | 9 | `pathway`, `n_events`, `n_lakes`, `beta_unadj`, `beta_adj`, `indirect_effect`, `attenuation_pct`, `boot_ci95_lo_pct`, `boot_ci95_hi_pct` |
| `SI_Reservoir_PSM` | 6 | 3 | `covariate`, `smd_before_psm`, `smd_after_psm` |
| `SI_Hurdle_Boot500` | 13 | 15 | `stratum`, `n_s2_events`, `n_lakes`, `weibull_tr`, `tr_boot500_lo`, `tr_boot500_hi`, `p_boot500`, `cond_delta_tau50_d`, `cond_boot500_lo`, `cond_boot500_hi`, `uncond_delta_E_d`, `uncond_boot500_lo`, `uncond_boot500_hi`, `uncond_p_boot500`, `lognormal_tr` |
| `SI_CMIP6_Crossing` | 20 | 8 | `boundary_model`, `period`, `thresh_med_c`, `n_crossing_med`, `p10`, `p90`, `area_km2_med`, `vol_km3_med` |
| `SI_Hurdle_Burdens` | 35 | 7 | `period`, `metric`, `median_1e3_lakedays_dec`, `p10_1e3`, `p90_1e3`, `median_of_ratios`, `ratio_of_medians` |
