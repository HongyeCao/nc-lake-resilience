#!/usr/bin/env python3
"""
Stage R3B — Module R3B.1: Zero-Drift Statistical Summary & LaTeX Macro Synchronization
======================================================================================
Reads outputs/final_audit/stage_r3a_audit_stats.json + outputs/stats_summary.json,
merges all Stage R3A strict recomputation results into outputs/stats_summary.json,
and regenerates purely alphabetic camelCase macros in manuscript/metrics_macros.tex
with ZERO hand-typed statistical numbers.

Key strict replacements enforced:
  1. Two-stage hurdle unconditional burden increment: replaces legacy +1.69 d hybrid
     with true RMST-45 Delta E = +1.51 d/storm [B=500 whole-lake boot 95% CI +1.16, +1.87;
     P = 1.58e-16], clearly separated from Stage 2 conditional Delta tau50 = +2.20 d
     [+1.64, +2.80]. Updates all 13 survival strata & global continuous AFT parameters
     to B=500 genuine whole-lake bootstrap CIs & P-values, and exports exact sample funnel
     (224,473 -> 109,932 [48.97%] -> -7,684 [-6,658 single-obs, -1,026 no follow-up] -> 102,248).
  2. Strict 5-fold lake-grouped OOF remote-sensing event error (n = 7,629 active ice-free
     storms, 154 lakes, RMSE = 0.257, r = 0.334, diff bias = +0.0109 [-0.0183, +0.0401],
     P = 0.463) and whole-lake bootstrap 95% CI [24.5%, 96.8%] for same-day Chl-a
     49.0% deficit attenuation (plus triple-intersection CIs).
  3. 30-day strictly non-overlapping Lake x Month FE four-state results (n = 211,215,
     beta_HW = -0.0268, I = -0.0018, MDE_80 = 0.0173; baseline MDE_80 = 0.0165),
     Panel A fresh |Delta yr| <= 3 yr rematch (14,737 pairs, 77.8% match rate, warm A-C
     TWFE = -0.0209, P = 0.0091, slope = -0.00327/C, P = 6.80e-8), large pure-water core
     (>= 2.0 km^2, 1,654 lakes) MOD11A2 preheating & slope (-0.00501/C), unrounded historical
     uncapped hurdle burden fix (10.2517k -> 10.3k), and dual-track CMIP6 boundary crossings
     (BIC-optimal linear 874 [567-1,379] lakes, 1,273 km^3 vs Spline-4 840 [587-1,214] lakes,
     1,945 km^3).
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
MS_DIR = ROOT / "manuscript"
STATS_SUMMARY_PATH = OUTPUTS / "stats_summary.json"
R3A_STATS_PATH = OUTPUTS / "final_audit" / "stage_r3a_audit_stats.json"
MACROS_OUT = MS_DIR / "metrics_macros.tex"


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


def parse_existing_macros(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", ln.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def main() -> None:
    assert R3A_STATS_PATH.exists(), f"Missing {R3A_STATS_PATH}"
    assert STATS_SUMMARY_PATH.exists(), f"Missing {STATS_SUMMARY_PATH}"
    assert MACROS_OUT.exists(), f"Missing {MACROS_OUT}"

    ss = json.loads(STATS_SUMMARY_PATH.read_text(encoding="utf-8"))
    r3a = json.loads(R3A_STATS_PATH.read_text(encoding="utf-8"))

    # Merge Stage R3A audit into stats_summary.json
    ss["stage_r3b_updated_utc"] = datetime.now(timezone.utc).isoformat()
    ss["stage_r3a_final_p0_audit"] = r3a
    STATS_SUMMARY_PATH.write_text(json.dumps(ss, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[R3B.1] Merged Stage R3A audit stats into {STATS_SUMMARY_PATH}", flush=True)

    # Load existing macros to preserve non-R3A keys cleanly
    macros = parse_existing_macros(MACROS_OUT)

    a1 = r3a["audit1_four_state_decomposition"]
    a2 = r3a["audit2_mod11a2_lswt"]
    a3 = r3a["audit3_hurdle_and_bootstrap"]
    a4 = r3a["audit4_lineage_caliper_ensemble"]
    a5 = r3a["audit5_models_cmip6_oof"]

    # Shortcuts
    fs_base = a1["robustness_specifications"]["0_Baseline_R1_3_Exact"]
    fs_nonov = a1["robustness_specifications"]["2_NonOverlap_Lag30d_LakeMonthFE"]
    fs_ultra = a1["robustness_specifications"]["6_UltraStrict_Clean_NonOverlap_Full60d_LakeMonthFE"]
    fs_groups = a1["group_definitions_and_counts_warm_tge14_75"]

    lswt_prim = a2["composite_leakage_audit"]["R1_2_Primary_StrictNonLeak_m20_to_m10"]
    lswt_ultra = a2["composite_leakage_audit"]["UltraStrict_FullyInside_Pre14d_m16_to_m10"]
    lswt_all = a2["shoreline_mixing_size_sensitivity"]["All_Lakes"]
    lswt_core2 = a2["shoreline_mixing_size_sensitivity"]["PureCore_ge_2km2"]
    lswt_area10 = a2["shoreline_mixing_size_sensitivity"]["LakeArea_ge_10km2"]
    lswt_core5 = a2["shoreline_mixing_size_sensitivity"]["PureCore_ge_5km2"]

    funnel_h = a3["sample_funnel_reconciliation"]
    cont_aft = a3["global_continuous_aft_lake_boot_500"]["params"]
    strata = a3["strata_hurdle_and_survival_lake_boot_500"]

    s_insitu = strata["InSitu_AquaSat_Stage0"]
    s_glob = strata["Global_All"]
    s_warm = strata["Warm_Twarm_ge1475"]
    s_wtstar = strata["Warm_TgeTstar"]
    s_wabc = strata["Warm_Temp_ABC"]
    s_trop = strata["Koppen_A_Tropical"]
    s_dist = strata["Disturbed_natveg_lt70"]
    s_wdist = strata["Warm_Twarm_ge1475_Disturbed_lt70"]
    s_res = strata["Reservoirs_All"]
    s_wres = strata["Reservoirs_Warm_Twarm_ge1475"]
    s_cold = strata["Cold_Twarm_lt1475_Intact_ge85"]
    s_polar = strata["Koppen_E_Polar_Alpine"]
    s_cens = strata["Warm_CensoredAtNextStorm"]

    obs_f = a4["observation_funnel_reuse_and_truncation"]
    ny_rec = a4["near_year_caliper_reconciliation"]
    ens_ar = a4["ensemble_summary_arithmetic"]

    six_m = a5["six_model_functional_form_comparison"]
    cmip_c = a5["cmip6_crossing_linear_vs_spline4"]
    oof = a5["remote_sensing_oof_independence_audit"]
    med = a5["chla_mediation_lake_bootstrap_1000"]

    updates: dict[str, str] = {
        # ------------------------------------------------------------------
        # 1. HURDLE ESTIMANDS, FUNNEL & GENUINE B=500 WHOLE-LAKE BOOTSTRAP
        # ------------------------------------------------------------------
        "hurdleStageOneEvents": fmt_int(funnel_h["stage1_storms_final"]),
        "hurdleStageOneDroppedNoObs": fmt_int(funnel_h["panel_a_storms_without_1_15d_obs"]),
        "hurdleStageOneShockedEvents": fmt_int(funnel_h["stage1_empirically_shocked_lt_m010"]),
        "hurdleStageOneShockRatePct": fmt_dec(funnel_h["stage1_empirical_shock_pct_1dec"], 1),
        "hurdleStageOneShockRateExactPct": fmt_dec(funnel_h["stage1_empirical_shock_pct_exact"], 2),
        "hurdleStageTwoDroppedTotal": fmt_int(funnel_h["dropped_between_stage1_shocked_and_stage2"]),
        "hurdleStageTwoDroppedSingleObs": fmt_int(funnel_h["drop_reasons_breakdown"]["only_1_post_obs_total_in_1_45d"]),
        "hurdleStageTwoDroppedNoFollowup": fmt_int(funnel_h["drop_reasons_breakdown"]["ge2_post_obs_but_zero_followup_after_first_shock"]),
        "aftGlobalEvents": fmt_int(funnel_h["stage2_interval_censored_tracked_final"]),
        "hurdleDropDoySmd": fmt_dec(funnel_h["included_vs_excluded_shocked_covariate_smd"]["doy"]["smd_inc_minus_exc"], 2, signed=True),
        "hurdleIncludedMeanDoy": fmt_dec(funnel_h["included_vs_excluded_shocked_covariate_smd"]["doy"]["included_mean"], 1),
        "hurdleExcludedMeanDoy": fmt_dec(funnel_h["included_vs_excluded_shocked_covariate_smd"]["doy"]["excluded_mean"], 1),
        "hurdleBootReps": fmt_int(a3["global_continuous_aft_lake_boot_500"]["n_boot_converged"]),

        # Global continuous Stage 2 AFT B=500 whole-lake bootstrap
        "hurdleStageTwoBootInfl": fmt_dec(cont_aft["cmp_x_twarm"]["se_inflation_factor"], 2),
        "hurdleStageTwoCmpTwarmCoef": fmt_dec(cont_aft["cmp_x_twarm"]["coef"], 5, signed=True),
        "hurdleStageTwoCmpTwarmCiLo": fmt_dec(cont_aft["cmp_x_twarm"]["ci95_lake_boot_500"][0], 5, signed=True),
        "hurdleStageTwoCmpTwarmCiHi": fmt_dec(cont_aft["cmp_x_twarm"]["ci95_lake_boot_500"][1], 5, signed=True),
        "hurdleStageTwoCmpTwarmP": fmt_p_latex(cont_aft["cmp_x_twarm"]["p_lake_boot_500"]),
        "hurdleStageTwoVegBeta": fmt_dec(cont_aft["ws_nat_veg_frac"]["coef"], 3, signed=True),
        "hurdleStageTwoVegCiLo": fmt_dec(cont_aft["ws_nat_veg_frac"]["ci95_lake_boot_500"][0], 3, signed=True),
        "hurdleStageTwoVegCiHi": fmt_dec(cont_aft["ws_nat_veg_frac"]["ci95_lake_boot_500"][1], 3, signed=True),
        "hurdleStageTwoVegP": fmt_p_latex(cont_aft["ws_nat_veg_frac"]["p_lake_boot_500"]),
        "hurdleStageTwoVegBootInfl": fmt_dec(cont_aft["ws_nat_veg_frac"]["se_inflation_factor"], 2),
        "hurdleStageTwoCmpCoef": fmt_dec(cont_aft["compound"]["coef"], 5, signed=True),
        "hurdleStageTwoCmpP": fmt_p_latex(cont_aft["compound"]["p_lake_boot_500"]),

        # Strict replacement of legacy +1.69 d hybrid -> true unconditional Delta E = +1.51 d/storm
        "hurdleUncondWarmDelayDays": fmt_dec(s_warm["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2),
        "hurdleUncondWarmDeltaEDays": fmt_dec(s_warm["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),
        "hurdleUncondWarmDeltaELo": fmt_dec(s_warm["uncond_hurdle_rmst45"]["delta_E_ci95_lake_boot"][0], 2, signed=True),
        "hurdleUncondWarmDeltaEHi": fmt_dec(s_warm["uncond_hurdle_rmst45"]["delta_E_ci95_lake_boot"][1], 2, signed=True),
        "hurdleUncondWarmDeltaEP": fmt_p_latex(s_warm["uncond_hurdle_rmst45"]["delta_E_p_lake_boot"]),
        "hurdleUncondWarmIsoDays": fmt_dec(s_warm["uncond_hurdle_rmst45"]["expected_turbid_days_iso"], 2),
        "hurdleUncondWarmCmpDays": fmt_dec(s_warm["uncond_hurdle_rmst45"]["expected_turbid_days_cmp"], 2),
        "hurdleUncondWarmDecompShockDays": fmt_dec(s_warm["uncond_hurdle_rmst45"]["decomp_shock_incidence_days"], 2),
        "hurdleUncondWarmDecompDurDays": fmt_dec(s_warm["uncond_hurdle_rmst45"]["decomp_conditional_duration_days"], 2),

        # Competing-risk censored at next storm (true Delta E = +1.34 d/storm; cond = +1.65 d)
        "hurdleCensoredNextStormDelayDays": fmt_dec(s_cens["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2),
        "hurdleCensoredNextStormDeltaEDays": fmt_dec(s_cens["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),
        "hurdleCensoredNextStormDeltaELo": fmt_dec(s_cens["uncond_hurdle_rmst45"]["delta_E_ci95_lake_boot"][0], 2, signed=True),
        "hurdleCensoredNextStormDeltaEHi": fmt_dec(s_cens["uncond_hurdle_rmst45"]["delta_E_ci95_lake_boot"][1], 2, signed=True),
        "hurdleCensoredNextStormDeltaEP": fmt_p_latex(s_cens["uncond_hurdle_rmst45"]["delta_E_p_lake_boot"]),
        "hurdleCensoredNextStormCondDays": fmt_dec(s_cens["cond_delta_tau50_days"], 2, signed=True),
        "hurdleCensoredNextStormCondLo": fmt_dec(s_cens["cond_delta_tau50_ci95_lake_boot"][0], 2, signed=True),
        "hurdleCensoredNextStormCondHi": fmt_dec(s_cens["cond_delta_tau50_ci95_lake_boot"][1], 2, signed=True),

        # Primary Warm stratum B=500 whole-lake bootstrap
        "aftWarmTr": fmt_dec(s_warm["weibull_tr"], 3),
        "aftWarmTrLo": fmt_dec(s_warm["weibull_tr_ci95_lake_boot"][0], 3),
        "aftWarmTrHi": fmt_dec(s_warm["weibull_tr_ci95_lake_boot"][1], 3),
        "aftWarmDelayDays": fmt_dec(s_warm["cond_delta_tau50_days"], 2),
        "aftWarmDelayLo": fmt_dec(s_warm["cond_delta_tau50_ci95_lake_boot"][0], 2, signed=True),
        "aftWarmDelayHi": fmt_dec(s_warm["cond_delta_tau50_ci95_lake_boot"][1], 2, signed=True),
        "aftWarmP": fmt_p_latex(s_warm["weibull_p_lake_boot_wald"]),

        # Global All B=500 whole-lake bootstrap
        "aftGlobalTr": fmt_dec(s_glob["weibull_tr"], 3),
        "aftGlobalTrLo": fmt_dec(s_glob["weibull_tr_ci95_lake_boot"][0], 3),
        "aftGlobalTrHi": fmt_dec(s_glob["weibull_tr_ci95_lake_boot"][1], 3),
        "aftGlobalDelayDays": fmt_dec(s_glob["cond_delta_tau50_days"], 2),
        "aftGlobalDelayLo": fmt_dec(s_glob["cond_delta_tau50_ci95_lake_boot"][0], 2, signed=True),
        "aftGlobalDelayHi": fmt_dec(s_glob["cond_delta_tau50_ci95_lake_boot"][1], 2, signed=True),
        "aftGlobalP": fmt_p_latex(s_glob["weibull_p_lake_boot_wald"]),
        "aftGlobalDeltaEDays": fmt_dec(s_glob["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),
        "aftGlobalDeltaELo": fmt_dec(s_glob["uncond_hurdle_rmst45"]["delta_E_ci95_lake_boot"][0], 2, signed=True),
        "aftGlobalDeltaEHi": fmt_dec(s_glob["uncond_hurdle_rmst45"]["delta_E_ci95_lake_boot"][1], 2, signed=True),
        "aftGlobalDeltaEP": fmt_p_latex(s_glob["uncond_hurdle_rmst45"]["delta_E_p_lake_boot"]),

        # In-situ AquaSat Stage 0 B=500 whole-lake bootstrap
        "aftInsituTr": fmt_dec(s_insitu["weibull_tr"], 3),
        "aftInsituTrLo": fmt_dec(s_insitu["weibull_tr_ci95_lake_boot"][0], 3),
        "aftInsituTrHi": fmt_dec(s_insitu["weibull_tr_ci95_lake_boot"][1], 3),
        "aftInsituDelayDays": fmt_dec(s_insitu["cond_delta_tau50_days"], 2),
        "aftInsituDelayLo": fmt_dec(s_insitu["cond_delta_tau50_ci95_lake_boot"][0], 2, signed=True),
        "aftInsituDelayHi": fmt_dec(s_insitu["cond_delta_tau50_ci95_lake_boot"][1], 2, signed=True),
        "aftInsituP": fmt_p_latex(s_insitu["weibull_p_lake_boot_wald"]),

        # Tropical, Disturbed, Reservoirs, Cold Intact, Polar, Warm TgeTstar, Warm ABC
        "aftTropicalTr": fmt_dec(s_trop["weibull_tr"], 3),
        "aftTropicalTrLo": fmt_dec(s_trop["weibull_tr_ci95_lake_boot"][0], 3),
        "aftTropicalTrHi": fmt_dec(s_trop["weibull_tr_ci95_lake_boot"][1], 3),
        "aftTropicalDelayDays": fmt_dec(s_trop["cond_delta_tau50_days"], 2),
        "aftTropicalDelayLo": fmt_dec(s_trop["cond_delta_tau50_ci95_lake_boot"][0], 2, signed=True),
        "aftTropicalDelayHi": fmt_dec(s_trop["cond_delta_tau50_ci95_lake_boot"][1], 2, signed=True),
        "aftTropicalP": fmt_p_latex(s_trop["weibull_p_lake_boot_wald"]),
        "aftTropicalDeltaEDays": fmt_dec(s_trop["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),
        "aftTropicalDeltaELo": fmt_dec(s_trop["uncond_hurdle_rmst45"]["delta_E_ci95_lake_boot"][0], 2, signed=True),
        "aftTropicalDeltaEHi": fmt_dec(s_trop["uncond_hurdle_rmst45"]["delta_E_ci95_lake_boot"][1], 2, signed=True),

        "aftDisturbedTr": fmt_dec(s_dist["weibull_tr"], 3),
        "aftDisturbedTrLo": fmt_dec(s_dist["weibull_tr_ci95_lake_boot"][0], 3),
        "aftDisturbedTrHi": fmt_dec(s_dist["weibull_tr_ci95_lake_boot"][1], 3),
        "aftDisturbedDelayDays": fmt_dec(s_dist["cond_delta_tau50_days"], 2),
        "aftDisturbedDeltaEDays": fmt_dec(s_dist["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),

        "aftWarmDisturbedTr": fmt_dec(s_wdist["weibull_tr"], 3),
        "aftWarmDisturbedDelayDays": fmt_dec(s_wdist["cond_delta_tau50_days"], 2),
        "aftWarmDisturbedDeltaEDays": fmt_dec(s_wdist["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),

        "aftReservoirTr": fmt_dec(s_res["weibull_tr"], 3),
        "aftReservoirTrLo": fmt_dec(s_res["weibull_tr_ci95_lake_boot"][0], 3),
        "aftReservoirTrHi": fmt_dec(s_res["weibull_tr_ci95_lake_boot"][1], 3),
        "aftReservoirDelayDays": fmt_dec(s_res["cond_delta_tau50_days"], 2),
        "aftReservoirDelayLo": fmt_dec(s_res["cond_delta_tau50_ci95_lake_boot"][0], 2, signed=True),
        "aftReservoirDelayHi": fmt_dec(s_res["cond_delta_tau50_ci95_lake_boot"][1], 2, signed=True),
        "aftReservoirP": fmt_p_latex(s_res["weibull_p_lake_boot_wald"]),
        "aftReservoirDeltaEDays": fmt_dec(s_res["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),

        "aftWarmReservoirTr": fmt_dec(s_wres["weibull_tr"], 3),
        "aftWarmReservoirDelayDays": fmt_dec(s_wres["cond_delta_tau50_days"], 2),
        "aftWarmReservoirDeltaEDays": fmt_dec(s_wres["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),

        "aftColdIntactTr": fmt_dec(s_cold["weibull_tr"], 3),
        "aftColdIntactTrLo": fmt_dec(s_cold["weibull_tr_ci95_lake_boot"][0], 3),
        "aftColdIntactTrHi": fmt_dec(s_cold["weibull_tr_ci95_lake_boot"][1], 3),
        "aftColdIntactDelayDays": fmt_dec(s_cold["cond_delta_tau50_days"], 2),
        "aftColdIntactDelayLo": fmt_dec(s_cold["cond_delta_tau50_ci95_lake_boot"][0], 2, signed=True),
        "aftColdIntactDelayHi": fmt_dec(s_cold["cond_delta_tau50_ci95_lake_boot"][1], 2, signed=True),
        "aftColdIntactP": fmt_p_latex(s_cold["weibull_p_lake_boot_wald"]),
        "aftColdIntactDeltaEDays": fmt_dec(s_cold["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),

        "aftPolarTr": fmt_dec(s_polar["weibull_tr"], 3),
        "aftPolarDelayDays": fmt_dec(s_polar["cond_delta_tau50_days"], 2),
        "aftPolarDeltaEDays": fmt_dec(s_polar["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),

        "aftWarmTannTr": fmt_dec(s_wtstar["weibull_tr"], 3),
        "aftWarmTannDelayDays": fmt_dec(s_wtstar["cond_delta_tau50_days"], 2),
        "aftWarmTannDeltaEDays": fmt_dec(s_wtstar["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),

        "aftWarmAbcTr": fmt_dec(s_wabc["weibull_tr"], 3),
        "aftWarmAbcDelayDays": fmt_dec(s_wabc["cond_delta_tau50_days"], 2),
        "aftWarmAbcDeltaEDays": fmt_dec(s_wabc["uncond_hurdle_rmst45"]["delta_E_expected_turbid_days"], 2, signed=True),

        # ------------------------------------------------------------------
        # 2. STRICT 5-FOLD LAKE-GROUPED OOF RS ERROR & CHL-A BOOTSTRAP CI
        # ------------------------------------------------------------------
        "eventErrOverlapEvents": fmt_int(oof["overall_event_metrics"]["Strict_OOF_LakeGrouped"]["n"]),
        "eventErrOverlapLakes": fmt_int(oof["differential_bias_cmp_minus_iso_twfe"]["Strict_OOF_LakeGrouped"]["Overall"]["n_lakes"]),
        "eventErrRmse": fmt_dec(oof["overall_event_metrics"]["Strict_OOF_LakeGrouped"]["rmse"], 3),
        "eventErrPearsonR": fmt_dec(oof["overall_event_metrics"]["Strict_OOF_LakeGrouped"]["pearson_r"], 3),
        "eventErrDiffBias": fmt_dec(oof["differential_bias_cmp_minus_iso_twfe"]["Strict_OOF_LakeGrouped"]["Overall"]["coef"], 4, signed=True),
        "eventErrDiffBiasCiLo": fmt_dec(oof["differential_bias_cmp_minus_iso_twfe"]["Strict_OOF_LakeGrouped"]["Overall"]["ci95"][0], 4, signed=True),
        "eventErrDiffBiasCiHi": fmt_dec(oof["differential_bias_cmp_minus_iso_twfe"]["Strict_OOF_LakeGrouped"]["Overall"]["ci95"][1], 4, signed=True),
        "eventErrDiffBiasP": fmt_p_latex(oof["differential_bias_cmp_minus_iso_twfe"]["Strict_OOF_LakeGrouped"]["Overall"]["p"]),
        "eventErrOverlapContinentalLakes": fmt_int(oof["differential_bias_cmp_minus_iso_twfe"]["Strict_OOF_LakeGrouped"]["By_Koppen"]["D_Continental"]["n_lakes"]),

        "colocChlaMediationPct": fmt_dec(med["same_day_secchi_chla_mediation"]["pct_mediated_point"], 1),
        "colocChlaMediationCiLo": fmt_dec(med["same_day_secchi_chla_mediation"]["pct_mediated_boot_ci95"][0], 1),
        "colocChlaMediationCiHi": fmt_dec(med["same_day_secchi_chla_mediation"]["pct_mediated_boot_ci95"][1], 1),
        "colocTripleBothMedPct": fmt_dec(med["triple_secchi_chla_tss_both"]["pct_mediated_point"], 1),
        "colocTripleBothMedCiLo": fmt_dec(med["triple_secchi_chla_tss_both"]["pct_mediated_boot_ci95"][0], 1),
        "colocTripleBothMedCiHi": fmt_dec(med["triple_secchi_chla_tss_both"]["pct_mediated_boot_ci95"][1], 1),
        "colocTripleTssMedPct": fmt_dec(med["triple_secchi_chla_tss_tss_alone"]["pct_mediated_point"], 1),
        "colocTripleTssMedCiLo": fmt_dec(med["triple_secchi_chla_tss_tss_alone"]["pct_mediated_boot_ci95"][0], 1),
        "colocTripleTssMedCiHi": fmt_dec(med["triple_secchi_chla_tss_tss_alone"]["pct_mediated_boot_ci95"][1], 1),
        "colocTripleChlaMedPct": fmt_dec(med["triple_secchi_chla_tss_chla_alone"]["pct_mediated_point"], 1),
        "colocTripleChlaMedCiLo": fmt_dec(med["triple_secchi_chla_tss_chla_alone"]["pct_mediated_boot_ci95"][0], 1),
        "colocTripleChlaMedCiHi": fmt_dec(med["triple_secchi_chla_tss_chla_alone"]["pct_mediated_boot_ci95"][1], 1),

        # ------------------------------------------------------------------
        # 3. FOUR-STATE NON-OVERLAP, FRESH NEAR-YEAR REMATCH, LARGE CORE LSWT & ARITHMETIC
        # ------------------------------------------------------------------
        "fourStateBaseHwCellFiveP": fmt_p_latex(fs_base["beta_HW_cell5"]["p"]),
        "fourStateBaseInterCiLo": fmt_dec(fs_base["beta_Interaction_I_cell5"]["ci95"][0], 4, signed=True),
        "fourStateBaseInterCiHi": fmt_dec(fs_base["beta_Interaction_I_cell5"]["ci95"][1], 4, signed=True),
        "fourStateBaseMdeEighty": fmt_dec(fs_base["interaction_power_and_equivalence_cell5"]["mde_80pct_cell5"], 4),

        "fourStateNonOvEvents": fmt_int(fs_nonov["n_windows"]),
        "fourStateNonOvHwBeta": fmt_dec(fs_nonov["beta_HW_cell5"]["coef"], 4, signed=True),
        "fourStateNonOvHwCellFiveP": fmt_p_latex(fs_nonov["beta_HW_cell5"]["p"]),
        "fourStateNonOvHwCiLo": fmt_dec(fs_nonov["beta_HW_cell5"]["ci95"][0], 4, signed=True),
        "fourStateNonOvHwCiHi": fmt_dec(fs_nonov["beta_HW_cell5"]["ci95"][1], 4, signed=True),
        "fourStateNonOvRainBeta": fmt_dec(fs_nonov["beta_Rain_cell5"]["coef"], 4, signed=True),
        "fourStateNonOvRainCellFiveP": fmt_p_latex(fs_nonov["beta_Rain_cell5"]["p"]),
        "fourStateNonOvInter": fmt_dec(fs_nonov["beta_Interaction_I_cell5"]["coef"], 4, signed=True),
        "fourStateNonOvInterCiLo": fmt_dec(fs_nonov["beta_Interaction_I_cell5"]["ci95"][0], 4, signed=True),
        "fourStateNonOvInterCiHi": fmt_dec(fs_nonov["beta_Interaction_I_cell5"]["ci95"][1], 4, signed=True),
        "fourStateNonOvInterCellFiveP": fmt_p_latex(fs_nonov["beta_Interaction_I_cell5"]["p"]),
        "fourStateNonOvMdeEighty": fmt_dec(fs_nonov["interaction_power_and_equivalence_cell5"]["mde_80pct_cell5"], 4),

        "fourStateUltraCleanEvents": fmt_int(fs_ultra["n_windows"]),
        "fourStateUltraCleanHwBeta": fmt_dec(fs_ultra["beta_HW_cell5"]["coef"], 4, signed=True),
        "fourStateUltraCleanHwP": fmt_p_latex(fs_ultra["beta_HW_cell5"]["p"]),
        "fourStateUltraCleanInter": fmt_dec(fs_ultra["beta_Interaction_I_cell5"]["coef"], 4, signed=True),
        "fourStateUltraCleanInterP": fmt_p_latex(fs_ultra["beta_Interaction_I_cell5"]["p"]),

        "fourStateCountNeither": fmt_int(fs_groups["Neither_00"]["n_windows"]),
        "fourStateCountRainOnly": fmt_int(fs_groups["Rain_Only_01"]["n_windows"]),
        "fourStateCountHwOnly": fmt_int(fs_groups["HW_Only_10"]["n_windows"]),
        "fourStateCountHwRain": fmt_int(fs_groups["HW_plus_Rain_11"]["n_windows"]),

        # Panel A Fresh Near-Year Rematch (|Delta yr| <= 3 yr and <= 5 yr)
        "freshNearYearThreePairs": fmt_int(ny_rec["Fresh_Rematch_le3yr"]["n_pairs"]),
        "freshNearYearThreeLakes": fmt_int(ny_rec["Fresh_Rematch_le3yr"]["n_lakes"]),
        "freshNearYearThreeMatchRatePct": fmt_dec(ny_rec["Fresh_Rematch_le3yr"]["match_success_rate_pct_of_18937_cmp"], 1),
        "freshNearYearThreeWarmAbcCoef": fmt_dec(ny_rec["Fresh_Rematch_le3yr"]["warm_abc_twfe_with_yearFE"]["coef"], 4, signed=True),
        "freshNearYearThreeWarmAbcP": fmt_p_latex(ny_rec["Fresh_Rematch_le3yr"]["warm_abc_twfe_with_yearFE"]["p"]),
        "freshNearYearThreeSlope": fmt_dec(ny_rec["Fresh_Rematch_le3yr"]["thermal_slope_twfe"]["coef"], 5, signed=True),
        "freshNearYearThreeSlopeP": fmt_p_latex(ny_rec["Fresh_Rematch_le3yr"]["thermal_slope_twfe"]["p"]),
        "freshNearYearFivePairs": fmt_int(ny_rec["Fresh_Rematch_le5yr"]["n_pairs"]),
        "freshNearYearFiveMatchRatePct": fmt_dec(ny_rec["Fresh_Rematch_le5yr"]["match_success_rate_pct_of_18937_cmp"], 1),
        "freshNearYearFiveWarmAbcCoef": fmt_dec(ny_rec["Fresh_Rematch_le5yr"]["warm_abc_twfe_with_yearFE"]["coef"], 4, signed=True),
        "freshNearYearFiveWarmAbcP": fmt_p_latex(ny_rec["Fresh_Rematch_le5yr"]["warm_abc_twfe_with_yearFE"]["p"]),
        "freshNearYearFiveSlope": fmt_dec(ny_rec["Fresh_Rematch_le5yr"]["thermal_slope_twfe"]["coef"], 5, signed=True),
        "freshNearYearFiveSlopeP": fmt_p_latex(ny_rec["Fresh_Rematch_le5yr"]["thermal_slope_twfe"]["p"]),

        # MOD11A2 Strict Non-Leaking & Large Pure-Water Core (>= 2.0 km^2)
        "lswtTotalCachedObs": fmt_int(a2["extraction_and_qa_provenance"]["total_cached_obs"]),
        "lswtUniqueCachedLakes": fmt_int(a2["extraction_and_qa_provenance"]["unique_lakes_cached"]),
        "lswtPrimaryLeakPct": fmt_dec(lswt_prim["compound_composite_audit"]["pct_straddling_storm"], 2),
        "lswtUltraStrictPreheatC": fmt_dec(lswt_ultra["preheating_twfe_cell5"]["Global_All"]["twfe_preheat_c"], 2, signed=True),
        "lswtUltraStrictPreheatCiLoC": fmt_dec(lswt_ultra["preheating_twfe_cell5"]["Global_All"]["ci95_cell5"][0], 2),
        "lswtUltraStrictPreheatCiHiC": fmt_dec(lswt_ultra["preheating_twfe_cell5"]["Global_All"]["ci95_cell5"][1], 2),
        "lswtUltraStrictPreheatPairs": fmt_int(lswt_ultra["preheating_twfe_cell5"]["Global_All"]["n_pairs"]),
        "lswtCoreTwoLakes": fmt_int(lswt_core2["n_lakes_with_mod11a2"]),
        "lswtCoreTwoPairs": fmt_int(lswt_core2["n_pairs_slope"]),
        "lswtCoreTwoPreheatC": fmt_dec(lswt_core2["preheat_strict_m20_m10"]["coef_c"], 2, signed=True),
        "lswtCoreTwoPreheatThreeDecC": fmt_dec(lswt_core2["preheat_strict_m20_m10"]["coef_c"], 3, signed=True),
        "lswtCoreTwoUltraPreheatC": fmt_dec(lswt_core2["preheat_ultrastrict_m16_m10"]["coef_c"], 2, signed=True),
        "lswtCoreTwoSlope": fmt_dec(lswt_core2["lswt_thermal_slope"]["slope_per_degC"], 5, signed=True),
        "lswtCoreTwoSlopeCellFiveP": fmt_p_latex(lswt_core2["lswt_thermal_slope"]["p_cell5"]),
        "lswtAreaTenLakes": fmt_int(lswt_area10["n_lakes_with_mod11a2"]),
        "lswtAreaTenSlope": fmt_dec(lswt_area10["lswt_thermal_slope"]["slope_per_degC"], 5, signed=True),
        "lswtAreaTenSlopeCellFiveP": fmt_p_latex(lswt_area10["lswt_thermal_slope"]["p_cell5"]),
        "lswtCoreFiveLakes": fmt_int(lswt_core5["n_lakes_with_mod11a2"]),
        "lswtCoreFiveSlope": fmt_dec(lswt_core5["lswt_thermal_slope"]["slope_per_degC"], 5, signed=True),

        # Exact Observation Funnel Accounting (Audit 4.1)
        "nCleanNonStradAllPninetyObs": fmt_int(obs_f["exact_stepwise_funnel"]["clean_non_straddling_obs_all_p90_storms"]),
        "nDroppedPreObsZeroPost": fmt_int(obs_f["exact_stepwise_funnel"]["dropped_20204_pre_obs_of_zero_post_storms"]),
        "nDroppedZeroPostStorms": fmt_int(obs_f["exact_stepwise_funnel"]["zero_post_p90_storms_dropped"]),
        "nDroppedUnpairedLakes": fmt_int(obs_f["exact_stepwise_funnel"]["dropped_28290_obs_of_101_unpaired_lakes"]["n_unpaired_lakes"]),
        "nDroppedUnpairedLakeEvents": fmt_int(obs_f["exact_stepwise_funnel"]["dropped_28290_obs_of_101_unpaired_lakes"]["n_unpaired_events"]),
        "nDroppedUnpairedLakeObs": fmt_int(obs_f["exact_stepwise_funnel"]["dropped_28290_obs_of_101_unpaired_lakes"]["total_obs_in_unpaired_lakes"]),
        "obsReuseExactPct": fmt_dec(obs_f["obs_reuse_20_5_pct_exact"]["exact_pct"], 2),
        "truncDropExactPct": fmt_dec(obs_f["secondary_storm_truncation_24_0_pct_exact"]["exact_pct"], 2),

        # Arithmetic fix: historical uncapped hurdle burden 10,251.7 -> 10.3k (eliminates 10.25 banker's rounding)
        "hurdleBurdenHistKDays": fmt_dec(ens_ar["ratio_13_57_vs_13_65_reconciliation"]["hist_unrounded_lakedays_per_dec"] / 1000.0, 1),
        "hurdleBurdenSspFiveEightFiveEndKDays": fmt_dec(ens_ar["ratio_13_57_vs_13_65_reconciliation"]["ssp585_end_unrounded_lakedays_per_dec"] / 1000.0, 1),
        "hurdleBurdenRatOfMedSspFiveEightFiveEnd": fmt_dec(ens_ar["ratio_13_57_vs_13_65_reconciliation"]["ratio_of_unrounded_marginal_medians"], 2),
        "hurdleBurdenRatioSspFiveEightFiveEnd": fmt_dec(ens_ar["ratio_13_57_vs_13_65_reconciliation"]["median_of_per_gcm_draw_ratios"], 2),

        # Dual-track CMIP6 boundary crossing: BIC-optimal Linear & AIC-optimal Spline-4
        "jointBootLinFlipMed": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["n_flipped_median"]),
        "jointBootLinFlipLo": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["n_flipped_p10_p90"][0]),
        "jointBootLinFlipHi": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["n_flipped_p10_p90"][1]),
        "jointBootLinFlipVolMed": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["vol_km3_median"]),
        "jointBootLinFlipVolLo": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["vol_km3_p10_p90"][0]),
        "jointBootLinFlipVolHi": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["vol_km3_p10_p90"][1]),
        "jointBootLinFlipAreaMed": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["area_km2_median"]),
        "jointBootLinSspTwoFourFiveMed": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp245_end"]["n_flipped_median"]),
        "jointBootLinSspTwoFourFiveLo": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp245_end"]["n_flipped_p10_p90"][0]),
        "jointBootLinSspTwoFourFiveHi": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp245_end"]["n_flipped_p10_p90"][1]),
        "jointBootLinSspTwoFourFiveVolMed": fmt_int(cmip_c["Linear_BIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp245_end"]["vol_km3_median"]),

        "jointBootFlipSspFiveEightFiveMed": fmt_int(cmip_c["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["n_flipped_median"]),
        "jointBootFlipSspFiveEightFiveLo": fmt_int(cmip_c["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["n_flipped_p10_p90"][0]),
        "jointBootFlipSspFiveEightFiveHi": fmt_int(cmip_c["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["n_flipped_p10_p90"][1]),
        "jointBootFlipVolMed": fmt_int(cmip_c["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["vol_km3_median"]),
        "jointBootFlipVolLo": fmt_int(cmip_c["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["vol_km3_p10_p90"][0]),
        "jointBootFlipVolHi": fmt_int(cmip_c["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["vol_km3_p10_p90"][1]),
        "jointBootFlipAreaMed": fmt_int(cmip_c["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp585_end"]["area_km2_median"]),
        "jointBootFlipSspTwoFourFiveMed": fmt_int(cmip_c["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp245_end"]["n_flipped_median"]),
        "jointBootFlipSspTwoFourFiveLo": fmt_int(cmip_c["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp245_end"]["n_flipped_p10_p90"][0]),
        "jointBootFlipSspTwoFourFiveHi": fmt_int(cmip_c["Spline4_AIC_Optimal_Joint_5degBoot_x_10GCM"]["periods"]["ssp245_end"]["n_flipped_p10_p90"][1]),

        # 6-model functional form BIC gap
        "splineFourDeltaBicVsLin": fmt_dec(six_m["Spline_df4"]["delta_bic_vs_linear"], 2, signed=True),
        "splineFourDeltaAicVsLin": fmt_dec(six_m["Spline_df4"]["delta_aic_vs_linear"], 2, signed=True),
        "linearBicVal": fmt_dec(six_m["Linear"]["bic"], 1),
        "splineFourBicVal": fmt_dec(six_m["Spline_df4"]["bic"], 1),
    }

    macros.update(updates)

    # Validate purely alphabetic LaTeX macro names & verify zero legacy +1.69 or 10.2 leaks
    for k, v in macros.items():
        assert re.fullmatch(r"[A-Za-z]+", k), f"Invalid non-alphabetic macro name: {k}"
        if k == "hurdleUncondWarmDelayDays":
            assert v == "1.51", f"Expected 1.51, got {v}"
        if k == "hurdleBurdenHistKDays":
            assert v == "10.3", f"Expected 10.3, got {v}"

    lines = [
        "% ==========================================================================",
        "% AUTO-GENERATED BY Stage R3B Module R3B.1 — DO NOT EDIT MANUALLY",
        f"% Updated (UTC): {datetime.now(timezone.utc).isoformat()}",
        "% Source: outputs/stats_summary.json + outputs/final_audit/stage_r3a_audit_stats.json",
        f"% Total verified quantitative macros: {len(macros)}",
        "% ==========================================================================",
        "",
    ]
    for k, v in macros.items():
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")

    MACROS_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[R3B.1 PASS] Exported {len(macros)} zero-drift macros to {MACROS_OUT}", flush=True)
    for check_k in [
        "hurdleUncondWarmDeltaEDays", "hurdleUncondWarmDeltaELo", "hurdleUncondWarmDeltaEHi",
        "hurdleUncondWarmDeltaEP", "aftWarmDelayDays", "aftWarmDelayLo", "aftWarmDelayHi",
        "eventErrOverlapEvents", "eventErrDiffBias", "eventErrDiffBiasP",
        "colocChlaMediationPct", "colocChlaMediationCiLo", "colocChlaMediationCiHi",
        "fourStateNonOvEvents", "fourStateNonOvHwBeta", "fourStateNonOvInter", "fourStateNonOvMdeEighty",
        "freshNearYearThreePairs", "freshNearYearThreeWarmAbcCoef", "freshNearYearThreeSlope",
        "lswtCoreTwoLakes", "lswtCoreTwoPreheatC", "lswtCoreTwoSlope",
        "hurdleBurdenHistKDays", "jointBootLinFlipMed", "jointBootLinFlipVolMed",
        "jointBootFlipSspFiveEightFiveMed", "jointBootFlipVolMed",
    ]:
        print(f"  \\{check_k} = {macros[check_k]}", flush=True)


if __name__ == "__main__":
    main()
