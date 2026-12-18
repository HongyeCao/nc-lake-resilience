#!/usr/bin/env python3
"""
Module R1.5: Two-Stage Hurdle AFT Survival Model (Eliminating Shock-Selection Bias),
Threshold & Competing-Risk (Next-Storm Censoring) Sensitivities, Lake-Block Bootstrap
AFT Covariance, Non-Exaggerated Event-Integrated Turbidity Recovery Burden,
Joint Spatial-Bootstrap T_warm* x 10-GCM Regime-Crossing Uncertainty Propagation,
Climate Spatial-Scale Consistency Audit, and Formal Mitigation+Restoration Synergy Test.

Outputs:
  - outputs/review_rectification/r1_5_hurdle_cmip6_stats.json
"""
from __future__ import annotations

import gc
import json
import math
import time
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm
from lifelines import LogNormalAFTFitter, WeibullAFTFitter
from scipy import special, stats

from stage_r1_common import (
    CACHE_R1,
    DATA_PROC,
    OUT_R1,
    OUTPUTS,
    ensure_stage3b_enriched_cache,
    get_git_commit,
    ols_cluster_se,
    save_json,
    within_lake_fe_ols_clustered,
)

TW_STAR = 14.749
SEED = 20261222
N_PARAM_DRAWS = 1000
N_AFT_BOOT = 120  # Lake-block bootstraps for clustered AFT covariance (warm-started)

# 32-point Gauss-Legendre quadrature nodes/weights on [0, 45] for exact vectorized RMST_45
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
GL_T45 = 0.5 * 45.0 * (_GL_X + 1.0)  # (32,) in (0, 45)
GL_W45 = 0.5 * 45.0 * _GL_W          # (32,)


def _build_hurdle_tables(
    obs_enr: pl.DataFrame,
    pa_pd: pd.DataFrame,
    threshold: float = -0.10,
    censor_at_next_storm: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build BOTH:
      1) Stage 1 full-sample shock-incidence dataset: ALL Panel A events with >=1 post-storm
         observation in days 1..15 (shocked = 1 if min(Delta Z_SD,vis* in [1,15]) < threshold).
      2) Stage 2 conditional interval-censored recovery dataset: shocked events with >=1 follow-up
         observation after first depressed obs (optionally right-censored if a subsequent P90
         storm arrives before recovery).
    """
    post = obs_enr.filter(
        (pl.col("t_rel_days") >= 1)
        & (pl.col("t_rel_days") <= 45)
        & pl.col("delta_zsd_vis_star").is_not_null()
    ).select(["event_id", "Hylak_id", "t_rel_days", "delta_zsd_vis_star"])

    if censor_at_next_storm:
        ev_p90 = (
            pl.read_parquet(DATA_PROC / "stage2_events_sensitivity_grid.parquet")
            .filter(pl.col("in_p90_grid"))
            .select(["event_id", "Hylak_id", "storm_end_idx"])
            .sort(["Hylak_id", "storm_end_idx"])
            .with_columns(
                (pl.col("storm_end_idx").shift(-1).over("Hylak_id") - pl.col("storm_end_idx") - 2)
                .fill_null(9999)
                .alias("max_clean_t")
            )
        )
        post = post.join(ev_p90.select(["event_id", "max_clean_t"]), on="event_id", how="left").filter(
            pl.col("t_rel_days") < pl.col("max_clean_t")
        )

    post = post.sort(["event_id", "t_rel_days"])
    eids = post["event_id"].to_numpy()
    ts = post["t_rel_days"].to_numpy().astype(np.float64)
    vals = post["delta_zsd_vis_star"].to_numpy().astype(np.float64)

    u_eids, sp_arr, cnt_arr = np.unique(eids, return_index=True, return_counts=True)
    s1_rows = []
    s2_rows = []
    for eid, sp, cnt in zip(u_eids, sp_arr, cnt_arr):
        t_ev = ts[sp : sp + cnt]
        v_ev = vals[sp : sp + cnt]
        m15 = t_ev <= 15.0
        if not np.any(m15):
            continue
        min_v15 = float(np.min(v_ev[m15]))
        shocked = 1 if min_v15 < threshold else 0
        has_followup = 0
        if shocked == 1 and cnt >= 2:
            dep_idx = np.where(m15 & (v_ev < threshold))[0]
            first_dep = int(dep_idx[0])
            if first_dep < cnt - 1:
                has_followup = 1
                rec_rel = np.where(v_ev[first_dep + 1 :] >= threshold)[0]
                if len(rec_rel) > 0:
                    r_i = first_dep + 1 + int(rec_rel[0])
                    lo = max(0.5, float(t_ev[r_i - 1]))
                    hi = max(lo + 0.5, float(t_ev[r_i]))
                    status = "interval"
                else:
                    lo = max(0.5, float(t_ev[-1]))
                    hi = np.inf
                    status = "right"
                s2_rows.append((int(eid), lo, hi, status))
        s1_rows.append((int(eid), shocked, has_followup, min_v15))

    meta_cols = [
        "event_id", "Hylak_id", "year", "sin_doy", "cos_doy",
        "is_compound_baseline", "log_p3d_mm", "log_p_ante14", "Depth_avg",
        "koppen_major", "Lake_type", "ws_nat_veg_frac", "ws_crop_urb", "t_warmest_mo_c",
    ]
    pa_m = pa_pd[meta_cols].copy()
    pa_m["log_depth"] = np.log1p(np.clip(pa_m["Depth_avg"].astype(float), 0.0, None))
    pa_m["year_c"] = (pa_m["year"].astype(float) - 2013.0) / 10.0
    pa_m["twarm_c"] = pa_m["t_warmest_mo_c"].astype(float) - TW_STAR
    pa_m["is_reservoir"] = (pa_m["Lake_type"] == 2).astype(float)
    pa_m = pa_m.rename(columns={"is_compound_baseline": "compound", "log_p3d_mm": "log_p3d"})
    pa_m["compound"] = pa_m["compound"].astype(float)
    pa_m["cmp_x_twarm"] = pa_m["compound"] * pa_m["twarm_c"]
    pa_m["cmp_x_cropurb"] = pa_m["compound"] * pa_m["ws_crop_urb"]
    pa_m["cmp_x_veg"] = pa_m["compound"] * pa_m["ws_nat_veg_frac"]

    df_s1 = pd.DataFrame(s1_rows, columns=["event_id", "shocked", "has_followup", "min_dz_1_15"]).merge(
        pa_m, on="event_id", how="inner"
    )
    df_s2 = pd.DataFrame(s2_rows, columns=["event_id", "t_lower", "t_upper", "status"]).merge(
        pa_m, on="event_id", how="inner"
    )
    return df_s1, df_s2


def _weibull_rmst45_and_med(
    lam: np.ndarray, rho: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized Weibull survival metrics:
      lam: (D, N), rho: (D, 1)
    Returns:
      tau50 = lam * (ln 2)^(1/rho) (clamped [0.5, 180])
      rmst45 = int_0^45 exp(-(t/lam)^rho) dt (exact on [0, 45])
      mean_uncap = lam * Gamma(1 + 1/rho) (clamped [0.5, 180])
    """
    tau50 = np.clip(lam * np.power(np.log(2.0), 1.0 / rho), 0.5, 180.0)
    mean_u = np.clip(lam * special.gamma(1.0 + 1.0 / rho), 0.5, 180.0)
    # Quadrature over 32 nodes: loop over 32 nodes to avoid allocating (D, N, 32)
    rmst = np.zeros_like(lam, dtype=np.float64)
    inv_lam = 1.0 / np.maximum(lam, 1e-6)
    for t_k, w_k in zip(GL_T45, GL_W45):
        u = np.power(t_k * inv_lam, rho)
        rmst += w_k * np.exp(-np.minimum(u, 700.0))
    return tau50, rmst, mean_u


def run_part1_two_stage_hurdle_aft(
    obs_enr: pl.DataFrame, pa_pd: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, Any]]:
    print("\n[R1.5 Part 1] Fitting Two-Stage Hurdle AFT (Stage 1 Shock Logit + Stage 2 Interval AFT + Threshold/Competing-Risk Sensitivities)...", flush=True)
    t0 = time.time()

    covs = [
        "compound", "twarm_c", "ws_nat_veg_frac", "ws_crop_urb", "is_reservoir",
        "cmp_x_twarm", "cmp_x_cropurb",
        "log_p3d", "log_p_ante14", "log_depth", "year_c", "sin_doy", "cos_doy",
    ]

    # --- 1A. Primary Threshold (-0.10): Stage 1 Logit (Lake-Clustered) + Stage 2 Weibull & LogNormal AFT ---
    df_s1, df_s2 = _build_hurdle_tables(obs_enr, pa_pd, threshold=-0.10, censor_at_next_storm=False)
    s1_sub = df_s1[["Hylak_id", "shocked", "koppen_major", "t_warmest_mo_c"] + covs].replace([np.inf, -np.inf], np.nan).dropna().copy()
    s2_sub = df_s2[["Hylak_id", "t_lower", "t_upper", "status", "koppen_major", "t_warmest_mo_c"] + covs].replace([np.inf, -np.inf], np.nan).dropna(subset=["t_lower"] + covs).copy()
    s2_sub["t_upper"] = df_s2.loc[s2_sub.index, "t_upper"].to_numpy(dtype=np.float64)

    # Stage 1: Lake-Clustered Logistic Regression
    X1 = sm.add_constant(s1_sub[covs].to_numpy(dtype=np.float64))
    y1 = s1_sub["shocked"].to_numpy(dtype=np.float64)
    logit_mod = sm.Logit(y1, X1).fit(
        cov_type="cluster",
        cov_kwds={"groups": s1_sub["Hylak_id"].to_numpy()},
        disp=False,
    )
    s1_names = ["Intercept"] + covs
    s1_params = {
        nm: {
            "coef": round(float(logit_mod.params[i]), 6),
            "se_lake_cl": round(float(logit_mod.bse[i]), 6),
            "or": round(float(math.exp(logit_mod.params[i])), 5),
            "p": float(logit_mod.pvalues[i]),
        }
        for i, nm in enumerate(s1_names)
    }

    # Cross-check Stage 1 with Within-Lake Fixed Effects Linear Probability Model!
    s1_lpm_fe = within_lake_fe_ols_clustered(s1_sub, "shocked", ["compound", "cmp_x_twarm", "cmp_x_cropurb", "log_p3d", "log_p_ante14", "year_c", "sin_doy", "cos_doy"])

    # Empirical shock rates (Global, Warm, Cold)
    shock_rates_emp = {}
    for lab, m in [
        ("Global_All", np.ones(len(s1_sub), dtype=bool)),
        ("Warm_Tge14_75", (s1_sub["t_warmest_mo_c"] >= TW_STAR).to_numpy()),
        ("Cold_Tlt14_75", (s1_sub["t_warmest_mo_c"] < TW_STAR).to_numpy()),
        ("Warm_ABC", s1_sub["koppen_major"].isin(["A_Tropical", "B_Arid", "C_Temperate"]).to_numpy()),
    ]:
        g = s1_sub.loc[m]
        p_c = float(g.loc[g["compound"] == 1, "shocked"].mean())
        p_i = float(g.loc[g["compound"] == 0, "shocked"].mean())
        shock_rates_emp[lab] = {
            "n_events_with_shock_obs": int(len(g)),
            "n_compound": int((g["compound"] == 1).sum()),
            "p_shock_compound": round(p_c, 4),
            "p_shock_isolated": round(p_i, 4),
            "diff_pp": round(100.0 * (p_c - p_i), 3),
            "ratio": round(p_c / max(p_i, 1e-6), 4),
        }

    # Stage 2: Continuous Weibull AFT + LogNormal AFT on shocked events
    wf = WeibullAFTFitter(penalizer=0.01)
    wf.fit_interval_censoring(s2_sub[["t_lower", "t_upper"] + covs], lower_bound_col="t_lower", upper_bound_col="t_upper", robust=False)

    lnf = LogNormalAFTFitter(penalizer=0.01)
    lnf.fit_interval_censoring(s2_sub[["t_lower", "t_upper"] + covs], lower_bound_col="t_lower", upper_bound_col="t_upper", robust=False)

    # Lake-Block Bootstrap (N_AFT_BOOT=120) for clustered Weibull AFT SEs & covariance matrix!
    print(f"  -> Running {N_AFT_BOOT} lake-block bootstraps for clustered Weibull AFT covariance (warm-started)...", flush=True)
    tb = time.time()
    rng_b = np.random.default_rng(SEED)
    lk_codes, lk_uniq = pd.factorize(s2_sub["Hylak_id"].to_numpy(), sort=True)
    G_lk = len(lk_uniq)
    order_lk = np.argsort(lk_codes, kind="mergesort")
    c_ord = lk_codes[order_lk]
    st_lk = np.searchsorted(c_ord, np.arange(G_lk), side="left")
    en_lk = np.searchsorted(c_ord, np.arange(G_lk), side="right")
    s2_fit_df = s2_sub[["t_lower", "t_upper"] + covs].reset_index(drop=True)
    init_pt = wf.params_.to_numpy(dtype=np.float64)
    pnames = list(wf.params_.index)

    boot_mat = np.empty((N_AFT_BOOT, len(pnames)), dtype=np.float64)
    n_ok_b = 0
    first_err = None
    for b in range(N_AFT_BOOT):
        # Lake-level multinomial weights -> frequency weights on rows (100% exact lake-block bootstrap)
        w_lk = rng_b.multinomial(G_lk, np.full(G_lk, 1.0 / G_lk)).astype(np.float64)
        row_w = np.empty(len(s2_fit_df), dtype=np.float64)
        for g in range(G_lk):
            row_w[order_lk[st_lk[g] : en_lk[g]]] = w_lk[g]
        keep_r = row_w > 0
        df_b = s2_fit_df.iloc[keep_r].copy()
        df_b["_w"] = row_w[keep_r]
        try:
            wf_b = WeibullAFTFitter(penalizer=0.01)
            wf_b.fit_interval_censoring(
                df_b, lower_bound_col="t_lower", upper_bound_col="t_upper",
                weights_col="_w", initial_point=init_pt, robust=False,
            )
            boot_mat[n_ok_b] = wf_b.params_.loc[pnames].to_numpy(dtype=np.float64)
            n_ok_b += 1
        except Exception as exc:
            if first_err is None:
                first_err = repr(exc)
            continue
    if n_ok_b < 50:
        raise RuntimeError(f"Lake-block AFT bootstrap converged only {n_ok_b}/{N_AFT_BOOT} (first error: {first_err})")
    boot_mat = boot_mat[:n_ok_b]
    aft_cov_boot = np.cov(boot_mat, rowvar=False)
    aft_se_boot = np.sqrt(np.maximum(np.diag(aft_cov_boot), 1e-18))
    print(f"  [OK] Lake-block AFT bootstrap: {n_ok_b}/{N_AFT_BOOT} converged in {time.time()-tb:.1f}s.", flush=True)

    s2_summary = {}
    for i, nm in enumerate(pnames):
        if nm[0] == "lambda_" and nm[1] in ["compound", "twarm_c", "ws_nat_veg_frac", "ws_crop_urb", "is_reservoir", "cmp_x_twarm", "cmp_x_cropurb", "log_depth", "Intercept"]:
            coef = float(wf.params_.iloc[i])
            se_mle = float(wf.standard_errors_.iloc[i])
            se_cl = float(aft_se_boot[i])
            z_cl = coef / max(se_cl, 1e-12)
            p_cl = float(2.0 * stats.norm.sf(abs(z_cl)))
            s2_summary[nm[1]] = {
                "coef": round(coef, 6),
                "se_mle_unclustered": round(se_mle, 6),
                "se_lake_block_boot": round(se_cl, 6),
                "se_inflation_factor": round(se_cl / max(se_mle, 1e-9), 3),
                "p_lake_block_boot": p_cl,
                "tr_exp_coef": round(float(math.exp(coef)), 5),
                "boot_ci95_coef": [round(float(np.percentile(boot_mat[:, i], 2.5)), 6), round(float(np.percentile(boot_mat[:, i], 97.5)), 6)],
            }
    s2_summary["rho_intercept"] = round(float(wf.params_.loc[("rho_", "Intercept")]), 6)
    s2_summary["n_shocked_events"] = int(len(s2_sub))
    s2_summary["n_lakes"] = int(s2_sub["Hylak_id"].nunique())
    s2_summary["weibull_aic"] = round(float(wf.AIC_), 2)
    s2_summary["lognormal_aic"] = round(float(lnf.AIC_), 2)
    s2_summary["lognormal_compound_coef"] = round(float(lnf.params_.loc[("mu_", "compound")]), 6)
    s2_summary["lognormal_cmp_x_twarm_coef"] = round(float(lnf.params_.loc[("mu_", "cmp_x_twarm")]), 6)
    s2_summary["lognormal_cmp_x_twarm_p"] = float(lnf.summary.loc[("mu_", "cmp_x_twarm"), "p"])

    # --- 1B. Sensitivity Matrix: 4 Thresholds (-0.05, -0.10, -0.15, -0.20) + Next-Storm Competing-Risk ---
    sens_suite: dict[str, Any] = {}
    for label, thr, cens_next in [
        ("Threshold_-0.05", -0.05, False),
        ("Threshold_-0.10_Primary", -0.10, False),
        ("Threshold_-0.15", -0.15, False),
        ("Threshold_-0.20", -0.20, False),
        ("Threshold_-0.10_CensoredAtNextStorm", -0.10, True),
    ]:
        ds1, ds2 = _build_hurdle_tables(obs_enr, pa_pd, threshold=thr, censor_at_next_storm=cens_next)
        # Stage 1 shock logit (Warm regime & Global cmp*twarm)
        ss1 = ds1[["Hylak_id", "shocked", "t_warmest_mo_c"] + covs].replace([np.inf, -np.inf], np.nan).dropna()
        lm = sm.Logit(ss1["shocked"].to_numpy(), sm.add_constant(ss1[covs].to_numpy())).fit(
            cov_type="cluster", cov_kwds={"groups": ss1["Hylak_id"].to_numpy()}, disp=False
        )
        # Stage 2 Weibull & LogNormal AFT on Warm regime (T_warm >= 14.75) and Global continuous
        ss2 = ds2[["Hylak_id", "t_lower", "t_upper", "t_warmest_mo_c"] + covs].replace([np.inf, -np.inf], np.nan).dropna(subset=["t_lower"] + covs).copy()
        ss2["t_upper"] = ds2.loc[ss2.index, "t_upper"].to_numpy(dtype=np.float64)
        wf_t = WeibullAFTFitter(penalizer=0.01)
        wf_t.fit_interval_censoring(ss2[["t_lower", "t_upper"] + covs], lower_bound_col="t_lower", upper_bound_col="t_upper", robust=False)

        ss2_w = ss2[ss2["t_warmest_mo_c"] >= TW_STAR]
        base_c = ["compound", "log_p3d", "log_p_ante14", "log_depth", "year_c", "sin_doy", "cos_doy"]
        wf_w = WeibullAFTFitter(penalizer=0.01)
        wf_w.fit_interval_censoring(ss2_w[["t_lower", "t_upper"] + base_c], lower_bound_col="t_lower", upper_bound_col="t_upper", robust=False)
        ln_w = LogNormalAFTFitter(penalizer=0.01)
        ln_w.fit_interval_censoring(ss2_w[["t_lower", "t_upper"] + base_c], lower_bound_col="t_lower", upper_bound_col="t_upper", robust=False)

        # Unconditional mean shock rate in warm regime
        w_s1 = ss1[ss1["t_warmest_mo_c"] >= TW_STAR]
        p_sh_w_cmp = float(w_s1.loc[w_s1["compound"] == 1, "shocked"].mean())
        p_sh_w_iso = float(w_s1.loc[w_s1["compound"] == 0, "shocked"].mean())

        # Conditional median recovery in warm regime (at warm covariate means)
        x_iso = ss2_w[base_c].mean().to_frame().T
        x_iso["compound"] = 0.0
        x_cmp = x_iso.copy()
        x_cmp["compound"] = 1.0
        med_iso = float(wf_w.predict_median(x_iso).iloc[0])
        med_cmp = float(wf_w.predict_median(x_cmp).iloc[0])

        sens_suite[label] = {
            "threshold": thr,
            "censor_at_next_storm": cens_next,
            "s1_n_events": int(len(ss1)),
            "s1_overall_shock_rate": round(float(ss1["shocked"].mean()), 4),
            "s1_warm_p_shock_cmp": round(p_sh_w_cmp, 4),
            "s1_warm_p_shock_iso": round(p_sh_w_iso, 4),
            "s1_logit_cmp_x_twarm_coef": round(float(lm.params[covs.index("cmp_x_twarm") + 1]), 5),
            "s1_logit_cmp_x_twarm_p": float(lm.pvalues[covs.index("cmp_x_twarm") + 1]),
            "s2_n_shocked_global": int(len(ss2)),
            "s2_global_cmp_x_twarm_coef": round(float(wf_t.params_.loc[("lambda_", "cmp_x_twarm")]), 5),
            "s2_global_cmp_x_twarm_p_mle": float(wf_t.summary.loc[("lambda_", "cmp_x_twarm"), "p"]),
            "s2_warm_n_shocked": int(len(ss2_w)),
            "s2_warm_weibull_tr": round(float(math.exp(wf_w.params_.loc[("lambda_", "compound")])), 4),
            "s2_warm_weibull_p_mle": float(wf_w.summary.loc[("lambda_", "compound"), "p"]),
            "s2_warm_lognorm_tr": round(float(math.exp(ln_w.params_.loc[("mu_", "compound")])), 4),
            "s2_warm_lognorm_p_mle": float(ln_w.summary.loc[("mu_", "compound"), "p"]),
            "s2_warm_cond_med_iso_d": round(med_iso, 2),
            "s2_warm_cond_med_cmp_d": round(med_cmp, 2),
            "s2_warm_cond_delta_med_d": round(med_cmp - med_iso, 2),
            "hurdle_warm_uncond_med_iso_d": round(p_sh_w_iso * med_iso, 2),
            "hurdle_warm_uncond_med_cmp_d": round(p_sh_w_cmp * med_cmp, 2),
            "hurdle_warm_uncond_delta_med_d": round(p_sh_w_cmp * med_cmp - p_sh_w_iso * med_iso, 2),
        }

    # Package fitted model draws for Part 2 CMIP6 projection!
    rng_d = np.random.default_rng(SEED + 10)
    # 1,000 draws from Stage 1 lake-clustered Logit MVN covariance
    s1_cov = np.asarray(logit_mod.cov_params(), dtype=np.float64)
    ev1, evec1 = np.linalg.eigh(s1_cov)
    s1_cov_psd = (evec1 * np.maximum(ev1, 1e-14)) @ evec1.T
    s1_draws = rng_d.multivariate_normal(np.asarray(logit_mod.params, dtype=np.float64), s1_cov_psd, size=N_PARAM_DRAWS)

    # 1,000 draws from Stage 2 Lake-Block Bootstrap Weibull AFT covariance (centered at full-sample MLE!)
    ev2, evec2 = np.linalg.eigh(aft_cov_boot)
    s2_cov_psd = (evec2 * np.maximum(ev2, 1e-14)) @ evec2.T
    s2_draws = rng_d.multivariate_normal(wf.params_.loc[pnames].to_numpy(dtype=np.float64), s2_cov_psd, size=N_PARAM_DRAWS)

    nuis_means_s1 = {c: float(s1_sub[c].mean()) for c in ["log_p3d", "log_p_ante14", "year_c", "sin_doy", "cos_doy"]}
    nuis_means_s2 = {c: float(s2_sub[c].mean()) for c in ["log_p3d", "log_p_ante14", "year_c", "sin_doy", "cos_doy"]}

    print(
        f"  [OK] Stage 1 Shock Logit (n={len(s1_sub):,}, shock rate={s1_sub['shocked'].mean():.3f}): "
        f"Warm P(shock) cmp={shock_rates_emp['Warm_Tge14_75']['p_shock_compound']:.3f} vs iso={shock_rates_emp['Warm_Tge14_75']['p_shock_isolated']:.3f} | "
        f"cmp*Twarm OR={s1_params['cmp_x_twarm']['or']:.4f} (p={s1_params['cmp_x_twarm']['p']:.2e})",
        flush=True,
    )
    print(
        f"  [OK] Stage 2 Clustered AFT (n={len(s2_sub):,}): cmp*Twarm={s2_summary['cmp_x_twarm']['coef']:+.5f} "
        f"(SE_boot={s2_summary['cmp_x_twarm']['se_lake_block_boot']:.5f}, inflation={s2_summary['cmp_x_twarm']['se_inflation_factor']}x, p_boot={s2_summary['cmp_x_twarm']['p_lake_block_boot']:.2e}) | "
        f"Next-storm censored Warm TR={sens_suite['Threshold_-0.10_CensoredAtNextStorm']['s2_warm_weibull_tr']} "
        f"(vs uncensored {sens_suite['Threshold_-0.10_Primary']['s2_warm_weibull_tr']}) [{time.time()-t0:.1f}s]",
        flush=True,
    )

    stats_p1 = {
        "stage1_shock_incidence_logit_clustered": {
            "n_events": int(len(s1_sub)),
            "n_lakes": int(s1_sub["Hylak_id"].nunique()),
            "overall_shock_rate": round(float(s1_sub["shocked"].mean()), 4),
            "params": s1_params,
            "within_lake_fe_lpm_crosscheck": {
                "compound": s1_lpm_fe["params"]["compound"],
                "cmp_x_twarm": s1_lpm_fe["params"]["cmp_x_twarm"],
                "cmp_x_cropurb": s1_lpm_fe["params"]["cmp_x_cropurb"],
            },
            "empirical_shock_rates": shock_rates_emp,
        },
        "stage2_conditional_aft_lake_boot": s2_summary,
        "threshold_and_competing_risk_sensitivity": sens_suite,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    models_pkg = {
        "covs": covs,
        "s1_names": s1_names,
        "s1_mu": np.asarray(logit_mod.params, dtype=np.float64),
        "s1_draws": s1_draws,
        "s1_nuis": nuis_means_s1,
        "s2_pnames": pnames,
        "s2_mu": wf.params_.loc[pnames].to_numpy(dtype=np.float64),
        "s2_draws": s2_draws,
        "s2_nuis": nuis_means_s2,
    }
    return stats_p1, models_pkg


# ---------------------------------------------------------------------------
# PART 2: Reconstructed Hurdle CMIP6 Burden, Joint T_warm* x GCM Uncertainty,
#         Climate Scale Audit, and Formal Synergy vs. Additivity Test
# ---------------------------------------------------------------------------

def run_part2_cmip6_rectification(models_pkg: dict[str, Any], pb_pd: pd.DataFrame, yr_b_cols: list[str]) -> dict[str, Any]:
    print("\n[R1.5 Part 2] Running Hurdle CMIP6 Burden, Joint T_warm* x GCM Crossing, Climate-Scale Audit & Synergy Test...", flush=True)
    t0 = time.time()

    import stage4_cmip6_proj as s4

    ens = pl.read_parquet(DATA_PROC / "stage4_cmip6_ensemble_metrics.parquet")
    lakes = (
        ens.filter((pl.col("period_key") == "historical") & (pl.col("model") == ens["model"][0]))
        .sort("Hylak_id")
    )
    n_lakes = lakes.height
    models_u = sorted(ens["model"].unique().to_list())
    n_models = len(models_u)
    period_keys = ["historical", "ssp245_mid", "ssp245_end", "ssp585_mid", "ssp585_end"]

    t_warm_hist = lakes["t_warmest_mo_c"].to_numpy().astype(np.float64)
    lake_area = lakes["Lake_area"].fill_null(0.0).to_numpy().astype(np.float64)
    lake_vol = lakes["Vol_total"].fill_null(0.0).to_numpy().astype(np.float64) / 1000.0  # km3
    is_res = lakes["is_reservoir"].to_numpy().astype(np.float64)
    log_depth = lakes["log_depth"].to_numpy().astype(np.float64)

    rest = s4.build_bounded_restoration_states(lakes)
    is_target = rest["is_target"]

    ens_mats: dict[str, dict[str, np.ndarray]] = {}
    for pk in period_keys:
        sub = ens.filter(pl.col("period_key") == pk).sort(["model", "Hylak_id"])
        ens_mats[pk] = {
            c: sub[c].to_numpy().reshape(n_models, n_lakes).astype(np.float64)
            for c in ["t_warm_proj_c", "f_storm_dec", "f_cmp_fix_dec", "f_cmp_mov_dec", "act_days_yr"]
        }

    # --- 2A. Joint Spatial-Block Bootstrap T_warm* (1,000 draws) x 10 GCMs Regime Crossing ---
    boot_npz = np.load(CACHE_R1 / "r1_spatial_bootstrap_twarm_star.npz")
    crossing_joint: dict[str, Any] = {}
    for b_label, arr_raw in [
        ("Spatial_5deg_Boot_Spline4_TwarmStar", boot_npz["cell5_sp4_zcs"]),
        ("Spatial_5deg_Boot_Linear_TwarmStar", boot_npz["cell5_lin_zcs"]),
        ("HydroBASINS_L4_Boot_Spline4_TwarmStar", boot_npz["hybas_sp4_zcs"]),
        ("Lake_Block_Boot_Spline4_TwarmStar", boot_npz["lake_sp4_zcs"]),
        ("Fixed_Constant_14.749C_Benchmark", np.array([TW_STAR])),
    ]:
        t_draws = arr_raw[np.isfinite(arr_raw)]
        D_t = len(t_draws)
        per_res: dict[str, Any] = {
            "n_thresh_draws": int(D_t),
            "thresh_median_c": round(float(np.median(t_draws)), 3),
            "thresh_p10_p90_c": [round(float(np.percentile(t_draws, 10)), 3), round(float(np.percentile(t_draws, 90)), 3)],
            "thresh_ci95_c": [round(float(np.percentile(t_draws, 2.5)), 3), round(float(np.percentile(t_draws, 97.5)), 3)],
            "periods": {},
        }
        # Vectorize across D_t x M = up to 10,000 realizations
        hist_cold_dt = t_warm_hist[None, :] < t_draws[:, None]  # (D_t, N)
        n_cold_dt = hist_cold_dt.sum(axis=1)

        for pk in ["ssp245_mid", "ssp245_end", "ssp585_mid", "ssp585_end"]:
            tw_proj = ens_mats[pk]["t_warm_proj_c"]  # (M, N)
            n_flip_all = np.empty((n_models, D_t), dtype=np.float64)
            area_flip_all = np.empty((n_models, D_t), dtype=np.float64)
            vol_flip_all = np.empty((n_models, D_t), dtype=np.float64)
            pct_cold_all = np.empty((n_models, D_t), dtype=np.float64)
            for mi in range(n_models):
                fl = hist_cold_dt & (tw_proj[mi][None, :] >= t_draws[:, None])  # (D_t, N)
                nf = fl.sum(axis=1)
                n_flip_all[mi] = nf
                area_flip_all[mi] = fl @ lake_area
                vol_flip_all[mi] = fl @ lake_vol
                pct_cold_all[mi] = 100.0 * nf / np.maximum(n_cold_dt, 1)

            flat_n = n_flip_all.ravel()
            flat_a = area_flip_all.ravel()
            flat_v = vol_flip_all.ravel()
            flat_p = pct_cold_all.ravel()
            per_res["periods"][pk] = {
                "n_flipped_joint_median": int(round(float(np.median(flat_n)))),
                "n_flipped_joint_p10_p90": [int(round(float(np.percentile(flat_n, 10)))), int(round(float(np.percentile(flat_n, 90))))],
                "n_flipped_joint_ci95": [int(round(float(np.percentile(flat_n, 2.5)))), int(round(float(np.percentile(flat_n, 97.5))))],
                "pct_of_cold_joint_median": round(float(np.median(flat_p)), 2),
                "pct_of_cold_joint_p10_p90": [round(float(np.percentile(flat_p, 10)), 2), round(float(np.percentile(flat_p, 90)), 2)],
                "area_km2_joint_median": round(float(np.median(flat_a)), 1),
                "area_km2_joint_p10_p90": [round(float(np.percentile(flat_a, 10)), 1), round(float(np.percentile(flat_a, 90)), 1)],
                "vol_km3_joint_median": round(float(np.median(flat_v)), 1),
                "vol_km3_joint_p10_p90": [round(float(np.percentile(flat_v, 10)), 1), round(float(np.percentile(flat_v, 90)), 1)],
            }
        crossing_joint[b_label] = per_res

    # --- 2B. Two-Stage Hurdle Event-Integrated Turbidity Recovery Burden (10 GCMs x 1,000 Joint Draws) ---
    s1_names = models_pkg["s1_names"]
    s1_idx = {nm: i for i, nm in enumerate(s1_names)}
    s1_draws = models_pkg["s1_draws"]  # (D, P1)
    s1_nuis = models_pkg["s1_nuis"]

    s2_pnames = models_pkg["s2_pnames"]
    s2_idx = {nm: i for i, nm in enumerate(s2_pnames)}
    s2_draws = models_pkg["s2_draws"]  # (D, P2)
    s2_nuis = models_pkg["s2_nuis"]

    def _predict_hurdle(
        tw_arr: np.ndarray, veg_arr: np.ndarray, cu_arr: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Predict (D, N) Stage-1 shock probs and Stage-2 conditional tau50 & RMST45."""
        tw_c = (tw_arr - TW_STAR)[None, :]
        veg = veg_arr[None, :]
        cu = cu_arr[None, :]
        res = is_res[None, :]
        ldep = log_depth[None, :]

        # Stage 1 Logit linear predictor
        nuis1 = sum(s1_draws[:, s1_idx[k]][:, None] * v for k, v in s1_nuis.items())
        eta_iso = (
            s1_draws[:, s1_idx["Intercept"]][:, None] + nuis1
            + s1_draws[:, s1_idx["twarm_c"]][:, None] * tw_c
            + s1_draws[:, s1_idx["ws_nat_veg_frac"]][:, None] * veg
            + s1_draws[:, s1_idx["ws_crop_urb"]][:, None] * cu
            + s1_draws[:, s1_idx["is_reservoir"]][:, None] * res
            + s1_draws[:, s1_idx["log_depth"]][:, None] * ldep
        )
        eta_add = (
            s1_draws[:, s1_idx["compound"]][:, None]
            + s1_draws[:, s1_idx["cmp_x_twarm"]][:, None] * tw_c
            + s1_draws[:, s1_idx["cmp_x_cropurb"]][:, None] * cu
        )
        p_iso = 1.0 / (1.0 + np.exp(-np.clip(eta_iso, -20.0, 20.0)))
        p_cmp = 1.0 / (1.0 + np.exp(-np.clip(eta_iso + eta_add, -20.0, 20.0)))

        # Stage 2 Weibull AFT
        nuis2 = sum(s2_draws[:, s2_idx[("lambda_", k)]][:, None] * v for k, v in s2_nuis.items())
        rho = np.exp(s2_draws[:, s2_idx[("rho_", "Intercept")]][:, None])
        lin_iso = (
            s2_draws[:, s2_idx[("lambda_", "Intercept")]][:, None] + nuis2
            + s2_draws[:, s2_idx[("lambda_", "twarm_c")]][:, None] * tw_c
            + s2_draws[:, s2_idx[("lambda_", "ws_nat_veg_frac")]][:, None] * veg
            + s2_draws[:, s2_idx[("lambda_", "ws_crop_urb")]][:, None] * cu
            + s2_draws[:, s2_idx[("lambda_", "is_reservoir")]][:, None] * res
            + s2_draws[:, s2_idx[("lambda_", "log_depth")]][:, None] * ldep
        )
        lin_add = (
            s2_draws[:, s2_idx[("lambda_", "compound")]][:, None]
            + s2_draws[:, s2_idx[("lambda_", "cmp_x_twarm")]][:, None] * tw_c
            + s2_draws[:, s2_idx[("lambda_", "cmp_x_cropurb")]][:, None] * cu
        )
        lam_iso = np.exp(np.clip(lin_iso, -3.0, 6.0))
        lam_cmp = np.exp(np.clip(lin_iso + lin_add, -3.0, 6.0))
        tau50_iso, rmst45_iso, _ = _weibull_rmst45_and_med(lam_iso, rho)
        tau50_cmp, rmst45_cmp, _ = _weibull_rmst45_and_med(lam_cmp, rho)

        return {
            "p_iso": p_iso,
            "p_cmp": p_cmp,
            "tau50_iso": tau50_iso,
            "tau50_cmp": tau50_cmp,
            "rmst45_iso": rmst45_iso,
            "rmst45_cmp": rmst45_cmp,
        }

    groups = {
        "Global_All": np.ones(n_lakes, dtype=bool),
        "Target_Disturbed": is_target,
        "Reservoirs": is_res == 1.0,
        "Natural_Lakes": is_res == 0.0,
    }
    metrics = [
        "old_stage4_extra_lag_med_fix",        # N_cmp * max(0, tau50_cmp - tau50_iso) [Old bias benchmark]
        "hurdle_extra_rmst45_fix",             # N_cmp * [P_cmp*RMST45_cmp - P_iso*RMST45_iso] (signed -> clipped>=0? Keep EXACT signed & non-neg!)
        "hurdle_extra_rmst45_mov",             # Moving baseline
        "hurdle_extra_med_fix",                # N_cmp * [P_cmp*tau50_cmp - P_iso*tau50_iso]
        "hurdle_all_storm_rmst45_fix",         # N_iso*P_iso*RMST45_iso + N_cmp*P_cmp*RMST45_cmp
        "hurdle_overlap_capped_all_storm_fix", # W * (1 - exp(-B_all / W)) [Warm-season physically capped]
        "hurdle_overlap_capped_extra_cmp_fix", # D_eff(actual) - D_eff(all isolated)
    ]

    store: dict[str, dict[str, dict[str, dict[str, np.ndarray]]]] = {}
    for pk in period_keys:
        store[pk] = {}
        pols = ["BAU"] if pk == "historical" else ["BAU", "R1", "R2"]
        for pol in pols:
            store[pk][pol] = {m: {g: np.zeros((n_models, N_PARAM_DRAWS), dtype=np.float64) for g in groups} for m in metrics}

        for mi in range(n_models):
            tw_m = ens_mats[pk]["t_warm_proj_c"][mi]
            f_st = ens_mats[pk]["f_storm_dec"][mi]
            f_cf = ens_mats[pk]["f_cmp_fix_dec"][mi]
            f_cm = ens_mats[pk]["f_cmp_mov_dec"][mi]
            f_iso = np.maximum(0.0, f_st - f_cf)
            # Active warm-season lake-days per decade (floor at 600 d/dec = 60 d/yr)
            W_dec = np.maximum(10.0 * ens_mats[pk]["act_days_yr"][mi], 600.0)[None, :]

            for pol in pols:
                pred = _predict_hurdle(tw_m, rest[pol]["veg"], rest[pol]["cu"])
                e_iso_rmst = pred["p_iso"] * pred["rmst45_iso"]
                e_cmp_rmst = pred["p_cmp"] * pred["rmst45_cmp"]
                e_iso_med = pred["p_iso"] * pred["tau50_iso"]
                e_cmp_med = pred["p_cmp"] * pred["tau50_cmp"]

                # Exact event-integrated burdens (D, N)
                b_old = f_cf[None, :] * np.maximum(0.0, pred["tau50_cmp"] - pred["tau50_iso"])
                b_ex_rmst_fix = f_cf[None, :] * np.maximum(0.0, e_cmp_rmst - e_iso_rmst)
                b_ex_rmst_mov = f_cm[None, :] * np.maximum(0.0, e_cmp_rmst - e_iso_rmst)
                b_ex_med_fix = f_cf[None, :] * np.maximum(0.0, e_cmp_med - e_iso_med)
                b_all_rmst = f_iso[None, :] * e_iso_rmst + f_cf[None, :] * e_cmp_rmst
                b_all_iso_only = f_st[None, :] * e_iso_rmst

                # Warm-season capped Poisson overlap-adjusted effective turbid lake-days
                d_eff_all = W_dec * (1.0 - np.exp(-np.maximum(b_all_rmst, 0.0) / W_dec))
                d_eff_iso_only = W_dec * (1.0 - np.exp(-np.maximum(b_all_iso_only, 0.0) / W_dec))
                d_eff_extra = np.maximum(0.0, d_eff_all - d_eff_iso_only)

                mats = {
                    "old_stage4_extra_lag_med_fix": b_old,
                    "hurdle_extra_rmst45_fix": b_ex_rmst_fix,
                    "hurdle_extra_rmst45_mov": b_ex_rmst_mov,
                    "hurdle_extra_med_fix": b_ex_med_fix,
                    "hurdle_all_storm_rmst45_fix": b_all_rmst,
                    "hurdle_overlap_capped_all_storm_fix": d_eff_all,
                    "hurdle_overlap_capped_extra_cmp_fix": d_eff_extra,
                }
                for mname, mat in mats.items():
                    for gname, gmask in groups.items():
                        store[pk][pol][mname][gname][mi] = mat[:, gmask].sum(axis=1)

    # Summarize burdens & dual ratios (median-of-ratios vs ratio-of-medians!)
    burden_summary: dict[str, Any] = {}
    for pk in period_keys:
        burden_summary[pk] = {}
        for mname in metrics:
            arr = store[pk]["BAU"][mname]["Global_All"]  # (M, D)
            arr_h = store["historical"]["BAU"][mname]["Global_All"]
            flat = arr.ravel()
            flat_h = arr_h.ravel()
            med = float(np.median(flat))
            med_h = float(np.median(flat_h))
            rat_md = arr / np.maximum(arr_h, 1e-6)
            burden_summary[pk][mname] = {
                "global_median_lakedays_per_dec": round(med, 1),
                "global_median_1e3_lakedays_per_dec": round(med / 1000.0, 2),
                "global_joint_p10_p90_1e3": [round(float(np.percentile(flat, 10)) / 1000.0, 2), round(float(np.percentile(flat, 90)) / 1000.0, 2)],
                "median_of_ratios_vs_hist": round(float(np.median(rat_md)), 3),
                "ratio_of_medians_vs_hist": round(med / max(med_h, 1e-6), 3),
                "ratio_joint_p10_p90": [round(float(np.percentile(rat_md, 10)), 3), round(float(np.percentile(rat_md, 90)), 3)],
                "per_lake_reservoirs_d_dec": round(float(np.median(store[pk]["BAU"][mname]["Reservoirs"])) / int(groups["Reservoirs"].sum()), 2),
                "per_lake_natural_d_dec": round(float(np.median(store[pk]["BAU"][mname]["Natural_Lakes"])) / int(groups["Natural_Lakes"].sum()), 2),
            }

    # --- 2C. Formal Super-Additivity vs. Additivity Test (Mitigation + Restoration R1/R2) ---
    synergy_tests: dict[str, Any] = {}
    for mname in ["hurdle_all_storm_rmst45_fix", "hurdle_overlap_capped_all_storm_fix", "hurdle_extra_rmst45_fix", "old_stage4_extra_lag_med_fix"]:
        synergy_tests[mname] = {}
        for gname in ["Target_Disturbed", "Global_All"]:
            B_hist = store["historical"]["BAU"][mname][gname]
            B_585_bau = store["ssp585_end"]["BAU"][mname][gname]
            B_245_bau = store["ssp245_end"]["BAU"][mname][gname]
            B_585_r2 = store["ssp585_end"]["R2"][mname][gname]
            B_245_r2 = store["ssp245_end"]["R2"][mname][gname]

            inc_585 = np.maximum(B_585_bau - B_hist, 1e-6)
            eff_mit_abs = B_585_bau - B_245_bau
            eff_r2_abs = B_585_bau - B_585_r2
            eff_comb_abs = B_585_bau - B_245_r2
            # Super-additivity index = Combined - (Mitigation + Restoration)
            # > 0 => super-additive synergy; == 0 => purely additive; < 0 => sub-additive
            super_abs = eff_comb_abs - (eff_mit_abs + eff_r2_abs)

            eff_mit_pct = 100.0 * eff_mit_abs / inc_585
            eff_r2_pct = 100.0 * eff_r2_abs / inc_585
            eff_comb_pct = 100.0 * eff_comb_abs / inc_585
            super_pct = eff_comb_pct - (eff_mit_pct + eff_r2_pct)

            synergy_tests[mname][gname] = {
                "mitigation_alone_pct_med": round(float(np.median(eff_mit_pct)), 2),
                "mitigation_alone_pct_p10_p90": [round(float(np.percentile(eff_mit_pct, 10)), 2), round(float(np.percentile(eff_mit_pct, 90)), 2)],
                "restoration_R2_alone_pct_med": round(float(np.median(eff_r2_pct)), 2),
                "restoration_R2_alone_pct_p10_p90": [round(float(np.percentile(eff_r2_pct, 10)), 2), round(float(np.percentile(eff_r2_pct, 90)), 2)],
                "combined_SSP245_R2_pct_med": round(float(np.median(eff_comb_pct)), 2),
                "combined_SSP245_R2_pct_p10_p90": [round(float(np.percentile(eff_comb_pct, 10)), 2), round(float(np.percentile(eff_comb_pct, 90)), 2)],
                "sum_of_independent_pct_med": round(float(np.median(eff_mit_pct + eff_r2_pct)), 2),
                "super_additivity_pct_med": round(float(np.median(super_pct)), 2),
                "super_additivity_pct_ci95": [round(float(np.percentile(super_pct, 2.5)), 2), round(float(np.percentile(super_pct, 97.5)), 2)],
                "prob_super_additive_gt_0": round(float(np.mean(super_pct > 0)), 4),
                "super_additivity_abs_lakedays_med": round(float(np.median(super_abs)), 1),
                "verdict": (
                    "Super-additive synergy (95% CI > 0)" if float(np.percentile(super_pct, 2.5)) > 0
                    else ("Sub-additive / overlapping offset (95% CI < 0); describe as 'combined offset', NOT 'synergy'" if float(np.percentile(super_pct, 97.5)) < 0
                          else "Statistically indistinguishable from pure additivity (95% CI spans 0); describe as 'additive combined offset'")
                ),
            }

    # --- 2D. Climate Spatial-Scale Consistency Audit (LakeATLAS Watershed vs ERA5 0.1deg vs CMIP6 0.25deg) ---
    era_yr = pl.read_parquet(CACHE_R1 / "r1_era5_annual_ws_temp.parquet").group_by("Hylak_id").agg(
        pl.col("warmest_mo_tmax_yr").mean().alias("era5_pt_warmest_mo_tmax_c"),
        pl.col("ws_mean_tmax_yr").mean().alias("era5_pt_ws_mean_tmax_c"),
    )
    cmip_h = ens.filter(pl.col("period_key") == "historical").group_by("Hylak_id").agg(
        pl.col("gcm_t_warm_hist_c").median().alias("cmip6_025deg_twarm_hist_c"),
        pl.col("gcm_t_ann_hist_c").median().alias("cmip6_025deg_tann_hist_c"),
    )
    sc_df = (
        lakes.select(["Hylak_id", "Lake_area", "Elevation", "t_warmest_mo_c", "t_annual_mean_c"])
        .join(era_yr, on="Hylak_id", how="left")
        .join(cmip_h, on="Hylak_id", how="left")
        .to_pandas()
        .dropna()
    )

    def _pair_scale(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
        d = b - a
        return {
            "pearson_r": round(float(stats.pearsonr(a, b)[0]), 4),
            "spearman_rho": round(float(stats.spearmanr(a, b)[0]), 4),
            "mean_bias_b_minus_a_c": round(float(np.mean(d)), 3),
            "rmse_c": round(float(np.sqrt(np.mean(d ** 2))), 3),
            "p95_abs_diff_c": round(float(np.percentile(np.abs(d), 95)), 3),
        }

    scale_by_area = {}
    for lab, m in [
        ("Small_lt10km2", sc_df["Lake_area"] < 10.0),
        ("Medium_10_100km2", (sc_df["Lake_area"] >= 10.0) & (sc_df["Lake_area"] < 100.0)),
        ("Large_ge100km2", sc_df["Lake_area"] >= 100.0),
    ]:
        g = sc_df.loc[m]
        scale_by_area[lab] = {
            "n_lakes": int(len(g)),
            "lakeatlas_vs_cmip6_025deg": _pair_scale(g["t_warmest_mo_c"].to_numpy(), g["cmip6_025deg_twarm_hist_c"].to_numpy()),
            "lakeatlas_vs_era5_01deg_tmax": _pair_scale(g["t_warmest_mo_c"].to_numpy(), g["era5_pt_warmest_mo_tmax_c"].to_numpy()),
        }

    scale_by_elev = {}
    for lab, m in [
        ("Low_lt500m", sc_df["Elevation"] < 500.0),
        ("Mid_500_1500m", (sc_df["Elevation"] >= 500.0) & (sc_df["Elevation"] < 1500.0)),
        ("High_ge1500m", sc_df["Elevation"] >= 1500.0),
    ]:
        g = sc_df.loc[m]
        scale_by_elev[lab] = {
            "n_lakes": int(len(g)),
            "lakeatlas_vs_cmip6_025deg": _pair_scale(g["t_warmest_mo_c"].to_numpy(), g["cmip6_025deg_twarm_hist_c"].to_numpy()),
        }

    # Check Panel B thermal slope invariance across LakeATLAS vs ERA5 0.1deg vs CMIP6 0.25deg!
    ctrl_b = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols
    pb_sc = pb_pd.merge(sc_df[["Hylak_id", "era5_pt_warmest_mo_tmax_c", "cmip6_025deg_twarm_hist_c"]], on="Hylak_id", how="left")
    slope_scale_check = {}
    for col, lab in [
        ("t_warmest_mo_c", "LakeATLAS_Watershed_Twarm"),
        ("era5_pt_warmest_mo_tmax_c", "ERA5_01deg_Point_WarmestMo_Tmax"),
        ("cmip6_025deg_twarm_hist_c", "CMIP6_025deg_HistMMM_Twarm"),
    ]:
        s = pb_sc[["d_lag_delta_zsd_vis_star", col, "spatial_cell_5deg"] + ctrl_b].dropna()
        r = ols_cluster_se(
            s["d_lag_delta_zsd_vis_star"].to_numpy(),
            np.column_stack([np.ones(len(s)), s[col].to_numpy(), s[ctrl_b].to_numpy()]),
            s["spatial_cell_5deg"].to_numpy(),
            col_names=["Intercept", col] + ctrl_b,
        )
        slope_scale_check[lab] = r["params"][col]

    scale_audit = {
        "n_lakes": int(len(sc_df)),
        "global_lakeatlas_vs_cmip6_025deg_twarm": _pair_scale(sc_df["t_warmest_mo_c"].to_numpy(), sc_df["cmip6_025deg_twarm_hist_c"].to_numpy()),
        "global_lakeatlas_vs_cmip6_025deg_tann": _pair_scale(sc_df["t_annual_mean_c"].to_numpy(), sc_df["cmip6_025deg_tann_hist_c"].to_numpy()),
        "global_lakeatlas_twarm_vs_era5_01deg_tmax": _pair_scale(sc_df["t_warmest_mo_c"].to_numpy(), sc_df["era5_pt_warmest_mo_tmax_c"].to_numpy()),
        "by_lake_area": scale_by_area,
        "by_elevation": scale_by_elev,
        "panel_b_thermal_slope_across_climate_scales": slope_scale_check,
    }

    print(
        f"  [OK] Hurdle Event-Integrated Extra Burden (RMST-45): Hist={burden_summary['historical']['hurdle_extra_rmst45_fix']['global_median_1e3_lakedays_per_dec']}k -> "
        f"SSP245 End={burden_summary['ssp245_end']['hurdle_extra_rmst45_fix']['global_median_1e3_lakedays_per_dec']}k "
        f"({burden_summary['ssp245_end']['hurdle_extra_rmst45_fix']['median_of_ratios_vs_hist']}x) -> "
        f"SSP585 End={burden_summary['ssp585_end']['hurdle_extra_rmst45_fix']['global_median_1e3_lakedays_per_dec']}k "
        f"({burden_summary['ssp585_end']['hurdle_extra_rmst45_fix']['median_of_ratios_vs_hist']}x) | "
        f"Old Stage4 SSP585 End={burden_summary['ssp585_end']['old_stage4_extra_lag_med_fix']['global_median_1e3_lakedays_per_dec']}k",
        flush=True,
    )
    print(
        f"  [OK] Joint Spatial-Boot T_warm* x 10-GCM Crossing (SSP585 End): "
        f"Spline4={crossing_joint['Spatial_5deg_Boot_Spline4_TwarmStar']['periods']['ssp585_end']['n_flipped_joint_median']} "
        f"[p10-p90: {crossing_joint['Spatial_5deg_Boot_Spline4_TwarmStar']['periods']['ssp585_end']['n_flipped_joint_p10_p90']}], "
        f"Linear={crossing_joint['Spatial_5deg_Boot_Linear_TwarmStar']['periods']['ssp585_end']['n_flipped_joint_median']} "
        f"[p10-p90: {crossing_joint['Spatial_5deg_Boot_Linear_TwarmStar']['periods']['ssp585_end']['n_flipped_joint_p10_p90']}] "
        f"(vs Fixed 14.75C={crossing_joint['Fixed_Constant_14.749C_Benchmark']['periods']['ssp585_end']['n_flipped_joint_median']})",
        flush=True,
    )
    print(
        f"  [OK] Synergy Test (Target Disturbed, Hurdle All-Storm RMST-45): "
        f"Mit={synergy_tests['hurdle_all_storm_rmst45_fix']['Target_Disturbed']['mitigation_alone_pct_med']}%, "
        f"R2={synergy_tests['hurdle_all_storm_rmst45_fix']['Target_Disturbed']['restoration_R2_alone_pct_med']}%, "
        f"Comb={synergy_tests['hurdle_all_storm_rmst45_fix']['Target_Disturbed']['combined_SSP245_R2_pct_med']}%, "
        f"Super-Additivity={synergy_tests['hurdle_all_storm_rmst45_fix']['Target_Disturbed']['super_additivity_pct_med']}% "
        f"(CI {synergy_tests['hurdle_all_storm_rmst45_fix']['Target_Disturbed']['super_additivity_pct_ci95']}) [{time.time()-t0:.1f}s]",
        flush=True,
    )

    return {
        "joint_regime_crossing_with_spatial_boot_twarm_star": crossing_joint,
        "event_integrated_hurdle_burden_summary": burden_summary,
        "mitigation_plus_restoration_synergy_test": synergy_tests,
        "climate_spatial_scale_consistency_audit": scale_audit,
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    t0 = time.time()
    cache = ensure_stage3b_enriched_cache()
    meta = json.loads(cache["meta"].read_text())
    yr_b_cols = meta["yr_b_cols"]

    obs_enr = pl.read_parquet(cache["obs"])
    pa_pd = pl.read_parquet(cache["pa"]).to_pandas()
    pb_pd = pl.read_parquet(cache["pb"]).to_pandas()

    p1, models_pkg = run_part1_two_stage_hurdle_aft(obs_enr, pa_pd)
    p2 = run_part2_cmip6_rectification(models_pkg, pb_pd, yr_b_cols)

    save_json(OUT_R1 / "r1_5_hurdle_cmip6_stats.json", {
        "module": "R1.5",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": get_git_commit(),
        "part1_two_stage_hurdle_aft": p1,
        "part2_cmip6_burden_uncertainty_and_synergy": p2,
        "total_elapsed_sec": round(time.time() - t0, 2),
    })
    print(f"\n[R1.5 DONE] Completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
