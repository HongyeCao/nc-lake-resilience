#!/usr/bin/env python3
"""
Module R1.2: Continuous Thermal Law Strengthening, Formal Model-Structure
Comparison (Linear vs. Piecewise/Davies vs. GAM Spline), Spatial-Block &
Two-Way Clustered Inference, Leave-One-Continent-Out Generalization,
GEE Real Lake Surface Water Temperature (MOD11A2 LSWT & ERA5-Land LMLT)
Physical Anchoring, and Within-Lake "Warm Summer vs. Cool Summer"
Space-for-Time Validation.

Outputs:
  - outputs/review_rectification/r1_2_thermal_stats.json
  - outputs/review_rectification/cache/r1_mod11a2_lswt_8day.parquet
  - outputs/review_rectification/cache/r1_era5_lmlt_clim.parquet
  - outputs/review_rectification/cache/r1_era5_annual_ws_temp.parquet
"""
from __future__ import annotations

import concurrent.futures
import gc
import json
import math
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import ee
import numpy as np
import pandas as pd
import patsy
import polars as pl
from scipy import stats

from stage_r1_common import (
    CACHE_R1,
    DATA_PROC,
    OUT_R1,
    ensure_stage3b_enriched_cache,
    get_git_commit,
    ols_cluster_se,
    save_json,
    within_lake_fe_ols_clustered,
)

GEE_PROJECT = "YOUR_GEE_PROJECT_ID"
START_YEAR = 2002
END_YEAR = 2024
N_DAYS = 8401
N_BOOT = 1000
BOOT_SEED = 20261219


def gee_retry(fn, context: str, max_attempts: int = 3) -> Any:
    last_err = None
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:
            last_err = exc
            wait = 2.0 ** attempt
            print(f"  [GEE WARN] {context} attempt {attempt}/{max_attempts} failed: {exc}; retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"GEE failed after {max_attempts} attempts in {context}: {last_err}") from last_err


# ---------------------------------------------------------------------------
# PART 1: Model Structure Comparison (Linear vs Piecewise/Davies vs Splines),
# Spatial-Block Bootstraps, Two-Way Clustering & Leave-One-Continent-Out
# ---------------------------------------------------------------------------

def _fit_panel_b_design(
    df: pd.DataFrame,
    y_col: str,
    x_cols: list[str],
    cl1: np.ndarray,
    cl2: np.ndarray | None = None,
) -> dict[str, Any]:
    y = df[y_col].to_numpy(dtype=np.float64)
    X = np.column_stack([np.ones(len(df), dtype=np.float64)] + [df[c].to_numpy(dtype=np.float64) for c in x_cols])
    return ols_cluster_se(y, X, cl1, clusters2=cl2, col_names=["Intercept"] + x_cols)


def _find_zero_crossing(grid_x: np.ndarray, curve_y: np.ndarray) -> float | None:
    """Find zero crossing where curve crosses from positive (cold) to negative (warm)."""
    for i in range(len(grid_x) - 1):
        y0, y1 = curve_y[i], curve_y[i + 1]
        if np.isfinite(y0) and np.isfinite(y1) and y0 >= 0.0 and y1 < 0.0:
            frac = y0 / (y0 - y1)
            return float(grid_x[i] + frac * (grid_x[i + 1] - grid_x[i]))
    return None


def _build_bspline_basis(x: np.ndarray, knots_ref: np.ndarray, df_spline: int) -> np.ndarray:
    """Deterministic natural cubic spline basis (cr) evaluated at x using fixed reference knots."""
    lo, hi = float(np.percentile(knots_ref, 1)), float(np.percentile(knots_ref, 99))
    xc = np.clip(x, lo, hi)
    ref_c = np.clip(knots_ref, lo, hi)
    # Build design info on reference
    dinfo = patsy.dmatrix(f"cr(x, df={df_spline}) - 1", {"x": ref_c}, return_type="dataframe").design_info
    B = np.asarray(patsy.build_design_matrices([dinfo], {"x": xc})[0], dtype=np.float64)
    return B


def run_part1_model_comparison_and_spatial_inference(
    pb_pd: pd.DataFrame, yr_b_cols: list[str]
) -> dict[str, Any]:
    print("\n[R1.2 Part 1] Model Comparison (Linear vs Piecewise/Davies vs Splines), Spatial-Block Bootstraps & LOCO...", flush=True)
    t0 = time.time()

    ctrl_cols = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols
    y_col = "d_lag_delta_zsd_vis_star"
    t_col = "t_warmest_mo_c"

    need = [y_col, t_col, "Hylak_id", "year_c", "Continent", "spatial_cell_5deg", "hybas_prefix4"] + ctrl_cols
    sub = pb_pd[need].replace([np.inf, -np.inf], np.nan).dropna().copy().reset_index(drop=True)
    n = len(sub)
    y = sub[y_col].to_numpy(dtype=np.float64)
    x_t = sub[t_col].to_numpy(dtype=np.float64)
    C = sub[ctrl_cols].to_numpy(dtype=np.float64)
    cl_lake = sub["Hylak_id"].to_numpy()
    cl_year = sub["year_c"].to_numpy()
    cl_cell5 = sub["spatial_cell_5deg"].to_numpy()
    cl_hybas = sub["hybas_prefix4"].to_numpy()

    # Helper to compute OLS metrics (AIC, BIC, RSS, R2) for any X_main (including intercept)
    def _eval_ols_fit(X_full: np.ndarray, k_eff: int | None = None) -> dict[str, Any]:
        beta, _, _, _ = np.linalg.lstsq(X_full, y, rcond=None)
        resid = y - X_full @ beta
        rss = float(np.sum(resid ** 2))
        tss = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - rss / max(tss, 1e-18)
        k_p = k_eff if k_eff is not None else X_full.shape[1]
        sigma2 = rss / n
        llf = -0.5 * n * (math.log(2.0 * math.pi * max(sigma2, 1e-18)) + 1.0)
        aic = 2.0 * (k_p + 1) - 2.0 * llf
        bic = math.log(n) * (k_p + 1) - 2.0 * llf
        return {"beta": beta, "resid": resid, "rss": rss, "r2": r2, "llf": llf, "aic": aic, "bic": bic, "k": k_p}

    # --- 1A. Model Comparison: Constant, Linear, Piecewise Hinge (grid-search), Quadratic, Splines df=3,4,5 ---
    X_const = np.column_stack([np.ones(n), C])
    fit_const = _eval_ols_fit(X_const)

    X_lin = np.column_stack([np.ones(n), x_t, C])
    fit_lin = _eval_ols_fit(X_lin)

    X_quad = np.column_stack([np.ones(n), x_t, x_t ** 2, C])
    fit_quad = _eval_ols_fit(X_quad)

    # Piecewise linear (hinge): y = b0 + b1*T + b2*max(0, T - psi) + C*g
    # Grid search psi in [8, 28] C (step 0.25 C) + Davies test!
    psi_grid = np.arange(8.0, 28.01, 0.25)
    pw_rss_list = []
    pw_wald_list = []
    pw_t_list = []
    best_pw = None
    best_pw_rss = np.inf
    for psi in psi_grid:
        hinge = np.maximum(0.0, x_t - psi)
        X_pw = np.column_stack([np.ones(n), x_t, hinge, C])
        f_pw = _eval_ols_fit(X_pw, k_eff=X_pw.shape[1] + 1)  # +1 df for estimated breakpoint psi
        # Cluster-robust Wald test on hinge coefficient (H0: b2 = 0)
        cl_res = ols_cluster_se(y, X_pw, cl_lake, col_names=["Intercept", "T", "hinge"] + ctrl_cols)
        t_hinge = float(cl_res["params"]["hinge"]["t"])
        pw_rss_list.append(f_pw["rss"])
        pw_t_list.append(abs(t_hinge))
        pw_wald_list.append(t_hinge ** 2)
        if f_pw["rss"] < best_pw_rss:
            best_pw_rss = f_pw["rss"]
            best_pw = {"psi": float(psi), "fit": f_pw, "cl_res": cl_res}

    # Exact Davies (1987, 2002) upper-bound p-value for sup_{|psi|} |T(psi)| (change-point test)
    # Upper bound: P(sup |T(psi)| > M) <= 2*Phi(-M) + V * exp(-0.5 * M^2) / pi
    # where total variation V = sum_j |T(psi_{j+1}) - T(psi_j)| (signed t-statistics)
    signed_t = np.array([
        float(ols_cluster_se(y, np.column_stack([np.ones(n), x_t, np.maximum(0.0, x_t - psi), C]), cl_lake)["params"]["x2"]["t"])
        for psi in psi_grid
    ])
    M_sup = float(np.max(np.abs(signed_t)))
    psi_at_sup = float(psi_grid[int(np.argmax(np.abs(signed_t)))])
    V_davies = float(np.sum(np.abs(np.diff(signed_t))))
    p_davies_upper = float(min(1.0, 2.0 * stats.norm.sf(M_sup) + (V_davies * math.exp(-0.5 * M_sup ** 2)) / math.pi))

    # F-test comparing Linear vs Piecewise (best psi, naive & +1 df) and Linear vs Splines
    spline_fits: dict[int, dict[str, Any]] = {}
    for df_s in [3, 4, 5]:
        B_s = _build_bspline_basis(x_t, x_t, df_s)
        X_sp = np.column_stack([B_s, C])  # cr() spans intercept
        f_sp = _eval_ols_fit(X_sp)
        # Nested F-test vs Linear (exact same df: df_s - 2 extra parameters)
        df_num = df_s - 2
        df_den = n - X_sp.shape[1]
        F_stat = ((fit_lin["rss"] - f_sp["rss"]) / max(df_num, 1)) / (f_sp["rss"] / max(df_den, 1))
        p_F = float(stats.f.sf(max(F_stat, 0.0), df_num, df_den))
        spline_fits[df_s] = {
            "fit": f_sp,
            "delta_aic_vs_linear": round(f_sp["aic"] - fit_lin["aic"], 3),
            "delta_bic_vs_linear": round(f_sp["bic"] - fit_lin["bic"], 3),
            "nested_F_vs_linear": round(float(F_stat), 4),
            "nested_F_p_vs_linear": p_F,
        }

    # --- 1B. 5-Fold Spatial-Block Cross-Validation (5x5 deg cells AND HydroBASINS L4) ---
    def _spatial_block_cv(group_arr: np.ndarray, n_folds: int = 5) -> dict[str, dict[str, float]]:
        uniq_g = np.unique(group_arr)
        # Deterministic hash fold assignment
        fold_map = {g: (hash(str(g)) & 0xFFFFFFFF) % n_folds for g in uniq_g}
        # Ensure deterministic across runs using MD5-free polynomial hash
        def _det_hash(s: str) -> int:
            h = 2166136261
            for ch in s:
                h = ((h ^ ord(ch)) * 16777619) & 0xFFFFFFFF
            return h % n_folds
        fold_map = {g: _det_hash(str(g)) for g in uniq_g}
        folds = np.array([fold_map[g] for g in group_arr])

        preds: dict[str, np.ndarray] = {
            "Constant": np.zeros(n),
            "Linear": np.zeros(n),
            "Quadratic": np.zeros(n),
            "Piecewise_Hinge": np.zeros(n),
            "Spline_df3": np.zeros(n),
            "Spline_df4": np.zeros(n),
            "Spline_df5": np.zeros(n),
        }
        for fk in range(n_folds):
            tr = folds != fk
            va = folds == fk
            y_tr, t_tr, C_tr = y[tr], x_t[tr], C[tr]
            t_va, C_va = x_t[va], C[va]

            # Constant
            Xc_tr = np.column_stack([np.ones(tr.sum()), C_tr])
            Xc_va = np.column_stack([np.ones(va.sum()), C_va])
            bc, _, _, _ = np.linalg.lstsq(Xc_tr, y_tr, rcond=None)
            preds["Constant"][va] = Xc_va @ bc

            # Linear
            Xl_tr = np.column_stack([np.ones(tr.sum()), t_tr, C_tr])
            Xl_va = np.column_stack([np.ones(va.sum()), t_va, C_va])
            bl, _, _, _ = np.linalg.lstsq(Xl_tr, y_tr, rcond=None)
            preds["Linear"][va] = Xl_va @ bl

            # Quadratic
            Xq_tr = np.column_stack([np.ones(tr.sum()), t_tr, t_tr ** 2, C_tr])
            Xq_va = np.column_stack([np.ones(va.sum()), t_va, t_va ** 2, C_va])
            bq, _, _, _ = np.linalg.lstsq(Xq_tr, y_tr, rcond=None)
            preds["Quadratic"][va] = Xq_va @ bq

            # Piecewise (refit optimal psi inside training fold!)
            best_psi_tr = 15.0
            best_r_tr = np.inf
            best_bpw = None
            for psi in np.arange(8.0, 28.01, 0.5):
                Xp_tr = np.column_stack([np.ones(tr.sum()), t_tr, np.maximum(0.0, t_tr - psi), C_tr])
                bp, _, _, _ = np.linalg.lstsq(Xp_tr, y_tr, rcond=None)
                r_tr = float(np.sum((y_tr - Xp_tr @ bp) ** 2))
                if r_tr < best_r_tr:
                    best_r_tr = r_tr
                    best_psi_tr = float(psi)
                    best_bpw = bp
            Xp_va = np.column_stack([np.ones(va.sum()), t_va, np.maximum(0.0, t_va - best_psi_tr), C_va])
            preds["Piecewise_Hinge"][va] = Xp_va @ best_bpw

            # Splines df=3,4,5 (knots built strictly on training fold)
            for df_s in [3, 4, 5]:
                lo_f, hi_f = float(np.percentile(t_tr, 1)), float(np.percentile(t_tr, 99))
                dinfo = patsy.dmatrix(
                    f"cr(x, df={df_s}) - 1", {"x": np.clip(t_tr, lo_f, hi_f)}, return_type="dataframe"
                ).design_info
                B_tr = np.asarray(patsy.build_design_matrices([dinfo], {"x": np.clip(t_tr, lo_f, hi_f)})[0], dtype=np.float64)
                B_va = np.asarray(patsy.build_design_matrices([dinfo], {"x": np.clip(t_va, lo_f, hi_f)})[0], dtype=np.float64)
                Xs_tr = np.column_stack([B_tr, C_tr])
                Xs_va = np.column_stack([B_va, C_va])
                bs, _, _, _ = np.linalg.lstsq(Xs_tr, y_tr, rcond=None)
                preds[f"Spline_df{df_s}"][va] = Xs_va @ bs

        out_cv = {}
        lin_mse = float(np.mean((y - preds["Linear"]) ** 2))
        for mname, pr in preds.items():
            mse = float(np.mean((y - pr) ** 2))
            rmse = math.sqrt(mse)
            mae = float(np.mean(np.abs(y - pr)))
            out_cv[mname] = {
                "cv_rmse": round(rmse, 6),
                "cv_mae": round(mae, 6),
                "cv_mse_diff_vs_linear": round(mse - lin_mse, 8),
                "cv_r2": round(1.0 - mse / float(np.var(y)), 6),
            }
        return out_cv

    cv_cell5 = _spatial_block_cv(cl_cell5, n_folds=5)
    cv_hybas = _spatial_block_cv(cl_hybas, n_folds=5)

    # --- 1C. Multi-Granularity Clustered SEs (Lake, 5x5 Cell, HydroBASINS, Two-Way Lake+Year, Cell+Year) ---
    lin_se_suite: dict[str, Any] = {}
    for label, c1, c2 in [
        ("Lake_Clustered", cl_lake, None),
        ("Spatial_5deg_Clustered", cl_cell5, None),
        ("HydroBASINS_L4_Clustered", cl_hybas, None),
        ("TwoWay_Lake_Year_CGM", cl_lake, cl_year),
        ("TwoWay_Spatial5deg_Year_CGM", cl_cell5, cl_year),
    ]:
        res = ols_cluster_se(y, X_lin, c1, clusters2=c2, col_names=["Intercept", t_col] + ctrl_cols)
        b0 = res["params"]["Intercept"]["coef"]
        b1 = res["params"][t_col]["coef"]
        # Zero-crossing at sample mean of controls (which are ~0 in matched pairs; evaluate exact mean C)
        c_mean = C.mean(axis=0)
        b0_adj = float(b0 + np.dot(c_mean, res["beta"][2:]))
        zc = -b0_adj / b1
        # Delta-method SE for zc = -(b0 + c_mean' g) / b1
        grad = np.zeros(X_lin.shape[1], dtype=np.float64)
        grad[0] = -1.0 / b1
        grad[1] = b0_adj / (b1 ** 2)
        grad[2:] = -c_mean / b1
        se_zc = float(math.sqrt(max(float(grad @ res["V"] @ grad), 1e-18)))
        t_crit = float(stats.t.ppf(0.975, df=res["df_t"]))
        lin_se_suite[label] = {
            "n_pairs": res["n"],
            "clusters": res["clusters"],
            "slope_per_degC": round(b1, 6),
            "slope_se": round(res["params"][t_col]["se"], 6),
            "slope_t": round(res["params"][t_col]["t"], 4),
            "slope_p": res["params"][t_col]["p"],
            "slope_ci95": [round(v, 6) for v in res["params"][t_col]["ci95"]],
            "linear_zero_crossing_c": round(zc, 3),
            "linear_zc_delta_se_c": round(se_zc, 3),
            "linear_zc_delta_ci95_c": [round(zc - t_crit * se_zc, 3), round(zc + t_crit * se_zc, 3)],
        }

    # --- 1D. 1,000-Rep Block Bootstraps (Lake, 5x5deg Spatial Grid, HydroBASINS L4) ---
    # Compute BOTH linear slope/ZC and Spline df=4 ZC!
    t_grid = np.linspace(5.0, 32.0, 271)
    B_sp4_full = _build_bspline_basis(x_t, x_t, 4)
    B_sp4_grid = _build_bspline_basis(t_grid, x_t, 4)
    X_sp4_full = np.column_stack([B_sp4_full, C])
    c_mean = C.mean(axis=0)

    def _run_block_bootstrap(group_arr: np.ndarray, seed: int) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        codes, uniq = pd.factorize(group_arr, sort=True)
        G = len(uniq)
        # Pre-compute per-group sufficient statistics (X'X, X'y) for blazing-fast exact block bootstrap!
        # Linear: p_lin = X_lin.shape[1]
        p_lin = X_lin.shape[1]
        p_sp4 = X_sp4_full.shape[1]
        XtX_lin_g = np.zeros((G, p_lin, p_lin), dtype=np.float64)
        Xty_lin_g = np.zeros((G, p_lin), dtype=np.float64)
        XtX_sp4_g = np.zeros((G, p_sp4, p_sp4), dtype=np.float64)
        Xty_sp4_g = np.zeros((G, p_sp4), dtype=np.float64)
        cnt_g = np.zeros(G, dtype=np.float64)
        Csum_g = np.zeros((G, C.shape[1]), dtype=np.float64)

        order = np.argsort(codes, kind="mergesort")
        c_ord = codes[order]
        starts = np.searchsorted(c_ord, np.arange(G), side="left")
        ends = np.searchsorted(c_ord, np.arange(G), side="right")
        for g in range(G):
            idx_g = order[starts[g] : ends[g]]
            cnt_g[g] = len(idx_g)
            yg = y[idx_g]
            Xl = X_lin[idx_g]
            Xs = X_sp4_full[idx_g]
            XtX_lin_g[g] = Xl.T @ Xl
            Xty_lin_g[g] = Xl.T @ yg
            XtX_sp4_g[g] = Xs.T @ Xs
            Xty_sp4_g[g] = Xs.T @ yg
            Csum_g[g] = C[idx_g].sum(axis=0)

        boot_lin_slopes = np.empty(N_BOOT, dtype=np.float64)
        boot_lin_zcs = np.full(N_BOOT, np.nan, dtype=np.float64)
        boot_sp4_zcs = np.full(N_BOOT, np.nan, dtype=np.float64)
        reg_lin = 1e-10 * np.eye(p_lin)
        reg_sp4 = 1e-10 * np.eye(p_sp4)

        for b in range(N_BOOT):
            w = rng.multinomial(G, np.full(G, 1.0 / G)).astype(np.float64)
            n_b = float(np.dot(w, cnt_g))
            c_bar_b = (w @ Csum_g) / max(n_b, 1.0)

            A_l = np.tensordot(w, XtX_lin_g, axes=(0, 0)) + reg_lin
            rhs_l = w @ Xty_lin_g
            beta_l = np.linalg.solve(A_l, rhs_l)
            boot_lin_slopes[b] = beta_l[1]
            if beta_l[1] < -1e-6:
                b0_b = beta_l[0] + float(np.dot(c_bar_b, beta_l[2:]))
                zc_l = -b0_b / beta_l[1]
                if 0.0 <= zc_l <= 35.0:
                    boot_lin_zcs[b] = zc_l

            A_s = np.tensordot(w, XtX_sp4_g, axes=(0, 0)) + reg_sp4
            rhs_s = w @ Xty_sp4_g
            beta_s = np.linalg.solve(A_s, rhs_s)
            curve_b = B_sp4_grid @ beta_s[:4] + float(np.dot(c_bar_b, beta_s[4:]))
            zc_s = _find_zero_crossing(t_grid, curve_b)
            if zc_s is not None:
                boot_sp4_zcs[b] = zc_s

        # Point estimates
        beta_l0 = fit_lin["beta"]
        b0_0 = beta_l0[0] + float(np.dot(c_mean, beta_l0[2:]))
        zc_l0 = float(-b0_0 / beta_l0[1])

        beta_s0 = spline_fits[4]["fit"]["beta"]
        curve_s0 = B_sp4_grid @ beta_s0[:4] + float(np.dot(c_mean, beta_s0[4:]))
        zc_s0 = _find_zero_crossing(t_grid, curve_s0)

        v_lin = boot_lin_zcs[np.isfinite(boot_lin_zcs)]
        v_sp4 = boot_sp4_zcs[np.isfinite(boot_sp4_zcs)]
        return {
            "n_blocks": int(G),
            "n_boot": N_BOOT,
            "linear_slope_hat": round(float(beta_l0[1]), 6),
            "linear_slope_boot_se": round(float(np.std(boot_lin_slopes, ddof=1)), 6),
            "linear_slope_boot_ci95": [round(float(np.percentile(boot_lin_slopes, 2.5)), 6), round(float(np.percentile(boot_lin_slopes, 97.5)), 6)],
            "linear_slope_boot_p": round(float(2.0 * min(np.mean(boot_lin_slopes >= 0), np.mean(boot_lin_slopes <= 0))), 6),
            "linear_zc_hat_c": round(zc_l0, 3),
            "linear_zc_valid_frac": round(len(v_lin) / N_BOOT, 4),
            "linear_zc_boot_ci95_c": [round(float(np.percentile(v_lin, 2.5)), 3), round(float(np.percentile(v_lin, 97.5)), 3)] if len(v_lin) >= 20 else None,
            "spline_df4_zc_hat_c": round(float(zc_s0), 3) if zc_s0 is not None else None,
            "spline_df4_valid_frac": round(len(v_sp4) / N_BOOT, 4),
            "spline_df4_zc_boot_ci95_c": [round(float(np.percentile(v_sp4, 2.5)), 3), round(float(np.percentile(v_sp4, 97.5)), 3)] if len(v_sp4) >= 20 else None,
            "spline_df4_zc_boot_p10_p90_c": [round(float(np.percentile(v_sp4, 10)), 3), round(float(np.percentile(v_sp4, 90)), 3)] if len(v_sp4) >= 20 else None,
            "_boot_sp4_zcs": boot_sp4_zcs,  # saved to cache for R1.5 joint propagation!
            "_boot_lin_zcs": boot_lin_zcs,
        }

    boot_lake = _run_block_bootstrap(cl_lake, BOOT_SEED)
    boot_cell5 = _run_block_bootstrap(cl_cell5, BOOT_SEED + 1)
    boot_hybas = _run_block_bootstrap(cl_hybas, BOOT_SEED + 2)

    # Save spatial-block bootstrap T_warm* draws to cache for Module R1.5!
    np.savez(
        CACHE_R1 / "r1_spatial_bootstrap_twarm_star.npz",
        lake_sp4_zcs=boot_lake.pop("_boot_sp4_zcs"),
        lake_lin_zcs=boot_lake.pop("_boot_lin_zcs"),
        cell5_sp4_zcs=boot_cell5.pop("_boot_sp4_zcs"),
        cell5_lin_zcs=boot_cell5.pop("_boot_lin_zcs"),
        hybas_sp4_zcs=boot_hybas.pop("_boot_sp4_zcs"),
        hybas_lin_zcs=boot_hybas.pop("_boot_lin_zcs"),
    )

    # --- 1E. Leave-One-Continent-Out (LOCO) Generalization Test ---
    loco_results: dict[str, Any] = {}
    for cont in sorted(sub["Continent"].unique()):
        m = (sub["Continent"] != cont).to_numpy()
        sub_c = sub.loc[m]
        y_c = y[m]
        xt_c = x_t[m]
        C_c = C[m]
        cl_c = cl_cell5[m]
        Xl_c = np.column_stack([np.ones(m.sum()), xt_c, C_c])
        res_c = ols_cluster_se(y_c, Xl_c, cl_c, col_names=["Intercept", t_col] + ctrl_cols)
        b0_c = res_c["beta"][0] + float(np.dot(C_c.mean(axis=0), res_c["beta"][2:]))
        b1_c = float(res_c["beta"][1])
        zc_lin_c = float(-b0_c / b1_c) if b1_c < 0 else None

        B_c = _build_bspline_basis(xt_c, xt_c, 4)
        B_gc = _build_bspline_basis(t_grid, xt_c, 4)
        Xs_c = np.column_stack([B_c, C_c])
        bs_c, _, _, _ = np.linalg.lstsq(Xs_c, y_c, rcond=None)
        zc_sp_c = _find_zero_crossing(t_grid, B_gc @ bs_c[:4] + float(np.dot(C_c.mean(axis=0), bs_c[4:])))

        loco_results[f"Drop_{cont}"] = {
            "dropped_continent": str(cont),
            "n_pairs_retained": int(m.sum()),
            "n_lakes_retained": int(sub_c["Hylak_id"].nunique()),
            "slope_per_degC": round(b1_c, 6),
            "slope_se_cell5": round(res_c["params"][t_col]["se"], 6),
            "slope_p_cell5": res_c["params"][t_col]["p"],
            "linear_zero_crossing_c": round(zc_lin_c, 3) if zc_lin_c is not None else None,
            "spline_df4_zero_crossing_c": round(zc_sp_c, 3) if zc_sp_c is not None else None,
        }

    # Model comparison summary table
    model_table = {
        "Constant_NoTemp": {"k": fit_const["k"], "aic": round(fit_const["aic"], 2), "bic": round(fit_const["bic"], 2), "r2": round(fit_const["r2"], 6), "delta_aic_vs_linear": round(fit_const["aic"] - fit_lin["aic"], 3), "delta_bic_vs_linear": round(fit_const["bic"] - fit_lin["bic"], 3)},
        "Linear": {"k": fit_lin["k"], "aic": round(fit_lin["aic"], 2), "bic": round(fit_lin["bic"], 2), "r2": round(fit_lin["r2"], 6), "delta_aic_vs_linear": 0.0, "delta_bic_vs_linear": 0.0},
        "Quadratic": {"k": fit_quad["k"], "aic": round(fit_quad["aic"], 2), "bic": round(fit_quad["bic"], 2), "r2": round(fit_quad["r2"], 6), "delta_aic_vs_linear": round(fit_quad["aic"] - fit_lin["aic"], 3), "delta_bic_vs_linear": round(fit_quad["bic"] - fit_lin["bic"], 3)},
        "Piecewise_Hinge": {
            "k": best_pw["fit"]["k"],
            "best_breakpoint_psi_c": round(best_pw["psi"], 2),
            "slope_below_psi": round(float(best_pw["cl_res"]["params"]["T"]["coef"]), 6),
            "slope_change_hinge": round(float(best_pw["cl_res"]["params"]["hinge"]["coef"]), 6),
            "hinge_p_naive_lake_cl": best_pw["cl_res"]["params"]["hinge"]["p"],
            "aic": round(best_pw["fit"]["aic"], 2),
            "bic": round(best_pw["fit"]["bic"], 2),
            "r2": round(best_pw["fit"]["r2"], 6),
            "delta_aic_vs_linear": round(best_pw["fit"]["aic"] - fit_lin["aic"], 3),
            "delta_bic_vs_linear": round(best_pw["fit"]["bic"] - fit_lin["bic"], 3),
        },
        "Spline_df3": {"k": spline_fits[3]["fit"]["k"], "aic": round(spline_fits[3]["fit"]["aic"], 2), "bic": round(spline_fits[3]["fit"]["bic"], 2), "r2": round(spline_fits[3]["fit"]["r2"], 6), "delta_aic_vs_linear": spline_fits[3]["delta_aic_vs_linear"], "delta_bic_vs_linear": spline_fits[3]["delta_bic_vs_linear"], "nested_F_p_vs_linear": spline_fits[3]["nested_F_p_vs_linear"]},
        "Spline_df4": {"k": spline_fits[4]["fit"]["k"], "aic": round(spline_fits[4]["fit"]["aic"], 2), "bic": round(spline_fits[4]["fit"]["bic"], 2), "r2": round(spline_fits[4]["fit"]["r2"], 6), "delta_aic_vs_linear": spline_fits[4]["delta_aic_vs_linear"], "delta_bic_vs_linear": spline_fits[4]["delta_bic_vs_linear"], "nested_F_p_vs_linear": spline_fits[4]["nested_F_p_vs_linear"]},
        "Spline_df5": {"k": spline_fits[5]["fit"]["k"], "aic": round(spline_fits[5]["fit"]["aic"], 2), "bic": round(spline_fits[5]["fit"]["bic"], 2), "r2": round(spline_fits[5]["fit"]["r2"], 6), "delta_aic_vs_linear": spline_fits[5]["delta_aic_vs_linear"], "delta_bic_vs_linear": spline_fits[5]["delta_bic_vs_linear"], "nested_F_p_vs_linear": spline_fits[5]["nested_F_p_vs_linear"]},
    }

    davies_test = {
        "psi_search_range_c": [8.0, 28.0],
        "sup_abs_t": round(M_sup, 4),
        "psi_at_sup_t_c": round(psi_at_sup, 2),
        "total_variation_V": round(V_davies, 4),
        "davies_upper_bound_p": round(p_davies_upper, 4),
        "interpretation": (
            "No statistically significant structural breakpoint (Davies p >= 0.05)"
            if p_davies_upper >= 0.05
            else "Statistically significant structural breakpoint detected (Davies p < 0.05)"
        ),
    }

    print(
        f"  [OK] Model Comparison: Linear dAIC=0 (BIC={fit_lin['bic']:.1f}) vs Piecewise dAIC={model_table['Piecewise_Hinge']['delta_aic_vs_linear']:+.2f} "
        f"(Davies sup|t|={M_sup:.2f}, p={p_davies_upper:.4f}) vs Spline4 dAIC={model_table['Spline_df4']['delta_aic_vs_linear']:+.2f} "
        f"(F-test p={spline_fits[4]['nested_F_p_vs_linear']:.4f})",
        flush=True,
    )
    print(
        f"  [OK] Spatial-Block Boot (5deg, {boot_cell5['n_blocks']} cells): slope={boot_cell5['linear_slope_hat']:.5f} "
        f"CI={boot_cell5['linear_slope_boot_ci95']}, Lin ZC={boot_cell5['linear_zc_hat_c']} {boot_cell5['linear_zc_boot_ci95_c']}, "
        f"Sp4 ZC={boot_cell5['spline_df4_zc_hat_c']} {boot_cell5['spline_df4_zc_boot_ci95_c']} | "
        f"Two-way Lake+Year p={lin_se_suite['TwoWay_Lake_Year_CGM']['slope_p']:.2e} [{time.time()-t0:.1f}s]",
        flush=True,
    )

    return {
        "model_comparison_aic_bic": model_table,
        "davies_breakpoint_test": davies_test,
        "spatial_block_cv_5deg": cv_cell5,
        "spatial_block_cv_hybas_l4": cv_hybas,
        "clustered_se_and_twoway_cgm": lin_se_suite,
        "block_bootstraps_1000": {
            "Lake_Block": boot_lake,
            "Spatial_5deg_Block": boot_cell5,
            "HydroBASINS_L4_Block": boot_hybas,
        },
        "leave_one_continent_out": loco_results,
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# PART 2: GEE Real Lake Surface Water Temperature (MOD11A2 LSWT + ERA5 LMLT)
# ---------------------------------------------------------------------------

def extract_or_load_gee_lswt() -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Extract (with checkpointing) 100% real GEE lake surface water temperatures
    across all 3,559 study lakes (2002-2024):
      1) MODIS/061/MOD11A2 8-day daytime LST_Day_1km (QA-filtered QC_Day&3 <= 1)
         sampled directly at pure-water core centroids (scale=1000m).
      2) ECMWF/ERA5_LAND/MONTHLY_AGGR lake_mix_layer_temperature (2002-2024, 276 mos)
         at 11132m (buffer 8km) for independent physical cross-validation.
    """
    mod_path = CACHE_R1 / "r1_mod11a2_lswt_8day.parquet"
    era_path = CACHE_R1 / "r1_era5_lmlt_clim.parquet"
    if mod_path.exists() and era_path.exists():
        return pl.read_parquet(mod_path), pl.read_parquet(era_path)

    print("\n[R1.2 Part 2] Extracting Real GEE LSWT (MODIS MOD11A2 8-day + ERA5-Land LMLT) for 3,559 lakes...", flush=True)
    t0 = time.time()
    ee.Initialize(project=GEE_PROJECT)

    opt_hids = set(
        pl.scan_parquet(DATA_PROC / "stage1_global_optical_clarity.parquet")
        .select("Hylak_id").unique().collect()["Hylak_id"].to_list()
    )
    lakes = (
        pl.read_parquet(DATA_PROC / "stage1_global_lakes.parquet")
        .filter(pl.col("has_complete_era5") & pl.col("Hylak_id").is_in(list(opt_hids)))
        .select(["Hylak_id", "core_lon", "core_lat"])
        .with_columns(
            (pl.col("core_lon") / 10.0).floor().cast(pl.Int32).alias("_gx"),
            (pl.col("core_lat") / 10.0).floor().cast(pl.Int32).alias("_gy"),
        )
        .sort(["_gx", "_gy", "core_lon", "core_lat", "Hylak_id"])
    )
    rows = lakes.select(["Hylak_id", "core_lon", "core_lat"]).to_dicts()
    batch_size = 300
    batches = [rows[i : i + batch_size] for i in range(0, len(rows), batch_size)]

    ckpt_dir = CACHE_R1 / "gee_lswt_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # --- 2A. ERA5-Land MONTHLY lake_mix_layer_temperature (12 batches x 1 call) ---
    if not era_path.exists():
        print(f"  [GEE 2A] ERA5-Land monthly lake_mix_layer_temperature ({len(batches)} batches)...", flush=True)

        def _run_era_batch(item: tuple[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
            b_idx, batch = item
            ck = ckpt_dir / f"era_lmlt_b{b_idx:02d}.parquet"
            if ck.exists():
                return pl.read_parquet(ck).to_dicts()

            def _call() -> dict[str, Any]:
                feats = [
                    ee.Feature(
                        ee.Geometry.Point([r["core_lon"], r["core_lat"]]).buffer(8000),
                        {"Hylak_id": int(r["Hylak_id"])},
                    )
                    for r in batch
                ]
                fc = ee.FeatureCollection(feats)
                ic = (
                    ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
                    .filterDate("2002-01-01", "2025-01-01")
                    .select("lake_mix_layer_temperature")
                )
                res = ic.toBands().reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=11132, tileScale=4)
                return res.select(res.first().propertyNames(), retainGeometry=False).getInfo()

            info = gee_retry(_call, f"era_lmlt_b{b_idx}")
            out_rows = []
            for feat in info.get("features", []):
                props = feat["properties"]
                hid = int(props["Hylak_id"])
                mo_vals: dict[int, list[float]] = {m: [] for m in range(1, 13)}
                all_vals: list[float] = []
                for k, v in props.items():
                    if k.endswith("_lake_mix_layer_temperature") and v is not None:
                        val_c = float(v) - 273.15
                        mo = int(k[4:6])
                        mo_vals[mo].append(val_c)
                        all_vals.append(val_c)
                mo_means = [float(np.mean(mo_vals[m])) if mo_vals[m] else np.nan for m in range(1, 13)]
                valid_mo = [v for v in mo_means if np.isfinite(v)]
                out_rows.append({
                    "Hylak_id": hid,
                    "era_lmlt_warmest_mo_c": max(valid_mo) if valid_mo else None,
                    "era_lmlt_annual_mean_c": float(np.mean(all_vals)) if all_vals else None,
                    **{f"era_lmlt_m{m:02d}": (mo_means[m - 1] if np.isfinite(mo_means[m - 1]) else None) for m in range(1, 13)},
                })
            pl.DataFrame(out_rows).write_parquet(ck, compression="zstd")
            return out_rows

        all_era_rows: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for res_b in pool.map(_run_era_batch, enumerate(batches)):
                all_era_rows.extend(res_b)
        era_df = pl.DataFrame(all_era_rows).sort("Hylak_id")
        era_df.write_parquet(era_path, compression="zstd")
        print(f"  [OK] ERA5-Land LMLT climatology extracted for {era_df.height:,} lakes [{time.time()-t0:.1f}s].", flush=True)
    else:
        era_df = pl.read_parquet(era_path)

    # --- 2B. MODIS MOD11A2 8-day daytime LST_Day_1km (QA-masked) across 2002-2024 ---
    # 12 batches x 4 chunks of 6 years = 48 GEE calls (~60-90s total!)
    if not mod_path.exists():
        yr_chunks = [(2002, 2007), (2008, 2013), (2014, 2019), (2020, 2024)]
        jobs = [(b_idx, y0, y1, batch) for b_idx, batch in enumerate(batches) for (y0, y1) in yr_chunks]
        print(f"  [GEE 2B] MODIS/061/MOD11A2 8-day QA-masked LST_Day_1km ({len(jobs)} jobs)...", flush=True)

        def _run_mod_job(job: tuple[int, int, int, list[dict[str, Any]]]) -> Path:
            b_idx, y0, y1, batch = job
            ck = ckpt_dir / f"mod11a2_b{b_idx:02d}_{y0}_{y1}.parquet"
            if ck.exists():
                return ck

            def _call() -> dict[str, Any]:
                feats = [
                    ee.Feature(
                        ee.Geometry.Point([r["core_lon"], r["core_lat"]]),
                        {"Hylak_id": int(r["Hylak_id"])},
                    )
                    for r in batch
                ]
                fc = ee.FeatureCollection(feats)

                def _qa_mask(img: ee.Image) -> ee.Image:
                    qa = img.select("QC_Day")
                    # Mandatory QA bits 0-1: 0=good quality, 1=other quality (valid LST produced)
                    good = qa.bitwiseAnd(3).lte(1)
                    lst_c = img.select("LST_Day_1km").updateMask(good).multiply(0.02).subtract(273.15)
                    return lst_c.rename("lst").copyProperties(img, ["system:time_start"])

                ic = (
                    ee.ImageCollection("MODIS/061/MOD11A2")
                    .filterDate(f"{y0}-01-01", f"{y1 + 1}-01-01")
                    .map(_qa_mask)
                )
                res = ic.toBands().reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=1000, tileScale=4)
                return res.select(res.first().propertyNames(), retainGeometry=False).getInfo()

            info = gee_retry(_call, f"mod11a2_b{b_idx}_{y0}_{y1}")
            hids: list[int] = []
            dates_s: list[str] = []
            vals: list[float] = []
            for feat in info.get("features", []):
                props = feat["properties"]
                hid = int(props["Hylak_id"])
                for k, v in props.items():
                    if k.endswith("_lst") and v is not None:
                        # Band name format: YYYY_MM_DD_lst
                        ds = k[:10].replace("_", "-")
                        fv = float(v)
                        if -40.0 <= fv <= 55.0:
                            hids.append(hid)
                            dates_s.append(ds)
                            vals.append(fv)
            df_p = pl.DataFrame({
                "Hylak_id": pl.Series(hids, dtype=pl.Int64),
                "comp_date": pl.Series(dates_s, dtype=pl.Utf8).str.to_date("%Y-%m-%d"),
                "lswt_c": pl.Series(vals, dtype=pl.Float32),
            })
            df_p.write_parquet(ck, compression="zstd")
            return ck

        done_cnt = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for _ in pool.map(_run_mod_job, jobs):
                done_cnt += 1
                if done_cnt % 12 == 0 or done_cnt == len(jobs):
                    print(f"    MOD11A2 progress: {done_cnt}/{len(jobs)} jobs [{time.time()-t0:.1f}s]", flush=True)

        mod_df = (
            pl.scan_parquet(str(ckpt_dir / "mod11a2_*.parquet"))
            .sort(["Hylak_id", "comp_date"])
            .collect()
        )
        mod_df.write_parquet(mod_path, compression="zstd")
        print(
            f"  [OK] MODIS MOD11A2 8-day LSWT saved: {mod_df.height:,} obs across {mod_df['Hylak_id'].n_unique():,} lakes [{time.time()-t0:.1f}s].",
            flush=True,
        )
    else:
        mod_df = pl.read_parquet(mod_path)

    return mod_df, era_df


def run_part2_lswt_physical_anchoring(
    pb_pd: pd.DataFrame, yr_b_cols: list[str]
) -> dict[str, Any]:
    mod_df, era_df = extract_or_load_gee_lswt()
    print("\n[R1.2 Part 2] Analyzing LSWT Pre-Storm Warming & Replacing Air Temp with LSWT...", flush=True)
    t0 = time.time()

    # 1. Compute MOD11A2 lake-month climatology & warmest-month LSWT (only ice-free / water months >= 0 C)
    mod_m = mod_df.with_columns(
        pl.col("comp_date").dt.month().alias("month"),
        pl.col("comp_date").dt.year().alias("year"),
        (pl.col("comp_date") - pl.date(2002, 1, 1)).dt.total_days().cast(pl.Int32).alias("comp_idx"),
    )
    # Lake-month climatological LSWT
    lm_clim = mod_m.group_by(["Hylak_id", "month"]).agg(
        pl.col("lswt_c").mean().alias("mu_lswt_mo"),
        pl.len().alias("n_mo"),
    )
    # Warmest-month LSWT climatology per lake (require >= 5 obs in a month)
    mod_clim_lake = (
        lm_clim.filter(pl.col("n_mo") >= 5)
        .group_by("Hylak_id")
        .agg(
            pl.col("mu_lswt_mo").max().alias("mod_lswt_warmest_mo_c"),
            pl.col("mu_lswt_mo").mean().alias("mod_lswt_annual_mean_c"),
        )
    )
    # Deseasonalized 8-day LSWT anomaly
    mod_anom = (
        mod_m.join(lm_clim.select(["Hylak_id", "month", "mu_lswt_mo"]), on=["Hylak_id", "month"], how="left")
        .with_columns((pl.col("lswt_c") - pl.col("mu_lswt_mo")).alias("lswt_anom_c"))
        .sort(["Hylak_id", "comp_idx"])
    )

    # Vectorized lookup of pre-storm 14-day LSWT anomaly [-16, -3] before storm_end_date
    # Note: MOD11A2 comp_date is the START of the 8-day composite [comp_idx, comp_idx+7];
    # midpoint is comp_idx + 3.5. Strict pre-storm requires composite ends before storm_start (comp_idx + 7 < e - 2)
    # and overlaps [-16, -3]: comp_idx >= e - 20 and comp_idx + 7 < e - 2 => comp_idx in [e - 20, e - 10].
    # Also check relaxed midpoint window [e - 16, e - 3] (comp_idx + 3 in [e - 16, e - 3] => comp_idx in [e - 19, e - 6]).
    mh = mod_anom["Hylak_id"].to_numpy()
    mi = mod_anom["comp_idx"].to_numpy()
    ma = mod_anom["lswt_anom_c"].to_numpy().astype(np.float64)
    mr = mod_anom["lswt_c"].to_numpy().astype(np.float64)

    mu_h, m_sp, m_cnt = np.unique(mh, return_index=True, return_counts=True)
    mod_map = {
        int(h): (mi[sp : sp + c], ma[sp : sp + c], mr[sp : sp + c])
        for h, sp, c in zip(mu_h, m_sp, m_cnt)
    }

    def _lookup_pre_lswt(hids: np.ndarray, dates_col: pd.Series, lo_off: int, hi_off: int) -> tuple[np.ndarray, np.ndarray]:
        e_idx = (pd.to_datetime(dates_col) - pd.Timestamp("2002-01-01")).dt.days.to_numpy(dtype=np.int32)
        out_anom = np.full(len(hids), np.nan, dtype=np.float64)
        out_raw = np.full(len(hids), np.nan, dtype=np.float64)
        for i in range(len(hids)):
            tup = mod_map.get(int(hids[i]))
            if tup is None:
                continue
            ci, ca, cr = tup
            lo = int(np.searchsorted(ci, e_idx[i] + lo_off, side="left"))
            hi = int(np.searchsorted(ci, e_idx[i] + hi_off, side="right"))
            if hi > lo:
                out_anom[i] = float(np.mean(ca[lo:hi]))
                out_raw[i] = float(np.mean(cr[lo:hi]))
        return out_anom, out_raw

    pb = pb_pd.copy()
    pb = pb.merge(mod_clim_lake.to_pandas(), on="Hylak_id", how="left")
    pb = pb.merge(era_df.select(["Hylak_id", "era_lmlt_warmest_mo_c", "era_lmlt_annual_mean_c"]).to_pandas(), on="Hylak_id", how="left")

    # Strict non-straddling pre-storm [-20, -10] (comp_end <= e-3) and midpoint [-19, -6]
    pre_a_c, pre_r_c = _lookup_pre_lswt(pb["Hylak_id"].to_numpy(), pb["storm_end_date_c"], -20, -10)
    pre_a_i, pre_r_i = _lookup_pre_lswt(pb["Hylak_id"].to_numpy(), pb["storm_end_date_i"], -20, -10)
    pb["pre_lswt_anom_c"] = pre_a_c
    pb["pre_lswt_anom_i"] = pre_a_i
    pb["d_pre_lswt_anom"] = pre_a_c - pre_a_i
    pb["d_pre_lswt_raw"] = pre_r_c - pre_r_i
    pb["d_pre_air_anom"] = pb["ant14_mean_tmax_anom_c"] - pb["ant14_mean_tmax_anom_i"]

    # Also midpoint window check [-19, -6]
    pre_a_c_mid, _ = _lookup_pre_lswt(pb["Hylak_id"].to_numpy(), pb["storm_end_date_c"], -19, -6)
    pre_a_i_mid, _ = _lookup_pre_lswt(pb["Hylak_id"].to_numpy(), pb["storm_end_date_i"], -19, -6)
    pb["d_pre_lswt_anom_mid"] = pre_a_c_mid - pre_a_i_mid

    # 2. Check correlation between Air T_warm, MOD11A2 T_LSWT_warm, ERA5 T_LMLT_warm across lakes
    lk_u = pb.drop_duplicates("Hylak_id")[["Hylak_id", "t_warmest_mo_c", "mod_lswt_warmest_mo_c", "era_lmlt_warmest_mo_c"]].dropna()
    corr_air_mod = stats.pearsonr(lk_u["t_warmest_mo_c"], lk_u["mod_lswt_warmest_mo_c"])
    corr_air_era = stats.pearsonr(lk_u["t_warmest_mo_c"], lk_u["era_lmlt_warmest_mo_c"])
    corr_mod_era = stats.pearsonr(lk_u["mod_lswt_warmest_mo_c"], lk_u["era_lmlt_warmest_mo_c"])

    # 3. Verify Pre-Storm 14-day LSWT Preheating (Compound vs Isolated)
    ctrl_cols = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols
    preheating_stats: dict[str, Any] = {}
    for label, mask in [
        ("Global_All", np.ones(len(pb), dtype=bool)),
        ("Warm_Air_ge_14_75", (pb["t_warmest_mo_c"] >= 14.749).to_numpy()),
        ("Cold_Air_lt_14_75", (pb["t_warmest_mo_c"] < 14.749).to_numpy()),
        ("Koppen_A_Tropical", (pb["koppen_major"] == "A_Tropical").to_numpy()),
        ("Koppen_E_Polar_Alpine", (pb["koppen_major"] == "E_Polar_Alpine").to_numpy()),
    ]:
        s = pb.loc[mask, ["d_pre_lswt_anom", "pre_lswt_anom_c", "pre_lswt_anom_i", "d_pre_air_anom", "Hylak_id", "spatial_cell_5deg"] + ctrl_cols].dropna()
        y_p = s["d_pre_lswt_anom"].to_numpy(dtype=np.float64)
        X_p = np.column_stack([np.ones(len(s)), s[ctrl_cols].to_numpy(dtype=np.float64)])
        res_p = ols_cluster_se(y_p, X_p, s["spatial_cell_5deg"].to_numpy(), col_names=["Intercept"] + ctrl_cols)
        r_air_w = stats.pearsonr(s["d_pre_air_anom"], s["d_pre_lswt_anom"])
        preheating_stats[label] = {
            "n_pairs_with_both_pre_lswt": int(len(s)),
            "n_lakes": int(s["Hylak_id"].nunique()),
            "compound_mean_pre_lswt_anom_c": round(float(s["pre_lswt_anom_c"].mean()), 4),
            "isolated_mean_pre_lswt_anom_c": round(float(s["pre_lswt_anom_i"].mean()), 4),
            "raw_diff_c": round(float(y_p.mean()), 4),
            "twfe_diff_c": round(res_p["params"]["Intercept"]["coef"], 4),
            "twfe_se_cell5": round(res_p["params"]["Intercept"]["se"], 4),
            "twfe_ci95_c": [round(v, 4) for v in res_p["params"]["Intercept"]["ci95"]],
            "twfe_p": res_p["params"]["Intercept"]["p"],
            "pearson_r_d_air_vs_d_lswt": round(float(r_air_w[0]), 4),
        }

    # Also check midpoint window preheating globally
    s_mid = pb[["d_pre_lswt_anom_mid", "Hylak_id", "spatial_cell_5deg"] + ctrl_cols].dropna()
    res_mid = ols_cluster_se(
        s_mid["d_pre_lswt_anom_mid"].to_numpy(dtype=np.float64),
        np.column_stack([np.ones(len(s_mid)), s_mid[ctrl_cols].to_numpy(dtype=np.float64)]),
        s_mid["spatial_cell_5deg"].to_numpy(),
        col_names=["Intercept"] + ctrl_cols,
    )
    preheating_stats["Global_Midpoint_Window_Check"] = {
        "n_pairs": int(len(s_mid)),
        "twfe_diff_c": round(res_mid["params"]["Intercept"]["coef"], 4),
        "twfe_ci95_c": [round(v, 4) for v in res_mid["params"]["Intercept"]["ci95"]],
        "twfe_p": res_mid["params"]["Intercept"]["p"],
    }

    # 4. Replace Air T_warm with Real LSWT (MOD11A2 & ERA5 LMLT) in Lag Clarity Deficit Model!
    def _eval_temp_moderator(col_name: str, label: str, seed_off: int) -> dict[str, Any]:
        need = ["d_lag_delta_zsd_vis_star", col_name, "Hylak_id", "year_c", "spatial_cell_5deg"] + ctrl_cols
        s = pb[need].replace([np.inf, -np.inf], np.nan).dropna().copy().reset_index(drop=True)
        yv = s["d_lag_delta_zsd_vis_star"].to_numpy(dtype=np.float64)
        xv = s[col_name].to_numpy(dtype=np.float64)
        Cv = s[ctrl_cols].to_numpy(dtype=np.float64)
        Xl = np.column_stack([np.ones(len(s)), xv, Cv])

        r_lake = ols_cluster_se(yv, Xl, s["Hylak_id"].to_numpy(), col_names=["Intercept", col_name] + ctrl_cols)
        r_cell = ols_cluster_se(yv, Xl, s["spatial_cell_5deg"].to_numpy(), col_names=["Intercept", col_name] + ctrl_cols)
        r_2way = ols_cluster_se(yv, Xl, s["Hylak_id"].to_numpy(), clusters2=s["year_c"].to_numpy(), col_names=["Intercept", col_name] + ctrl_cols)

        c_m = Cv.mean(axis=0)
        b0 = r_cell["beta"][0] + float(np.dot(c_m, r_cell["beta"][2:]))
        b1 = float(r_cell["beta"][1])
        zc_lin = float(-b0 / b1) if b1 < 0 else None

        # Spline df=4 + 1,000 spatial-block bootstrap for zero-crossing
        grid = np.linspace(float(np.percentile(xv, 2)), float(np.percentile(xv, 98)), 250)
        B_f = _build_bspline_basis(xv, xv, 4)
        B_g = _build_bspline_basis(grid, xv, 4)
        Xs = np.column_stack([B_f, Cv])
        bs0, _, _, _ = np.linalg.lstsq(Xs, yv, rcond=None)
        zc_sp0 = _find_zero_crossing(grid, B_g @ bs0[:4] + float(np.dot(c_m, bs0[4:])))

        # Fast spatial 5deg block bootstrap (500 reps)
        codes, uniq = pd.factorize(s["spatial_cell_5deg"].to_numpy(), sort=True)
        G = len(uniq)
        order = np.argsort(codes, kind="mergesort")
        c_ord = codes[order]
        starts = np.searchsorted(c_ord, np.arange(G), side="left")
        ends = np.searchsorted(c_ord, np.arange(G), side="right")
        p_l, p_s = Xl.shape[1], Xs.shape[1]
        XtX_l = np.zeros((G, p_l, p_l))
        Xty_l = np.zeros((G, p_l))
        XtX_s = np.zeros((G, p_s, p_s))
        Xty_s = np.zeros((G, p_s))
        cnt_g = np.zeros(G)
        Csum_g = np.zeros((G, Cv.shape[1]))
        for g in range(G):
            ig = order[starts[g] : ends[g]]
            cnt_g[g] = len(ig)
            XtX_l[g] = Xl[ig].T @ Xl[ig]
            Xty_l[g] = Xl[ig].T @ yv[ig]
            XtX_s[g] = Xs[ig].T @ Xs[ig]
            Xty_s[g] = Xs[ig].T @ yv[ig]
            Csum_g[g] = Cv[ig].sum(axis=0)

        rng = np.random.default_rng(BOOT_SEED + seed_off)
        n_b = 1000
        z_l_b = np.full(n_b, np.nan)
        z_s_b = np.full(n_b, np.nan)
        reg_l = 1e-10 * np.eye(p_l)
        reg_s = 1e-10 * np.eye(p_s)
        for bi in range(n_b):
            w = rng.multinomial(G, np.full(G, 1.0 / G)).astype(np.float64)
            cb = (w @ Csum_g) / max(float(np.dot(w, cnt_g)), 1.0)
            bl = np.linalg.solve(np.tensordot(w, XtX_l, axes=(0, 0)) + reg_l, w @ Xty_l)
            if bl[1] < -1e-6:
                z = -(bl[0] + float(np.dot(cb, bl[2:]))) / bl[1]
                if 0.0 <= z <= 40.0:
                    z_l_b[bi] = z
            bs = np.linalg.solve(np.tensordot(w, XtX_s, axes=(0, 0)) + reg_s, w @ Xty_s)
            zs = _find_zero_crossing(grid, B_g @ bs[:4] + float(np.dot(cb, bs[4:])))
            if zs is not None:
                z_s_b[bi] = zs

        vl = z_l_b[np.isfinite(z_l_b)]
        vs = z_s_b[np.isfinite(z_s_b)]

        # Also evaluate lag effect above vs below linear zero crossing
        zc_use = zc_sp0 if zc_sp0 is not None else (zc_lin if zc_lin is not None else 15.0)
        m_w = xv >= zc_use
        r_warm = ols_cluster_se(yv[m_w], np.column_stack([np.ones(m_w.sum()), Cv[m_w]]), s["spatial_cell_5deg"].to_numpy()[m_w])
        r_cold = ols_cluster_se(yv[~m_w], np.column_stack([np.ones((~m_w).sum()), Cv[~m_w]]), s["spatial_cell_5deg"].to_numpy()[~m_w])

        return {
            "label": label,
            "n_pairs": int(len(s)),
            "n_lakes": int(s["Hylak_id"].nunique()),
            "temp_quantiles_c": {f"p{q:02d}": round(float(np.percentile(xv, q)), 2) for q in [5, 25, 50, 75, 95]},
            "slope_per_degC": round(b1, 6),
            "slope_se_lake": round(r_lake["params"][col_name]["se"], 6),
            "slope_p_lake": r_lake["params"][col_name]["p"],
            "slope_se_cell5": round(r_cell["params"][col_name]["se"], 6),
            "slope_p_cell5": r_cell["params"][col_name]["p"],
            "slope_se_twoway_lake_year": round(r_2way["params"][col_name]["se"], 6),
            "slope_p_twoway_lake_year": r_2way["params"][col_name]["p"],
            "linear_zero_crossing_c": round(zc_lin, 3) if zc_lin is not None else None,
            "linear_zc_cell5_boot_ci95_c": [round(float(np.percentile(vl, 2.5)), 3), round(float(np.percentile(vl, 97.5)), 3)] if len(vl) >= 20 else None,
            "spline_df4_zero_crossing_c": round(float(zc_sp0), 3) if zc_sp0 is not None else None,
            "spline_df4_zc_cell5_boot_ci95_c": [round(float(np.percentile(vs, 2.5)), 3), round(float(np.percentile(vs, 97.5)), 3)] if len(vs) >= 20 else None,
            "warm_above_zc_effect": round(r_warm["params"]["x0"]["coef"], 5),
            "warm_above_zc_p_cell5": r_warm["params"]["x0"]["p"],
            "cold_below_zc_effect": round(r_cold["params"]["x0"]["coef"], 5),
            "cold_below_zc_p_cell5": r_cold["params"]["x0"]["p"],
        }

    mod_lswt_res = _eval_temp_moderator("mod_lswt_warmest_mo_c", "MODIS_MOD11A2_WarmestMo_LSWT", 10)
    era_lmlt_res = _eval_temp_moderator("era_lmlt_warmest_mo_c", "ERA5_Land_WarmestMo_LMLT", 20)
    air_twarm_res = _eval_temp_moderator("t_warmest_mo_c", "ERA5_Air_WarmestMo_Benchmark", 30)

    # Also test direct continuous mediation: does pre-storm LSWT warming anomaly d_pre_lswt_anom predict lag deficit?
    s_med = pb[["d_lag_delta_zsd_vis_star", "d_pre_lswt_anom", "mod_lswt_warmest_mo_c", "spatial_cell_5deg"] + ctrl_cols].dropna()
    s_med["d_lswt_x_clim"] = s_med["d_pre_lswt_anom"] * (s_med["mod_lswt_warmest_mo_c"] - 15.0)
    Xm = np.column_stack([
        np.ones(len(s_med)),
        s_med["d_pre_lswt_anom"].to_numpy(dtype=np.float64),
        s_med["mod_lswt_warmest_mo_c"].to_numpy(dtype=np.float64),
        s_med["d_lswt_x_clim"].to_numpy(dtype=np.float64),
        s_med[ctrl_cols].to_numpy(dtype=np.float64),
    ])
    res_med = ols_cluster_se(
        s_med["d_lag_delta_zsd_vis_star"].to_numpy(dtype=np.float64),
        Xm,
        s_med["spatial_cell_5deg"].to_numpy(),
        col_names=["Intercept", "d_pre_lswt_anom", "mod_lswt_clim", "d_lswt_x_clim"] + ctrl_cols,
    )

    print(
        f"  [OK] Pre-storm LSWT warming (MOD11A2): Global +{preheating_stats['Global_All']['twfe_diff_c']:.3f} C "
        f"(CI {preheating_stats['Global_All']['twfe_ci95_c']}, p={preheating_stats['Global_All']['twfe_p']:.2e}, n={preheating_stats['Global_All']['n_pairs_with_both_pre_lswt']:,})",
        flush=True,
    )
    print(
        f"  [OK] Replacing Air T with MOD11A2 LSWT: slope={mod_lswt_res['slope_per_degC']:.5f}/C (p_cell5={mod_lswt_res['slope_p_cell5']:.2e}), "
        f"Lin ZC={mod_lswt_res['linear_zero_crossing_c']} C, Sp4 ZC={mod_lswt_res['spline_df4_zero_crossing_c']} C {mod_lswt_res['spline_df4_zc_cell5_boot_ci95_c']}",
        flush=True,
    )
    print(
        f"  [OK] Replacing Air T with ERA5 LMLT:    slope={era_lmlt_res['slope_per_degC']:.5f}/C (p_cell5={era_lmlt_res['slope_p_cell5']:.2e}), "
        f"Lin ZC={era_lmlt_res['linear_zero_crossing_c']} C, Sp4 ZC={era_lmlt_res['spline_df4_zero_crossing_c']} C {era_lmlt_res['spline_df4_zc_cell5_boot_ci95_c']} [{time.time()-t0:.1f}s]",
        flush=True,
    )

    return {
        "lswt_climatology_correlations": {
            "n_lakes_all_three": int(len(lk_u)),
            "air_vs_mod11a2_lswt_r": round(float(corr_air_mod[0]), 4),
            "air_vs_era5_lmlt_r": round(float(corr_air_era[0]), 4),
            "mod11a2_lswt_vs_era5_lmlt_r": round(float(corr_mod_era[0]), 4),
            "mean_diff_mod11a2_minus_air_c": round(float((lk_u["mod_lswt_warmest_mo_c"] - lk_u["t_warmest_mo_c"]).mean()), 3),
            "mean_diff_era5_lmlt_minus_air_c": round(float((lk_u["era_lmlt_warmest_mo_c"] - lk_u["t_warmest_mo_c"]).mean()), 3),
        },
        "pre_storm_14d_lswt_preheating": preheating_stats,
        "thermal_modulation_with_real_water_temp": {
            "MOD11A2_LSWT": mod_lswt_res,
            "ERA5_Land_LMLT": era_lmlt_res,
            "ERA5_Air_Benchmark": air_twarm_res,
        },
        "preheating_intensity_x_baseline_lswt_interaction": {
            "n_pairs": res_med["n"],
            "d_pre_lswt_anom": res_med["params"]["d_pre_lswt_anom"],
            "mod_lswt_clim": res_med["params"]["mod_lswt_clim"],
            "d_lswt_x_clim": res_med["params"]["d_lswt_x_clim"],
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


# ---------------------------------------------------------------------------
# PART 3: Within-Lake Inter-Annual "Warm Summer vs. Cool Summer" Validation
# (Direct Test of Space-for-Time Substitution Assumption)
# ---------------------------------------------------------------------------

def build_or_load_era5_annual_ws_temp() -> pl.DataFrame:
    out_p = CACHE_R1 / "r1_era5_annual_ws_temp.parquet"
    if out_p.exists():
        return pl.read_parquet(out_p)

    print("\n[R1.2 Part 3] Computing per-lake annual warm-season temperature anomalies (2002-2024)...", flush=True)
    t0 = time.time()
    lakes_lat = pl.read_parquet(DATA_PROC / "stage1_global_lakes.parquet").filter(pl.col("has_complete_era5")).select(["Hylak_id", "core_lat"])
    con = duckdb.connect()
    con.execute("SET memory_limit='6GB';")
    con.execute("SET threads=4;")
    con.register("lakes_lat", lakes_lat.to_arrow())
    df_yr = pl.from_arrow(con.sql(
        f"""
        WITH base AS (
            SELECT
                e.Hylak_id,
                EXTRACT(YEAR FROM e.date)::INT AS year,
                EXTRACT(MONTH FROM e.date)::INT AS month,
                e.tmax_c,
                l.core_lat
            FROM read_parquet('{(DATA_PROC / "stage1_global_era5_daily.parquet").as_posix()}') e
            JOIN lakes_lat l ON e.Hylak_id = l.Hylak_id
        ),
        ws AS (
            SELECT
                Hylak_id,
                CASE
                    WHEN core_lat <= -23.5 AND month >= 11 THEN year + 1
                    ELSE year
                END AS ws_year,
                year,
                month,
                tmax_c
            FROM base
            WHERE (core_lat >= 23.5 AND month BETWEEN 5 AND 10)
               OR (core_lat <= -23.5 AND (month >= 11 OR month <= 4))
               OR (ABS(core_lat) < 23.5)
        ),
        mo AS (
            SELECT Hylak_id, ws_year, month, AVG(tmax_c) AS mo_tmax
            FROM ws
            GROUP BY Hylak_id, ws_year, month
        ),
        yr_agg AS (
            SELECT
                Hylak_id,
                ws_year,
                AVG(mo_tmax) AS ws_mean_tmax_yr,
                MAX(mo_tmax) AS warmest_mo_tmax_yr
            FROM mo
            GROUP BY Hylak_id, ws_year
        )
        SELECT
            Hylak_id,
            ws_year,
            ws_mean_tmax_yr,
            warmest_mo_tmax_yr,
            ws_mean_tmax_yr - AVG(ws_mean_tmax_yr) OVER (PARTITION BY Hylak_id) AS d_ws_mean_tmax_yr,
            warmest_mo_tmax_yr - AVG(warmest_mo_tmax_yr) OVER (PARTITION BY Hylak_id) AS d_warmest_mo_tmax_yr,
            AVG(ws_mean_tmax_yr) OVER (PARTITION BY Hylak_id) AS clim_ws_mean_tmax,
            AVG(warmest_mo_tmax_yr) OVER (PARTITION BY Hylak_id) AS clim_warmest_mo_tmax
        FROM yr_agg
        """
    ).to_arrow_table())
    df_yr.write_parquet(out_p, compression="zstd")
    print(f"  [OK] Computed annual warm-season Tmax anomalies: {df_yr.height:,} lake-years [{time.time()-t0:.1f}s].", flush=True)
    return df_yr


def run_part3_within_lake_warm_vs_cool_summer(
    pa_pd: pd.DataFrame, pb_pd: pd.DataFrame, yr_a_cols: list[str], yr_b_cols: list[str]
) -> dict[str, Any]:
    yr_temp = build_or_load_era5_annual_ws_temp().to_pandas()
    print("\n[R1.2 Part 3] Running Within-Lake 'Warm Summer vs Cool Summer' Space-for-Time Tests...", flush=True)
    t0 = time.time()

    # Attach annual warm-season anomaly to Panel A (268,580 events)
    pa = pa_pd.merge(
        yr_temp[["Hylak_id", "ws_year", "ws_mean_tmax_yr", "warmest_mo_tmax_yr", "d_ws_mean_tmax_yr", "d_warmest_mo_tmax_yr", "clim_ws_mean_tmax", "clim_warmest_mo_tmax"]],
        on=["Hylak_id", "ws_year"],
        how="left",
    )
    pa["cmp"] = pa["is_compound_baseline"].astype(np.float64)
    # 1) Mundlak Within-Between Decomposition on Panel A (Lake FE + Year FE):
    #    Separate temporal slope (Compound x Delta T_lake,yr) from spatial slope (Compound x T_clim_lake)
    #    in the exact same regression!
    ctrl_a = ["log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"] + yr_a_cols
    pa["cmp_x_d_ws_yr"] = pa["cmp"] * pa["d_ws_mean_tmax_yr"]
    pa["cmp_x_clim_ws"] = pa["cmp"] * pa["clim_ws_mean_tmax"]
    pa["cmp_x_d_wmo_yr"] = pa["cmp"] * pa["d_warmest_mo_tmax_yr"]
    pa["cmp_x_clim_wmo"] = pa["cmp"] * pa["clim_warmest_mo_tmax"]

    # Also test without Year FE (to see whether global warming trend absorbs within-lake temporal variation)
    ctrl_a_noyr = ["log_p_ante14", "log_p3d_mm", "sin_doy", "cos_doy"]

    pa_ws_twfe = within_lake_fe_ols_clustered(
        pa, "lag_vis_clarity_anom_mean",
        ["cmp", "d_ws_mean_tmax_yr", "cmp_x_d_ws_yr", "cmp_x_clim_ws"] + ctrl_a,
        cluster_col="spatial_cell_5deg",
    )
    pa_ws_lakecl = within_lake_fe_ols_clustered(
        pa, "lag_vis_clarity_anom_mean",
        ["cmp", "d_ws_mean_tmax_yr", "cmp_x_d_ws_yr", "cmp_x_clim_ws"] + ctrl_a,
        cluster_col="Hylak_id",
    )
    pa_ws_noyr = within_lake_fe_ols_clustered(
        pa, "lag_vis_clarity_anom_mean",
        ["cmp", "d_ws_mean_tmax_yr", "cmp_x_d_ws_yr", "cmp_x_clim_ws"] + ctrl_a_noyr,
        cluster_col="spatial_cell_5deg",
    )
    pa_wmo_twfe = within_lake_fe_ols_clustered(
        pa, "lag_vis_clarity_anom_mean",
        ["cmp", "d_warmest_mo_tmax_yr", "cmp_x_d_wmo_yr", "cmp_x_clim_wmo"] + ctrl_a,
        cluster_col="spatial_cell_5deg",
    )

    # Binary within-lake warm vs cool summer contrast on Panel A (d_ws_mean_tmax_yr > 0 vs <= 0)
    pa["is_warm_summer"] = (pa["d_ws_mean_tmax_yr"] > 0.0).astype(np.float64)
    pa["cmp_x_warm_summer"] = pa["cmp"] * pa["is_warm_summer"]
    pa_bin_twfe = within_lake_fe_ols_clustered(
        pa, "lag_vis_clarity_anom_mean",
        ["cmp", "is_warm_summer", "cmp_x_warm_summer"] + ctrl_a,
        cluster_col="spatial_cell_5deg",
    )

    # Stratify Panel A within-lake temporal test by climatological thermal regime!
    # Crucially, lakes in the transition zone (10-20 C) cross the thermal boundary between cool & warm summers!
    pa_strat: dict[str, Any] = {}
    for lab, m in [
        ("Cold_Lakes_Twarm_lt_12C", pa["t_warmest_mo_c"] < 12.0),
        ("Transition_Lakes_12_to_18C", (pa["t_warmest_mo_c"] >= 12.0) & (pa["t_warmest_mo_c"] <= 18.0)),
        ("Warm_Lakes_Twarm_gt_18C", pa["t_warmest_mo_c"] > 18.0),
        ("Warm_Regime_Twarm_ge_14_75C", pa["t_warmest_mo_c"] >= 14.749),
        ("Cold_Regime_Twarm_lt_14_75C", pa["t_warmest_mo_c"] < 14.749),
    ]:
        r_s = within_lake_fe_ols_clustered(
            pa.loc[m], "lag_vis_clarity_anom_mean",
            ["cmp", "d_ws_mean_tmax_yr", "cmp_x_d_ws_yr"] + ctrl_a,
            cluster_col="spatial_cell_5deg",
        )
        pa_strat[lab] = {
            "n_events": r_s["n"],
            "n_lakes": r_s["n_lakes"],
            "cmp_main": r_s["params"]["cmp"],
            "d_ws_yr_main": r_s["params"]["d_ws_mean_tmax_yr"],
            "cmp_x_d_ws_yr_within_temporal": r_s["params"]["cmp_x_d_ws_yr"],
        }

    # 2) Panel B (18,258 matched pairs) Within-Lake FE test:
    #    For lakes with >=2 matched pairs across different years, does a compound storm in a warmer-than-average
    #    summer (d_ws_mean_tmax_yr_c) produce a deeper paired lag deficit than in a cooler summer for the SAME lake?
    # Note: Panel B has year_c and year_i; map ws_year for c and i (for SH_temp, approximate with month>=11 -> year+1)
    pb = pb_pd.copy()
    pb["ws_year_c"] = np.where((pb["core_lat"] <= -23.5) & (pb["month_c"] >= 11), pb["year_c"] + 1, pb["year_c"])
    pb["ws_year_i"] = np.where((pb["core_lat"] <= -23.5) & (pb["month_i"] >= 11), pb["year_i"] + 1, pb["year_i"])
    pb = pb.merge(
        yr_temp[["Hylak_id", "ws_year", "d_ws_mean_tmax_yr", "d_warmest_mo_tmax_yr"]].rename(
            columns={"ws_year": "ws_year_c", "d_ws_mean_tmax_yr": "d_ws_yr_c", "d_warmest_mo_tmax_yr": "d_wmo_yr_c"}
        ),
        on=["Hylak_id", "ws_year_c"],
        how="left",
    ).merge(
        yr_temp[["Hylak_id", "ws_year", "d_ws_mean_tmax_yr", "d_warmest_mo_tmax_yr"]].rename(
            columns={"ws_year": "ws_year_i", "d_ws_mean_tmax_yr": "d_ws_yr_i", "d_warmest_mo_tmax_yr": "d_wmo_yr_i"}
        ),
        on=["Hylak_id", "ws_year_i"],
        how="left",
    )
    pb["d_ws_yr_diff_c_minus_i"] = pb["d_ws_yr_c"] - pb["d_ws_yr_i"]
    ctrl_b = ["d_log_p_ante14", "d_log_p3d", "d_sin_doy", "d_cos_doy"] + yr_b_cols

    # Panel B within-lake FE: effect of compound event occurring in a warmer summer (controlling for isolated summer anomaly too)
    pb_within_fe = within_lake_fe_ols_clustered(
        pb, "d_lag_delta_zsd_vis_star",
        ["d_ws_yr_c", "d_ws_yr_i"] + ctrl_b,
        cluster_col="spatial_cell_5deg",
    )
    pb_within_fe_wmo = within_lake_fe_ols_clustered(
        pb, "d_lag_delta_zsd_vis_star",
        ["d_wmo_yr_c", "d_wmo_yr_i"] + ctrl_b,
        cluster_col="spatial_cell_5deg",
    )

    # Also test using real satellite MOD11A2 within-lake annual warm-season LSWT anomaly!
    mod_df = pl.read_parquet(CACHE_R1 / "r1_mod11a2_lswt_8day.parquet")
    lakes_lat_pl = pl.read_parquet(DATA_PROC / "stage1_global_lakes.parquet").select(["Hylak_id", "core_lat"])
    mod_yr = (
        mod_df.join(lakes_lat_pl, on="Hylak_id", how="left")
        .with_columns(
            pl.col("comp_date").dt.year().alias("year"),
            pl.col("comp_date").dt.month().alias("month"),
        )
        .filter(
            ((pl.col("core_lat") >= 23.5) & (pl.col("month").is_between(5, 10)))
            | ((pl.col("core_lat") <= -23.5) & ((pl.col("month") >= 11) | (pl.col("month") <= 4)))
            | (pl.col("core_lat").abs() < 23.5)
        )
        .with_columns(
            pl.when((pl.col("core_lat") <= -23.5) & (pl.col("month") >= 11))
            .then(pl.col("year") + 1)
            .otherwise(pl.col("year"))
            .alias("ws_year")
        )
        .group_by(["Hylak_id", "ws_year"])
        .agg(pl.col("lswt_c").mean().alias("mod_lswt_ws_yr"), pl.len().alias("n_lswt_yr"))
        .filter(pl.col("n_lswt_yr") >= 4)
        .with_columns(
            (pl.col("mod_lswt_ws_yr") - pl.col("mod_lswt_ws_yr").mean().over("Hylak_id")).alias("d_mod_lswt_yr"),
            pl.col("mod_lswt_ws_yr").mean().over("Hylak_id").alias("clim_mod_lswt_ws"),
        )
        .to_pandas()
    )
    pa_lswt = pa.merge(mod_yr[["Hylak_id", "ws_year", "d_mod_lswt_yr", "clim_mod_lswt_ws"]], on=["Hylak_id", "ws_year"], how="left")
    pa_lswt["cmp_x_d_lswt_yr"] = pa_lswt["cmp"] * pa_lswt["d_mod_lswt_yr"]
    pa_lswt["cmp_x_clim_lswt"] = pa_lswt["cmp"] * pa_lswt["clim_mod_lswt_ws"]
    pa_lswt_twfe = within_lake_fe_ols_clustered(
        pa_lswt, "lag_vis_clarity_anom_mean",
        ["cmp", "d_mod_lswt_yr", "cmp_x_d_lswt_yr", "cmp_x_clim_lswt"] + ctrl_a,
        cluster_col="spatial_cell_5deg",
    )

    print(
        f"  [OK] Panel A Mundlak Decomposition (TWFE, 5deg-cl): "
        f"Within-lake temporal slope (cmp x dT_ws_yr) = {pa_ws_twfe['params']['cmp_x_d_ws_yr']['coef']:+.5f}/C "
        f"(SE={pa_ws_twfe['params']['cmp_x_d_ws_yr']['se']:.5f}, p={pa_ws_twfe['params']['cmp_x_d_ws_yr']['p']:.4g}) vs "
        f"Cross-lake spatial slope (cmp x T_clim_ws) = {pa_ws_twfe['params']['cmp_x_clim_ws']['coef']:+.5f}/C "
        f"(p={pa_ws_twfe['params']['cmp_x_clim_ws']['p']:.2e})",
        flush=True,
    )
    print(
        f"  [OK] Panel A MOD11A2 LSWT Temporal vs Spatial: "
        f"Within-lake LSWT slope = {pa_lswt_twfe['params']['cmp_x_d_lswt_yr']['coef']:+.5f}/C "
        f"(p={pa_lswt_twfe['params']['cmp_x_d_lswt_yr']['p']:.4g}) vs "
        f"Cross-lake LSWT slope = {pa_lswt_twfe['params']['cmp_x_clim_lswt']['coef']:+.5f}/C "
        f"(p={pa_lswt_twfe['params']['cmp_x_clim_lswt']['p']:.2e})",
        flush=True,
    )
    print(
        f"  [OK] Panel B Within-Lake FE (d_ws_yr_c): coef = {pb_within_fe['params']['d_ws_yr_c']['coef']:+.5f}/C "
        f"(p={pb_within_fe['params']['d_ws_yr_c']['p']:.4g}, n={pb_within_fe['n']:,}, lakes={pb_within_fe['n_lakes']:,}) [{time.time()-t0:.1f}s]",
        flush=True,
    )

    return {
        "panel_a_mundlak_within_vs_between_ws_mean_twfe_cell5": {
            "n_events": pa_ws_twfe["n"],
            "n_lakes": pa_ws_twfe["n_lakes"],
            "within_lake_temporal_slope_cmp_x_dT_ws": pa_ws_twfe["params"]["cmp_x_d_ws_yr"],
            "between_lake_spatial_slope_cmp_x_Tclim_ws": pa_ws_twfe["params"]["cmp_x_clim_ws"],
            "main_effect_dT_ws_yr": pa_ws_twfe["params"]["d_ws_mean_tmax_yr"],
            "within_temporal_lake_cl_p": pa_ws_lakecl["params"]["cmp_x_d_ws_yr"]["p"],
            "ratio_within_over_between": round(
                pa_ws_twfe["params"]["cmp_x_d_ws_yr"]["coef"] / pa_ws_twfe["params"]["cmp_x_clim_ws"]["coef"], 4
            ),
        },
        "panel_a_mundlak_no_year_fe_cell5": {
            "within_lake_temporal_slope_cmp_x_dT_ws": pa_ws_noyr["params"]["cmp_x_d_ws_yr"],
            "between_lake_spatial_slope_cmp_x_Tclim_ws": pa_ws_noyr["params"]["cmp_x_clim_ws"],
        },
        "panel_a_mundlak_warmest_month_twfe_cell5": {
            "within_lake_temporal_slope_cmp_x_dT_wmo": pa_wmo_twfe["params"]["cmp_x_d_wmo_yr"],
            "between_lake_spatial_slope_cmp_x_Tclim_wmo": pa_wmo_twfe["params"]["cmp_x_clim_wmo"],
        },
        "panel_a_binary_warm_vs_cool_summer_twfe": {
            "cmp_main_cool_summer": pa_bin_twfe["params"]["cmp"],
            "is_warm_summer_main": pa_bin_twfe["params"]["is_warm_summer"],
            "cmp_x_warm_summer_extra_deficit": pa_bin_twfe["params"]["cmp_x_warm_summer"],
        },
        "panel_a_within_temporal_by_thermal_regime": pa_strat,
        "panel_a_mod11a2_lswt_within_vs_between_twfe": {
            "n_events": pa_lswt_twfe["n"],
            "n_lakes": pa_lswt_twfe["n_lakes"],
            "within_lake_temporal_lswt_slope": pa_lswt_twfe["params"]["cmp_x_d_lswt_yr"],
            "between_lake_spatial_lswt_slope": pa_lswt_twfe["params"]["cmp_x_clim_lswt"],
            "main_effect_d_mod_lswt_yr": pa_lswt_twfe["params"]["d_mod_lswt_yr"],
        },
        "panel_b_within_lake_fe_warm_vs_cool_summer": {
            "n_pairs": pb_within_fe["n"],
            "n_lakes_ge2_pairs": pb_within_fe["n_lakes"],
            "d_ws_yr_c_slope": pb_within_fe["params"]["d_ws_yr_c"],
            "d_ws_yr_i_slope": pb_within_fe["params"]["d_ws_yr_i"],
            "d_wmo_yr_c_slope": pb_within_fe_wmo["params"]["d_wmo_yr_c"],
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }


def main() -> None:
    t0 = time.time()
    cache = ensure_stage3b_enriched_cache()
    meta = json.loads(cache["meta"].read_text())
    yr_a_cols = meta["yr_a_cols"]
    yr_b_cols = meta["yr_b_cols"]

    pb_pd = pl.read_parquet(cache["pb"]).to_pandas()
    pa_pd = pl.read_parquet(cache["pa"]).to_pandas()

    p1 = run_part1_model_comparison_and_spatial_inference(pb_pd, yr_b_cols)
    p2 = run_part2_lswt_physical_anchoring(pb_pd, yr_b_cols)
    p3 = run_part3_within_lake_warm_vs_cool_summer(pa_pd, pb_pd, yr_a_cols, yr_b_cols)

    save_json(OUT_R1 / "r1_2_thermal_stats.json", {
        "module": "R1.2",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_commit": get_git_commit(),
        "part1_model_structure_and_spatial_inference": p1,
        "part2_gee_lswt_physical_anchoring": p2,
        "part3_within_lake_warm_vs_cool_summer": p3,
        "total_elapsed_sec": round(time.time() - t0, 2),
    })
    print(f"\n[R1.2 DONE] Completed in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
