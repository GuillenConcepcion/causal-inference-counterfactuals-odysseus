"""
Motor de Inferencia Causal, Contrafactuales y Navaja de Occam (`src/causal_engine.py`)
sobre el dataset real LaLonde (1986) NSW Job Training (`data/lalonde.csv`, N=614).

Implementa los 3 pilares conceptuales con rigor econométrico Senior:
1. Causalidad Parcial: múltiples causas simultáneas (treat, re74, re75, educ, age,
   married, nodegree) con errores robustos HC3 y descomposición de R^2 parcial.
2. Contrafactuales (Rubin Potential Outcomes Y(1), Y(0)):
   - Estimador Ingenuo (sesgado por selección).
   - Inverse Probability Weighting (IPW) con balance SMD pre/post y Tamaño Efectivo (ESS).
   - Doubly Robust / Cross-Fitted DML (AIPW-ATE y AIPW-ATT) con IC 95% Bootstrap.
   - Condiciones combinadas 2x2 (CATE: desempleo 1975 x título) y Política Prescriptiva.
3. Correlación vs. Causalidad, Test Placebo de Refutación y Navaja de Occam:
   - Contraste de asimetría temporal/direccional (X -> Y vs Y -> X).
   - Test Placebo por permutación de tratamiento.
   - Selección de modelo por Navaja de Occam (AIC / BIC penalizando supuestos extra).

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"


def load_lalonde_dataset(csv_path: Path = DATA_DIR / "lalonde.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [str(c).strip() for c in df.columns]
    if "rownames" in df.columns:
        df = df.drop(columns=["rownames"])
    df["is_black"] = (df["race"] == "black").astype(float)
    df["is_hispan"] = (df["race"] == "hispan").astype(float)
    df["unemployed_75"] = (df["re75"] == 0).astype(float)
    return df


def _fit_ols_hc3(X: np.ndarray, y: np.ndarray, names: List[str]) -> Dict[str, Any]:
    n, p = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    h_diag = np.clip(np.sum((X @ XtX_inv) * X, axis=1), 0.0, 0.99)
    meat = (X * ((resid / (1.0 - h_diag)) ** 2)[:, None]).T @ X
    se = np.sqrt(np.maximum(1e-12, np.diag(XtX_inv @ meat @ XtX_inv)))
    t_stats = beta / se
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=max(1, n - p)))

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(1e-12, ss_tot)
    adj_r2 = 1.0 - (1.0 - r2) * ((n - 1) / max(1, n - p))
    sigma2 = max(1e-8, ss_res / n)
    ll = -0.5 * n * (np.log(2.0 * np.pi * sigma2) + 1.0)
    aic = 2.0 * p - 2.0 * ll
    bic = p * np.log(n) - 2.0 * ll

    return {
        "n_obs": int(n),
        "n_params": int(p),
        "r2": round(float(r2), 4),
        "adj_r2": round(float(adj_r2), 4),
        "aic": round(float(aic), 2),
        "bic": round(float(bic), 2),
        "coefficients": [
            {
                "term": nm,
                "estimate": round(float(b), 2),
                "se_hc3": round(float(s), 2),
                "t_stat": round(float(t), 2),
                "p_value": float(f"{pv:.3e}"),
            }
            for nm, b, s, t, pv in zip(names, beta, se, t_stats, p_vals)
        ],
    }


def _weighted_mean_var(x: np.ndarray, w: np.ndarray) -> Tuple[float, float]:
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        return float(np.mean(x)), float(np.var(x, ddof=1))
    mu = float(np.sum(w * x) / w_sum)
    var = float(np.sum(w * (x - mu) ** 2) / w_sum)
    return mu, max(1e-12, var)


def _compute_smd_balance(
    df: pd.DataFrame, confounders: List[str], T: np.ndarray, e_hat: np.ndarray
) -> List[Dict[str, Any]]:
    """Calcula SMD crudo vs. ponderado por IPW (ATE weights)."""
    w_ipw = np.where(T == 1, 1.0 / e_hat, 1.0 / (1.0 - e_hat))
    t_mask = T == 1
    c_mask = T == 0
    rows = []
    for col in confounders:
        x = df[col].to_numpy(dtype=float)
        x1, x0 = x[t_mask], x[c_mask]
        sd_raw = np.sqrt((np.var(x1, ddof=1) + np.var(x0, ddof=1)) / 2.0)
        smd_raw = (float(np.mean(x1)) - float(np.mean(x0))) / sd_raw if sd_raw > 1e-12 else 0.0

        mu1_w, var1_w = _weighted_mean_var(x1, w_ipw[t_mask])
        mu0_w, var0_w = _weighted_mean_var(x0, w_ipw[c_mask])
        sd_w = np.sqrt((var1_w + var0_w) / 2.0)
        smd_ipw = (mu1_w - mu0_w) / sd_w if sd_w > 1e-12 else 0.0

        rows.append(
            {
                "covariate": col,
                "smd_raw": round(float(smd_raw), 4),
                "abs_smd_raw": round(float(abs(smd_raw)), 4),
                "smd_ipw": round(float(smd_ipw), 4),
                "abs_smd_ipw": round(float(abs(smd_ipw)), 4),
            }
        )
    rows.sort(key=lambda r: r["abs_smd_raw"], reverse=True)
    return rows


def _bootstrap_ci(
    values: np.ndarray, mask: np.ndarray | None = None, n_boot: int = 400, seed: int = 42
) -> Tuple[float, float, float]:
    """Bootstrap percentil para media e IC 95% sobre scores individuales."""
    sub = values if mask is None else values[mask]
    rng = np.random.default_rng(seed)
    n = len(sub)
    if n < 2:
        val = float(np.mean(sub)) if n == 1 else 0.0
        return val, val, val
    idx = rng.integers(0, n, size=(n_boot, n))
    means = sub[idx].mean(axis=1)
    return (
        round(float(np.mean(sub)), 2),
        round(float(np.percentile(means, 2.5)), 2),
        round(float(np.percentile(means, 97.5)), 2),
    )


def run_causal_lab(csv_path: Path = DATA_DIR / "lalonde.csv") -> Dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_lalonde_dataset(csv_path)

    confounders = ["age", "educ", "married", "nodegree", "re74", "re75", "is_black", "is_hispan"]
    X_conf = df[confounders].to_numpy(dtype=float)
    T = df["treat"].to_numpy(dtype=float)
    Y = df["re78"].to_numpy(dtype=float)

    # =========================================================================
    # 1. CAUSALIDAD PARCIAL (Múltiples causas simultáneas sobre re78)
    # =========================================================================
    ols_names = ["intercept", "treat"] + confounders
    X_full = np.column_stack([np.ones(len(df)), T, X_conf])
    partial_ols = _fit_ols_hc3(X_full, Y, ols_names)

    r2_full = partial_ols["r2"]
    partial_contributions = []
    for col in ["treat"] + confounders:
        keep_cols = [c for c in (["treat"] + confounders) if c != col]
        X_sub = np.column_stack([np.ones(len(df)), df[keep_cols].to_numpy(dtype=float)])
        r2_sub = _fit_ols_hc3(X_sub, Y, ["intercept"] + keep_cols)["r2"]
        partial_contributions.append(
            {
                "cause": col,
                "unique_r2_contribution": round(max(0.0, r2_full - r2_sub), 4),
            }
        )
    partial_contributions.sort(key=lambda x: x["unique_r2_contribution"], reverse=True)

    # =========================================================================
    # 2. CONTRAFACTUALES: Y(1) vs Y(0) (Naive vs IPW vs Cross-Fitted AIPW)
    # =========================================================================
    naive_treated_mean = float(np.mean(Y[T == 1]))
    naive_control_mean = float(np.mean(Y[T == 0]))
    naive_diff = naive_treated_mean - naive_control_mean

    ps_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    ps_model.fit(X_conf, T.astype(int))
    e_raw = ps_model.predict_proba(X_conf)[:, 1]
    clipped_pct = float(np.mean((e_raw < 0.05) | (e_raw > 0.95)) * 100.0)
    e_hat = np.clip(e_raw, 0.05, 0.95)
    ipw_y1 = float(np.sum((T * Y) / e_hat) / np.sum(T / e_hat))
    ipw_y0 = float(np.sum(((1.0 - T) * Y) / (1.0 - e_hat)) / np.sum((1.0 - T) / (1.0 - e_hat)))
    ipw_ate = ipw_y1 - ipw_y0

    # Tamaño efectivo de muestra (ESS) bajo pesos IPW
    w_t = 1.0 / e_hat[T == 1]
    w_c = 1.0 / (1.0 - e_hat[T == 0])
    ess_treated = float((np.sum(w_t) ** 2) / np.sum(w_t ** 2))
    ess_control = float((np.sum(w_c) ** 2) / np.sum(w_c ** 2))

    # Balance SMD crudo vs IPW
    balance_smd = _compute_smd_balance(df, confounders, T, e_hat)

    # Cross-Fitted Doubly Robust / AIPW (5-fold)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    mu1_oof = np.zeros(len(df), dtype=float)
    mu0_oof = np.zeros(len(df), dtype=float)
    e_oof = np.zeros(len(df), dtype=float)

    for tr, va in kf.split(X_conf):
        m1 = HistGradientBoostingRegressor(max_iter=80, max_depth=3, random_state=42)
        m0 = HistGradientBoostingRegressor(max_iter=80, max_depth=3, random_state=42)
        ps = RandomForestClassifier(n_estimators=120, max_depth=4, random_state=42)

        m1.fit(X_conf[tr][T[tr] == 1], Y[tr][T[tr] == 1])
        m0.fit(X_conf[tr][T[tr] == 0], Y[tr][T[tr] == 0])
        ps.fit(X_conf[tr], T[tr].astype(int))

        mu1_oof[va] = m1.predict(X_conf[va])
        mu0_oof[va] = m0.predict(X_conf[va])
        e_oof[va] = np.clip(ps.predict_proba(X_conf[va])[:, 1], 0.05, 0.95)

    # AIPW Doubly Robust individual treatment scores (ATE)
    psi_aipw = (
        (mu1_oof - mu0_oof)
        + (T * (Y - mu1_oof)) / e_oof
        - ((1.0 - T) * (Y - mu0_oof)) / (1.0 - e_oof)
    )
    dr_ate = float(np.mean(psi_aipw))
    dr_se = float(np.std(psi_aipw, ddof=1) / np.sqrt(len(df)))

    # Estimador AIPW específico para ATT (Average Treatment Effect on the Treated)
    p_treat = float(np.mean(T))
    psi_att = (
        (T / p_treat) * (Y - mu0_oof)
        - ((1.0 - T) / p_treat) * (e_oof / (1.0 - e_oof)) * (Y - mu0_oof)
    )
    dr_att, dr_att_lo, dr_att_hi = _bootstrap_ci(psi_att, n_boot=400, seed=42)
    tau_i = mu1_oof - mu0_oof

    # Condiciones combinadas (CATE unidimensional y matriz 2x2)
    cate_unemp, unemp_lo, unemp_hi = _bootstrap_ci(tau_i, df["unemployed_75"] == 1)
    cate_emp, emp_lo, emp_hi = _bootstrap_ci(tau_i, df["unemployed_75"] == 0)
    cate_nodegree, nod_lo, nod_hi = _bootstrap_ci(tau_i, df["nodegree"] == 1)
    cate_degree, deg_lo, deg_hi = _bootstrap_ci(tau_i, df["nodegree"] == 0)

    # Matriz 2x2: unemployed_75 x nodegree
    m_unemp_deg = (df["unemployed_75"] == 1) & (df["nodegree"] == 0)
    m_unemp_nod = (df["unemployed_75"] == 1) & (df["nodegree"] == 1)
    m_emp_deg = (df["unemployed_75"] == 0) & (df["nodegree"] == 0)
    m_emp_nod = (df["unemployed_75"] == 0) & (df["nodegree"] == 1)

    c2x2 = {
        "unemployed_with_degree": {
            "n": int(m_unemp_deg.sum()),
            "cate_usd": _bootstrap_ci(tau_i, m_unemp_deg)[0],
            "ci95_usd": list(_bootstrap_ci(tau_i, m_unemp_deg)[1:]),
        },
        "unemployed_no_degree": {
            "n": int(m_unemp_nod.sum()),
            "cate_usd": _bootstrap_ci(tau_i, m_unemp_nod)[0],
            "ci95_usd": list(_bootstrap_ci(tau_i, m_unemp_nod)[1:]),
        },
        "employed_with_degree": {
            "n": int(m_emp_deg.sum()),
            "cate_usd": _bootstrap_ci(tau_i, m_emp_deg)[0],
            "ci95_usd": list(_bootstrap_ci(tau_i, m_emp_deg)[1:]),
        },
        "employed_no_degree": {
            "n": int(m_emp_nod.sum()),
            "cate_usd": _bootstrap_ci(tau_i, m_emp_nod)[0],
            "ci95_usd": list(_bootstrap_ci(tau_i, m_emp_nod)[1:]),
        },
    }

    # Política Prescriptiva: ¿Cuánto valor agrega focalizar vs. tratar a todos?
    universal_avg_uplift = float(np.mean(tau_i))
    positive_mask = tau_i > 0
    targeted_share_pct = float(np.mean(positive_mask) * 100.0)
    targeted_avg_uplift_on_treated = float(np.mean(tau_i[positive_mask])) if np.any(positive_mask) else 0.0
    targeted_total_value_usd = float(np.sum(np.maximum(0.0, tau_i)))
    universal_total_value_usd = float(np.sum(tau_i))

    # =========================================================================
    # 3. CORRELACIÓN VS CAUSALIDAD, PLACEBO TEST Y NAVAJA DE OCCAM
    # =========================================================================
    corr_treat_re78, _ = stats.pearsonr(T, Y)
    corr_re75_re78, p_corr_re75 = stats.pearsonr(df["re75"], Y)
    corr_treat_re75, _ = stats.pearsonr(T, df["re75"])

    # Placebo Permutation Test (permutar T manteniendo X e Y fijos)
    rng_plac = np.random.default_rng(123)
    placebo_effects = []
    for _ in range(30):
        T_perm = rng_plac.permutation(T)
        ps_p = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))
        ps_p.fit(X_conf, T_perm.astype(int))
        e_p = np.clip(ps_p.predict_proba(X_conf)[:, 1], 0.05, 0.95)
        ipw_p = float(
            np.sum((T_perm * Y) / e_p) / np.sum(T_perm / e_p)
            - np.sum(((1.0 - T_perm) * Y) / (1.0 - e_p)) / np.sum((1.0 - T_perm) / (1.0 - e_p))
        )
        placebo_effects.append(ipw_p)
    placebo_mean = float(np.mean(placebo_effects))
    placebo_sd = float(np.std(placebo_effects, ddof=1))

    # Comparación de modelos bajo la Navaja de Occam (BIC)
    X_occ_simple = np.column_stack([np.ones(len(df)), T, df[["re75", "educ", "age"]].to_numpy(dtype=float)])
    mod_simple = _fit_ols_hc3(X_occ_simple, Y, ["intercept", "treat", "re75", "educ", "age"])

    X_poly = np.column_stack(
        [
            X_full,
            (df["age"] ** 2).to_numpy(dtype=float),
            (df["educ"] ** 2).to_numpy(dtype=float),
            (df["re74"] * df["re75"] / 1e6).to_numpy(dtype=float),
            (T * df["age"]).to_numpy(dtype=float),
            (T * df["educ"]).to_numpy(dtype=float),
        ]
    )
    mod_complex = _fit_ols_hc3(
        X_poly,
        Y,
        ols_names + ["age2", "educ2", "re74_x_re75", "treat_x_age", "treat_x_educ"],
    )

    bic_candidates = [
        ("Modelo Simple (5 params)", mod_simple["bic"]),
        ("Modelo Completo (10 params)", partial_ols["bic"]),
        ("Modelo Sobreparametrizado (15 params)", mod_complex["bic"]),
    ]
    occam_winner = min(bic_candidates, key=lambda x: x[1])[0]

    bidir = {
        "forward_temporal_re75_to_re78": {
            "pearson_r": round(float(corr_re75_re78), 4),
            "p_value": float(f"{p_corr_re75:.3e}"),
            "temporally_plausible": True,
        },
        "reverse_temporal_re78_to_re75": {
            "pearson_r": round(float(corr_re75_re78), 4),
            "temporally_plausible": False,
            "reason": "El ingreso futuro (1978) no puede causar el ingreso pasado (1975); la correlación es simétrica pero la causalidad es asimétrica en el tiempo.",
        },
    }

    report = {
        "dataset": {
            "name": "LaLonde (1986) NSW Job Training Dataset",
            "n_rows": int(len(df)),
            "treated_n": int((T == 1).sum()),
            "control_n": int((T == 0).sum()),
        },
        "pillar_1_partial_causality": {
            "ols_hc3": partial_ols,
            "unique_r2_contributions": partial_contributions,
            "insight": "Ninguna variable aislada explica todo re78 (R2 total = {:.1%}); coexisten múltiples causas parciales.".format(r2_full),
        },
        "pillar_2_counterfactuals": {
            "naive_difference_usd": round(naive_diff, 2),
            "naive_treated_mean_usd": round(naive_treated_mean, 2),
            "naive_control_mean_usd": round(naive_control_mean, 2),
            "ipw_ate_usd": round(ipw_ate, 2),
            "doubly_robust_ate_usd": round(dr_ate, 2),
            "doubly_robust_se_usd": round(dr_se, 2),
            "doubly_robust_ci95_usd": [round(dr_ate - 1.96 * dr_se, 2), round(dr_ate + 1.96 * dr_se, 2)],
            "doubly_robust_att_treated_usd": round(dr_att, 2),
            "doubly_robust_att_ci95_usd": [dr_att_lo, dr_att_hi],
            "effective_sample_size": {
                "ess_treated": round(ess_treated, 1),
                "ess_control": round(ess_control, 1),
                "propensity_clipped_pct": round(clipped_pct, 2),
            },
            "covariate_balance_smd": balance_smd,
            "heterogeneous_conditions_cate": {
                "unemployed_1975_cate_usd": cate_unemp,
                "unemployed_1975_ci95_usd": [unemp_lo, unemp_hi],
                "employed_1975_cate_usd": cate_emp,
                "employed_1975_ci95_usd": [emp_lo, emp_hi],
                "no_degree_cate_usd": cate_nodegree,
                "no_degree_ci95_usd": [nod_lo, nod_hi],
                "with_degree_cate_usd": cate_degree,
                "with_degree_ci95_usd": [deg_lo, deg_hi],
            },
            "combined_conditions_2x2_cate": c2x2,
            "prescriptive_policy_uplift": {
                "universal_avg_uplift_usd": round(universal_avg_uplift, 2),
                "universal_total_value_usd": round(universal_total_value_usd, 2),
                "targeted_share_pct": round(targeted_share_pct, 1),
                "targeted_avg_uplift_usd": round(targeted_avg_uplift_on_treated, 2),
                "targeted_total_value_usd": round(targeted_total_value_usd, 2),
                "net_targeting_gain_usd": round(targeted_total_value_usd - universal_total_value_usd, 2),
            },
        },
        "pillar_3_correlation_vs_causation_and_occam": {
            "spurious_corr_treat_re78": round(float(corr_treat_re78), 4),
            "confounder_corr_treat_re75": round(float(corr_treat_re75), 4),
            "placebo_refutation_test": {
                "n_permutations": 30,
                "placebo_ipw_mean_usd": round(placebo_mean, 2),
                "placebo_ipw_sd_usd": round(placebo_sd, 2),
                "passed": abs(placebo_mean) < max(150.0, placebo_sd),
            },
            "bidirectional_test": bidir,
            "occam_razor_model_selection": {
                "simple_model": {"params": mod_simple["n_params"], "r2": mod_simple["r2"], "aic": mod_simple["aic"], "bic": mod_simple["bic"]},
                "full_model": {"params": partial_ols["n_params"], "r2": partial_ols["r2"], "aic": partial_ols["aic"], "bic": partial_ols["bic"]},
                "overparameterized_model": {"params": mod_complex["n_params"], "r2": mod_complex["r2"], "aic": mod_complex["aic"], "bic": mod_complex["bic"]},
                "bic_winner": occam_winner,
            },
        },
    }

    out_json = REPORTS_DIR / "causal_lab_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_causal_lab()
    print(json.dumps(res, indent=2, ensure_ascii=False))
