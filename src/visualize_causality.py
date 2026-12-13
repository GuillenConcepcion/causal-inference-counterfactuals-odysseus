"""
Generador de Artefacto Visual Causal Maestro (6 Paneles) en
`reports/figures/causal_analysis_master.png`.

Paneles:
A. Correlación Ingenua vs. Efecto Causal Contrafactual (IPW, AIPW-ATE, AIPW-ATT)
B. Causalidad Parcial: Contribución Marginal Única (ΔR²)
C. Love Plot: Balance de Covariables (|SMD| Crudo vs. Ponderado IPW)
D. Condiciones Combinadas 2x2 (CATE: Empleo 1975 x Título Escolar)
E. Política Prescriptiva: Valor Neto Universal vs. Focalizado
F. Navaja de Occam: Complejidad del Modelo vs. BIC

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.causal_engine import run_causal_lab

FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
plt.style.use("seaborn-v0_8-whitegrid")


def generate_causal_figures() -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    rep = run_causal_lab()

    fig, axes = plt.subplots(3, 2, figsize=(16, 14), dpi=160)
    p1 = rep["pillar_1_partial_causality"]
    p2 = rep["pillar_2_counterfactuals"]
    p3 = rep["pillar_3_correlation_vs_causation_and_occam"]

    # Panel A: Correlación Ingenua vs. Efecto Causal Contrafactual
    ax1 = axes[0, 0]
    methods = [
        "Diferencia Ingenua\n(Sesgada)",
        "IPW ATE\n(Propensity)",
        "AIPW ATE\n(Doubly Robust)",
        "AIPW ATT\n(Tratados)",
    ]
    vals = [
        p2["naive_difference_usd"],
        p2["ipw_ate_usd"],
        p2["doubly_robust_ate_usd"],
        p2["doubly_robust_att_treated_usd"],
    ]
    cols = ["#ef4444", "#3b82f6", "#0ea5e9", "#10b981"]
    bars1 = ax1.bar(methods, vals, color=cols, width=0.55, edgecolor="#0f172a")
    ax1.axhline(0.0, color="#334155", linewidth=1.2)
    ax1.set_title("A. Correlación Ingenua vs. Efecto Causal Real (USD)", fontweight="bold")
    ax1.set_ylabel("Efecto Estimado en re78 ($)")
    for b, v in zip(bars1, vals):
        va = "bottom" if v >= 0 else "top"
        off = 70 if v >= 0 else -90
        ax1.text(b.get_x() + b.get_width() / 2, v + off, f"${v:+,.0f}", ha="center", va=va, fontweight="bold", fontsize=9)

    # Panel B: Causalidad Parcial (ΔR² único)
    ax2 = axes[0, 1]
    contribs = p1["unique_r2_contributions"][:6]
    c_names = [c["cause"] for c in contribs][::-1]
    c_vals = [c["unique_r2_contribution"] * 100.0 for c in contribs][::-1]
    bars2 = ax2.barh(c_names, c_vals, color="#0ea5e9", edgecolor="#0f172a")
    ax2.set_title(
        f"B. Causalidad Parcial: Contribución Única al R² (Total R² = {p1['ols_hc3']['r2']:.1%})",
        fontweight="bold",
    )
    ax2.set_xlabel("Contribución Única (% puntos R²)")
    ax2.set_xlim(0, max(c_vals) * 1.25 if c_vals else 10)
    for b, v in zip(bars2, c_vals):
        ax2.text(v + 0.08, b.get_y() + b.get_height() / 2, f"{v:.2f}%", va="center", fontsize=8.5, fontweight="bold")

    # Panel C: Love Plot (Balance SMD Crudo vs. IPW)
    ax3 = axes[1, 0]
    bal = p2["covariate_balance_smd"][::-1]
    covs = [b["covariate"] for b in bal]
    y_pos = np.arange(len(covs))
    ax3.scatter([b["abs_smd_raw"] for b in bal], y_pos, color="#ef4444", s=70, label="Crudo (Sin Ajuste)", zorder=3)
    ax3.scatter([b["abs_smd_ipw"] for b in bal], y_pos, color="#10b981", marker="D", s=65, label="Ponderado (IPW)", zorder=4)
    for idx, b in enumerate(bal):
        ax3.plot([b["abs_smd_ipw"], b["abs_smd_raw"]], [idx, idx], color="#94a3b8", linewidth=1.2, zorder=2)
    ax3.axvline(0.10, color="#0f172a", linestyle="--", linewidth=1.2, label="Umbral Balance |SMD| = 0.10")
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels(covs)
    ax3.set_title("C. Love Plot: Corrección de Sesgo de Selección (|SMD|)", fontweight="bold")
    ax3.set_xlabel("|Standardized Mean Difference|")
    ax3.legend(loc="lower right", fontsize=8.5)

    # Panel D: Condiciones Combinadas 2x2 (CATE)
    ax4 = axes[1, 1]
    c2 = p2["combined_conditions_2x2_cate"]
    labels_2x2 = [
        f"Desemp. 75 + Con Título\n(n={c2['unemployed_with_degree']['n']})",
        f"Desemp. 75 + Sin Título\n(n={c2['unemployed_no_degree']['n']})",
        f"Ocupado 75 + Con Título\n(n={c2['employed_with_degree']['n']})",
        f"Ocupado 75 + Sin Título\n(n={c2['employed_no_degree']['n']})",
    ]
    vals_2x2 = [
        c2["unemployed_with_degree"]["cate_usd"],
        c2["unemployed_no_degree"]["cate_usd"],
        c2["employed_with_degree"]["cate_usd"],
        c2["employed_no_degree"]["cate_usd"],
    ]
    cols_2x2 = ["#10b981" if v >= 0 else "#f59e0b" for v in vals_2x2]
    bars4 = ax4.barh(labels_2x2[::-1], vals_2x2[::-1], color=cols_2x2[::-1], edgecolor="#0f172a")
    ax4.axvline(0.0, color="#64748b", linewidth=1.0)
    ax4.set_title("D. Condiciones Combinadas 2×2: Efecto Heterogéneo (CATE)", fontweight="bold")
    ax4.set_xlabel("CATE Estimado en re78 ($)")
    for b, v in zip(bars4, vals_2x2[::-1]):
        ax4.text(
            v + (60 if v >= 0 else -60),
            b.get_y() + b.get_height() / 2,
            f"${v:+,.0f}",
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel E: Política Prescriptiva (Universal vs. Focalizada)
    ax5 = axes[2, 0]
    pol = p2["prescriptive_policy_uplift"]
    p_labels = [
        "Programa Universal\n(100% Cohorte)",
        f"Política Focalizada CATE > 0\n({pol['targeted_share_pct']:.1f}% Cohorte)",
    ]
    p_vals = [pol["universal_total_value_usd"] / 1000.0, pol["targeted_total_value_usd"] / 1000.0]
    bars5 = ax5.bar(p_labels, p_vals, color=["#64748b", "#14b8a6"], width=0.48, edgecolor="#0f172a")
    ax5.axhline(0.0, color="#334155", linewidth=1.0)
    ax5.set_title(
        f"E. Política Prescriptiva: Ganancia por Focalizar (+${pol['net_targeting_gain_usd']:,.0f})",
        fontweight="bold",
    )
    ax5.set_ylabel("Valor Agregado en Ingresos ($ Miles USD)")
    for b, v in zip(bars5, p_vals):
        ax5.text(b.get_x() + b.get_width() / 2, v + 8, f"${v:,.1f}k", ha="center", va="bottom", fontweight="bold", fontsize=9.5)

    # Panel F: Navaja de Occam (Complejidad vs BIC)
    ax6 = axes[2, 1]
    occ = p3["occam_razor_model_selection"]
    m_names = [
        f"Simple\n({occ['simple_model']['params']} params)",
        f"Completo\n({occ['full_model']['params']} params)",
        f"Sobreparametrizado\n({occ['overparameterized_model']['params']} params)",
    ]
    bics = [occ["simple_model"]["bic"], occ["full_model"]["bic"], occ["overparameterized_model"]["bic"]]
    bars6 = ax6.bar(m_names, bics, color=["#38bdf8", "#10b981", "#ef4444"], width=0.52, edgecolor="#0f172a")
    ax6.set_ylim(min(bics) - 12, max(bics) + 15)
    ax6.set_title(f"F. Navaja de Occam: Menor BIC = Mejor ({occ['bic_winner']})", fontweight="bold")
    ax6.set_ylabel("Criterio de Información Bayesiano (BIC)")
    for b, v in zip(bars6, bics):
        ax6.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:,.1f}", ha="center", va="bottom", fontweight="bold", fontsize=9)

    fig.suptitle(
        "Causal Inference Lab (LaLonde 1986, N=614): Causalidad Parcial · Contrafactuales · Balance IPW · Navaja de Occam",
        fontsize=14,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    out_path = FIGURES_DIR / "causal_analysis_master.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p = generate_causal_figures()
    print(f"[Causal Lab] Figure saved: {p}")
