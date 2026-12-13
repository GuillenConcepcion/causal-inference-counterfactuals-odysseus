"""
Dashboard Ejecutivo de Artefactos y Métricas Clave (`src/executive_dashboard.py`).
Exporta `reports/executive_artifacts_dashboard.html` consolidando:
- Inventario interactivo de artefactos del proyecto (PNG maestro, Notebook EDA, Reporte C-Level, Cockpit, JSON).
- KPIs críticos de Causalidad Parcial, Contrafactuales (ATT/CATE), Política Prescriptiva y Navaja de Occam.
- Gráficos Plotly.js y visor embebido de `figures/causal_analysis_master.png`.

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPORTS_DIR = PROJECT_ROOT / "reports"
EXEC_DASHBOARD_HTML = REPORTS_DIR / "executive_artifacts_dashboard.html"


def generate_executive_artifacts_dashboard(output_path: Path = EXEC_DASHBOARD_HTML) -> Path:
    from src.causal_engine import run_causal_lab

    rep = run_causal_lab()
    p1 = rep["pillar_1_partial_causality"]
    p2 = rep["pillar_2_counterfactuals"]
    p3 = rep["pillar_3_correlation_vs_causation_and_occam"]
    occ = p3["occam_razor_model_selection"]
    pol = p2["prescriptive_policy_uplift"]
    plac = p3["placebo_refutation_test"]
    ess = p2["effective_sample_size"]
    c2 = p2["combined_conditions_2x2_cate"]

    coef_map = {c["term"]: c for c in p1["ols_hc3"]["coefficients"]}
    treat_c = coef_map["treat"]
    att_lo, att_hi = p2["doubly_robust_att_ci95_usd"]

    artifacts = [
        {
            "title": "Artefacto Visual Maestro (6 Paneles)",
            "file": "figures/causal_analysis_master.png",
            "type": "Visualización Estática (160 DPI)",
            "desc": "Consolida ATE/ATT, ΔR² parcial, Love Plot SMD, CATE 2×2, Política Prescriptiva y Navaja de Occam.",
            "exists": (REPORTS_DIR / "figures" / "causal_analysis_master.png").exists(),
        },
        {
            "title": "Notebook EDA Senior & Fórmulas",
            "file": "../notebooks/01_eda_and_causal_visualization.ipynb",
            "type": "Jupyter Notebook Ejecutado",
            "desc": "Preguntas objetivo RQ1–RQ6, auditoría LaLonde (1986), asimetría/IQR, Love Plot, fórmulas LaTeX y Toulmin.",
            "exists": (PROJECT_ROOT / "notebooks" / "01_eda_and_causal_visualization.ipynb").exists(),
        },
        {
            "title": "Reporte Ejecutivo de Decisiones",
            "file": "../EXECUTIVE_DECISION_REPORT.md",
            "type": "Documento C-Level (CoNVO + Toulmin)",
            "desc": "3 escenarios de decisión, matriz de retorno, guardrails de gobernanza y glosario técnico-ejecutivo.",
            "exists": (PROJECT_ROOT / "EXECUTIVE_DECISION_REPORT.md").exists(),
        },
        {
            "title": "Cockpit Interactivo & Simulador",
            "file": "causal_lab_dashboard.html",
            "type": "App HTML5 + Plotly.js",
            "desc": "Simulador contrafactual individual en vivo (educ, re75, age, nodegree) + gráficos dinámicos.",
            "exists": (REPORTS_DIR / "causal_lab_dashboard.html").exists(),
        },
        {
            "title": "Registro Métrico Auditable",
            "file": "causal_lab_report.json",
            "type": "JSON Estructurado",
            "desc": "Salida determinista de OLS-HC3, IPW, AIPW-ATT, Bootstrap IC 95%, SMD, Placebo Test y BIC.",
            "exists": (REPORTS_DIR / "causal_lab_report.json").exists(),
        },
        {
            "title": "Video Showcase HD (MP4)",
            "file": "causal_lab_showcase.mp4",
            "type": "Video Ejecutivo 720p",
            "desc": "Recorrido animado de resultados clave, CATE 2×2, política prescriptiva y arquitectura.",
            "exists": (REPORTS_DIR / "causal_lab_showcase.mp4").exists(),
        },
    ]

    artifact_cards_html = "\n".join(
        f"""
        <div class="art-card">
          <div class="art-top">
            <span class="art-type">{a['type']}</span>
            <span class="status-pill {'ok' if a['exists'] else 'warn'}">{'LISTO' if a['exists'] else 'PENDIENTE'}</span>
          </div>
          <h4>{a['title']}</h4>
          <p>{a['desc']}</p>
          <a class="art-link" href="{a['file']}" target="_blank">Abrir artefacto →</a>
        </div>
        """
        for a in artifacts
    )

    c2_rows = [
        ("Desempleado 1975 + Con Título", c2["unemployed_with_degree"]),
        ("Desempleado 1975 + Sin Título", c2["unemployed_no_degree"]),
        ("Ocupado 1975 + Con Título", c2["employed_with_degree"]),
        ("Ocupado 1975 + Sin Título", c2["employed_no_degree"]),
    ]
    c2_table_html = "\n".join(
        f"""
        <tr>
          <td><strong>{label}</strong></td>
          <td>{row['n']}</td>
          <td style="color:{'#10b981' if row['cate_usd'] >= 0 else '#f59e0b'}; font-weight:700;">${row['cate_usd']:+,.2f}</td>
          <td>[${row['ci95_usd'][0]:+,.2f}, ${row['ci95_usd'][1]:+,.2f}]</td>
          <td>{'✅ Priorizar' if row['cate_usd'] > 0 else '⛔ No focalizar'}</td>
        </tr>
        """
        for label, row in c2_rows
    )

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Executive Artifacts &amp; Key Metrics Dashboard — Odysseus Causal Lab</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <style>
    :root {{ --bg:#090f1c; --card:#111a2e; --card2:#0f172a; --border:#243554; --text:#e2e8f0; --muted:#94a3b8; --teal:#14b8a6; --sky:#38bdf8; --green:#10b981; --red:#ef4444; --amber:#f59e0b; }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ font-family:Inter,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--text); padding:26px; line-height:1.45; }}
    .hero {{ background:linear-gradient(135deg,#0f172a 0%,#1e1b4b 60%,#0f766e 100%); border:1px solid #334155; border-radius:16px; padding:22px 26px; margin-bottom:22px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:14px; }}
    .hero h1 {{ font-size:1.5rem; margin-bottom:5px; }}
    .hero p {{ color:#cbd5e1; font-size:0.9rem; }}
    .pill-group {{ display:flex; gap:10px; flex-wrap:wrap; }}
    .badge {{ background:rgba(16,185,129,0.16); color:#6ee7b7; border:1px solid #10b981; padding:6px 12px; border-radius:999px; font-size:0.78rem; font-weight:600; }}
    .section-title {{ font-size:1.05rem; font-weight:700; color:var(--sky); margin:22px 0 12px; text-transform:uppercase; letter-spacing:0.05em; }}
    .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(205px,1fr)); gap:14px; }}
    .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
    .kpi-label {{ font-size:0.72rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; }}
    .kpi-val {{ font-size:1.5rem; font-weight:800; margin-top:6px; }}
    .kpi-sub {{ font-size:0.78rem; color:var(--teal); margin-top:5px; }}
    .art-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:14px; }}
    .art-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; display:flex; flex-direction:column; justify-content:space-between; }}
    .art-top {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }}
    .art-type {{ font-size:0.72rem; color:var(--sky); font-weight:600; text-transform:uppercase; }}
    .status-pill {{ font-size:0.68rem; padding:2px 8px; border-radius:999px; font-weight:700; }}
    .status-pill.ok {{ background:rgba(16,185,129,0.18); color:#6ee7b7; border:1px solid #10b981; }}
    .status-pill.warn {{ background:rgba(245,158,11,0.18); color:#fcd34d; border:1px solid #f59e0b; }}
    .art-card h4 {{ font-size:1rem; margin-bottom:6px; }}
    .art-card p {{ font-size:0.83rem; color:var(--muted); margin-bottom:12px; }}
    .art-link {{ color:#38bdf8; text-decoration:none; font-size:0.84rem; font-weight:600; }}
    .art-link:hover {{ text-decoration:underline; }}
    .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(440px,1fr)); gap:18px; margin-top:16px; }}
    .panel {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }}
    .panel h3 {{ font-size:0.98rem; margin-bottom:12px; color:var(--sky); }}
    table {{ width:100%; border-collapse:collapse; font-size:0.85rem; }}
    th, td {{ padding:10px 8px; border-bottom:1px solid var(--border); text-align:left; }}
    th {{ color:var(--muted); font-size:0.76rem; text-transform:uppercase; }}
    .master-img {{ width:100%; border-radius:10px; border:1px solid var(--border); margin-top:8px; background:#fff; }}
  </style>
</head>
<body>
  <div class="hero">
    <div>
      <h1>📊 Executive Artifacts &amp; Key Metrics Dashboard</h1>
      <p>Proyecto <strong>Causal Inference, Counterfactuals &amp; Occam's Razor</strong> • LaLonde (1986, N = {rep['dataset']['n_rows']}) • Lead Architect: <strong>Guillén Concepción</strong></p>
    </div>
    <div class="pill-group">
      <span class="badge">Placebo Test: {'PASSED' if plac['passed'] else 'WARN'} (μ = ${plac['placebo_ipw_mean_usd']:+,.0f})</span>
      <span class="badge">Occam BIC: {occ['bic_winner']}</span>
      <span class="badge">ESS: {ess['ess_treated']:.0f}T / {ess['ess_control']:.0f}C</span>
    </div>
  </div>

  <div class="section-title">1. Métricas Más Importantes del Proyecto (KPIs Ejecutivos)</div>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Error Ingenuo (Sesgo Selección)</div>
      <div class="kpi-val" style="color:var(--red);">${p2['naive_difference_usd']:+,.2f}</div>
      <div class="kpi-sub">corr(treat, re75) = {p3['confounder_corr_treat_re75']}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Efecto Causal Real (AIPW ATT)</div>
      <div class="kpi-val" style="color:var(--green);">${p2['doubly_robust_att_treated_usd']:+,.2f}</div>
      <div class="kpi-sub">IC 95%: [${att_lo:+,.0f}, ${att_hi:+,.0f}]</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">OLS-HC3 Tratamiento (Parcial)</div>
      <div class="kpi-val" style="color:var(--sky);">${treat_c['estimate']:+,.2f}</div>
      <div class="kpi-sub">p = {treat_c['p_value']} • R² Total = {p1['ols_hc3']['r2']*100:.1f}%</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Segmento Estrella (CATE 2×2)</div>
      <div class="kpi-val" style="color:var(--green);">${c2['unemployed_with_degree']['cate_usd']:+,.2f}</div>
      <div class="kpi-sub">Desempleado 75 + Título (n={c2['unemployed_with_degree']['n']})</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Ganancia Política Focalizada</div>
      <div class="kpi-val" style="color:var(--teal);">+${pol['net_targeting_gain_usd']:,.0f}</div>
      <div class="kpi-sub">Focalizar {pol['targeted_share_pct']}% vs. Universal (${pol['universal_total_value_usd']:,.0f})</div>
    </div>
  </div>

  <div class="section-title">2. Inventario Central de Artefactos del Proyecto</div>
  <div class="art-grid">
    {artifact_cards_html}
  </div>

  <div class="grid-2">
    <div class="panel">
      <h3>📈 Cascada de Evidencia Causal (De Correlación Ingenua a Segmento Óptimo)</h3>
      <div id="cascade-chart" style="height:300px;"></div>
    </div>
    <div class="panel">
      <h3>🎯 Matriz de Decisión por Condiciones Combinadas (2×2 CATE)</h3>
      <table>
        <thead>
          <tr><th>Segmento</th><th>N</th><th>CATE (USD)</th><th>IC 95% Bootstrap</th><th>Acción</th></tr>
        </thead>
        <tbody>
          {c2_table_html}
        </tbody>
      </table>
    </div>
  </div>

  <div class="section-title">3. Artefacto Visual Maestro Embebido (6 Paneles)</div>
  <div class="panel">
    <h3>🖼️ causal_analysis_master.png</h3>
    <img class="master-img" src="figures/causal_analysis_master.png" alt="Artefacto Visual Maestro de Inferencia Causal" />
  </div>

  <script>
    Plotly.newPlot('cascade-chart', [{{
      type: 'bar',
      x: ['Diferencia Ingenua', 'IPW ATE', 'AIPW ATT (Tratados)', 'OLS-HC3 Partial', 'Desemp.75 + Título'],
      y: [{p2['naive_difference_usd']}, {p2['ipw_ate_usd']}, {p2['doubly_robust_att_treated_usd']}, {treat_c['estimate']}, {c2['unemployed_with_degree']['cate_usd']}],
      marker: {{ color: ['#ef4444', '#3b82f6', '#10b981', '#0ea5e9', '#14b8a6'] }}
    }}], {{
      margin: {{ t: 15, b: 55, l: 60, r: 15 }},
      paper_bgcolor: 'rgba(0,0,0,0)',
      plot_bgcolor: 'rgba(0,0,0,0)',
      xaxis: {{ color: '#e2e8f0' }},
      yaxis: {{ title: 'Efecto Estimado en re78 ($ USD)', color: '#e2e8f0', gridcolor: '#1e293b' }}
    }}, {{ displayModeBar: false }});
  </script>
</body>
</html>"""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    p = generate_executive_artifacts_dashboard()
    print(f"[Executive Artifacts Dashboard] Exported: {p}")
