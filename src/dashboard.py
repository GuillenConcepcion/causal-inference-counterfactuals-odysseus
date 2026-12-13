"""
Dashboard Interactivo HTML5 de Inferencia Causal & Contrafactuales (`src/dashboard.py`).
Exporta `reports/causal_lab_dashboard.html` con Plotly.js y Simulador Contrafactual dinámico.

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
DASHBOARD_HTML = REPORTS_DIR / "causal_lab_dashboard.html"


def generate_causal_dashboard(output_path: Path = DASHBOARD_HTML) -> Path:
    from src.causal_engine import run_causal_lab

    rep = run_causal_lab()
    p1 = rep["pillar_1_partial_causality"]
    p2 = rep["pillar_2_counterfactuals"]
    p3 = rep["pillar_3_correlation_vs_causation_and_occam"]
    occ = p3["occam_razor_model_selection"]
    pol = p2["prescriptive_policy_uplift"]
    plac = p3["placebo_refutation_test"]

    # Extraer coeficientes reales de OLS-HC3 dinámicamente (cero hardcoding)
    coef_map = {c["term"]: c["estimate"] for c in p1["ols_hc3"]["coefficients"]}
    bics = [occ["simple_model"]["bic"], occ["full_model"]["bic"], occ["overparameterized_model"]["bic"]]
    bic_min = round(min(bics) - 15.0, 1)
    bic_max = round(max(bics) + 15.0, 1)
    att_lo, att_hi = p2["doubly_robust_att_ci95_usd"]

    html = f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Causal Inference &amp; Counterfactuals Lab — LaLonde (1986)</title>
  <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
  <style>
    :root {{ --bg:#0b1220; --card:#111a2e; --border:#253659; --text:#e2e8f0; --muted:#94a3b8; --teal:#14b8a6; --sky:#38bdf8; --amber:#f59e0b; }}
    * {{ box-sizing:border-box; margin:0; padding:0; }}
    body {{ font-family:Inter,-apple-system,sans-serif; background:var(--bg); color:var(--text); padding:24px; }}
    .header {{ background:linear-gradient(135deg,#0f172a,#1e1b4b); border:1px solid #312e81; border-radius:14px; padding:20px 24px; margin-bottom:20px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }}
    .header h1 {{ font-size:1.4rem; margin-bottom:6px; }}
    .header p {{ color:var(--muted); font-size:0.88rem; }}
    .badge {{ background:#064e3b; color:#6ee7b7; border:1px solid #10b981; padding:6px 12px; border-radius:999px; font-size:0.78rem; font-weight:600; }}
    .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin-bottom:20px; }}
    .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }}
    .kpi-label {{ font-size:0.73rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
    .kpi-val {{ font-size:1.45rem; font-weight:700; margin-top:4px; }}
    .kpi-sub {{ font-size:0.77rem; color:var(--teal); margin-top:4px; }}
    .grid-2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:18px; margin-bottom:18px; }}
    .panel {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; }}
    .panel h3 {{ font-size:0.98rem; margin-bottom:12px; color:var(--sky); }}
    label {{ display:block; font-size:0.84rem; color:var(--muted); margin:10px 0 4px; }}
    input[type=range], select {{ width:100%; }}
    select {{ background:#0f172a; color:var(--text); border:1px solid var(--border); padding:7px 10px; border-radius:8px; }}
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h1>🧬 Causal Inference &amp; Counterfactuals Lab — LaLonde (1986, N = {rep['dataset']['n_rows']})</h1>
      <p>Lead Architect: <strong>Guillén Concepción</strong> • Causalidad Parcial · Contrafactuales AIPW/ATT · Balance SMD · Navaja de Occam</p>
    </div>
    <div class="badge">Placebo Test: {'PASSED' if plac['passed'] else 'WARN'} (μ = ${plac['placebo_ipw_mean_usd']:+,.0f})</div>
  </div>

  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Diferencia Ingenua (Sesgada)</div>
      <div class="kpi-val" style="color:#ef4444;">${p2['naive_difference_usd']:+,.2f}</div>
      <div class="kpi-sub">Sesgo selección corr(T, re75) = {p3['confounder_corr_treat_re75']}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Efecto Causal Real (AIPW ATT)</div>
      <div class="kpi-val" style="color:#10b981;">${p2['doubly_robust_att_treated_usd']:+,.2f}</div>
      <div class="kpi-sub">IC 95%: [${att_lo:+,.0f}, ${att_hi:+,.0f}] • OLS: ${coef_map.get('treat', 0.0):+,.2f}</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Ganancia Política Focalizada</div>
      <div class="kpi-val" style="color:#38bdf8;">+${pol['net_targeting_gain_usd']:,.0f}</div>
      <div class="kpi-sub">Focalizar en CATE &gt; 0 ({pol['targeted_share_pct']}% cohorte)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Causalidad Parcial (R² Total)</div>
      <div class="kpi-val">{p1['ols_hc3']['r2']*100:.1f}%</div>
      <div class="kpi-sub">Múltiples causas concurrentes (re74, educ, treat)</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Navaja de Occam (Ganador BIC)</div>
      <div class="kpi-val" style="font-size:1.05rem; color:#38bdf8;">{occ['bic_winner']}</div>
      <div class="kpi-sub">BIC: {occ['full_model']['bic']:,.1f} vs {occ['overparameterized_model']['bic']:,.1f}</div>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h3>🎯 Simulador Contrafactual Individual: "¿Y si NO hubiera tomado la capacitación?"</h3>
      <label>Años de Educación (educ): <strong id="lbl-educ">11</strong></label>
      <input id="in-educ" type="range" min="4" max="16" step="1" value="11" oninput="runSim()" />
      <label>Ingreso previo 1975 (re75): <strong id="lbl-re75">$0</strong></label>
      <input id="in-re75" type="range" min="0" max="15000" step="500" value="0" oninput="runSim()" />
      <label>Edad (age): <strong id="lbl-age">25</strong></label>
      <input id="in-age" type="range" min="18" max="55" step="1" value="25" oninput="runSim()" />
      <label>Título Secundario (nodegree):</label>
      <select id="in-nodegree" onchange="runSim()">
        <option value="0">Con Título Escolar (nodegree = 0)</option>
        <option value="1" selected>Sin Título Escolar (nodegree = 1)</option>
      </select>
      <div id="sim-out" style="margin-top:14px; padding:14px; background:#0f172a; border:1px solid #253659; border-radius:10px; font-size:0.9rem;"></div>
    </div>
    <div class="panel">
      <h3>⚖️ Love Plot: Balance de Covariables (|SMD| Crudo vs. IPW)</h3>
      <div id="love-chart" style="height:310px;"></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h3>🔀 Condiciones Combinadas 2×2 (CATE: Empleo 75 × Título)</h3>
      <div id="cate-chart" style="height:290px;"></div>
    </div>
    <div class="panel">
      <h3>📊 Causalidad Parcial: Contribución Única al R² (%)</h3>
      <div id="partial-chart" style="height:290px;"></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="panel">
      <h3>🧭 Política Prescriptiva: Universal vs. Focalizada (CATE &gt; 0)</h3>
      <div id="policy-chart" style="height:270px;"></div>
    </div>
    <div class="panel">
      <h3>🪒 Navaja de Occam: Complejidad vs. BIC</h3>
      <div id="occam-chart" style="height:270px;"></div>
    </div>
  </div>

  <script>
    const COEF = {json.dumps(coef_map)};
    const PARTIAL = {json.dumps(p1['unique_r2_contributions'][:7])};
    const BAL = {json.dumps(p2['covariate_balance_smd'])};
    const C2X2 = {json.dumps(p2['combined_conditions_2x2_cate'])};
    const POL = {json.dumps(pol)};
    const OCC = {json.dumps(occ)};

    function runSim() {{
      const educ = parseFloat(document.getElementById('in-educ').value);
      const re75 = parseFloat(document.getElementById('in-re75').value);
      const age = parseFloat(document.getElementById('in-age').value);
      const nodeg = parseInt(document.getElementById('in-nodegree').value, 10);
      document.getElementById('lbl-educ').innerText = educ;
      document.getElementById('lbl-re75').innerText = '$' + re75.toLocaleString();
      document.getElementById('lbl-age').innerText = age;

      const y0 = Math.max(0, (COEF.intercept || 0) + (COEF.educ || 0) * educ + (COEF.age || 0) * age + (COEF.re75 || 0) * re75 + (COEF.nodegree || 0) * nodeg);
      let cate = 0;
      if (re75 === 0 && nodeg === 0) cate = C2X2.unemployed_with_degree.cate_usd;
      else if (re75 === 0 && nodeg === 1) cate = C2X2.unemployed_no_degree.cate_usd;
      else if (re75 > 0 && nodeg === 0) cate = C2X2.employed_with_degree.cate_usd;
      else cate = C2X2.employed_no_degree.cate_usd;

      const y1 = Math.max(0, y0 + cate);

      document.getElementById('sim-out').innerHTML = `
        <div style="display:flex;justify-content:space-between;margin-bottom:6px;"><span>Contrafactual SIN capacitación Ŷ(0):</span><strong>$${{y0.toFixed(0)}}</strong></div>
        <div style="display:flex;justify-content:space-between;margin-bottom:6px;"><span>Resultado CON capacitación Ŷ(1):</span><strong style="color:#38bdf8;">$${{y1.toFixed(0)}}</strong></div>
        <div style="display:flex;justify-content:space-between;"><span>Efecto Causal Combinado (CATE 2×2):</span><strong style="color:${{cate>=0?'#10b981':'#f59e0b'}};">$${{cate>=0?'+':''}}${{cate.toFixed(0)}}</strong></div>
      `;
    }}

    const balRev = [...BAL].reverse();
    Plotly.newPlot('love-chart', [
      {{ type:'scatter', mode:'markers', name:'Crudo (|SMD|)', y:balRev.map(x=>x.covariate), x:balRev.map(x=>x.abs_smd_raw), marker:{{color:'#ef4444', size:10}} }},
      {{ type:'scatter', mode:'markers', name:'Ponderado IPW', y:balRev.map(x=>x.covariate), x:balRev.map(x=>x.abs_smd_ipw), marker:{{color:'#10b981', size:10, symbol:'diamond'}} }}
    ], {{
      margin:{{t:20,b:40,l:85,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)',
      xaxis:{{title:'|SMD| (Umbral 0.10)', color:'#e2e8f0', gridcolor:'#1e293b'}}, yaxis:{{color:'#e2e8f0'}},
      legend:{{orientation:'h', y:1.12, font:{{color:'#e2e8f0'}}}},
      shapes:[{{type:'line', x0:0.10, x1:0.10, y0:-0.5, y1:balRev.length-0.5, line:{{color:'#94a3b8', dash:'dash'}}}}]
    }}, {{displayModeBar:false}});

    Plotly.newPlot('partial-chart', [{{
      type:'bar', orientation:'h',
      y:PARTIAL.map(x=>x.cause).reverse(),
      x:PARTIAL.map(x=>x.unique_r2_contribution*100).reverse(),
      marker:{{color:'#0ea5e9'}}
    }}], {{ margin:{{t:15,b:40,l:95,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{title:'% Puntos de R² Únicos', color:'#e2e8f0', gridcolor:'#1e293b'}}, yaxis:{{color:'#e2e8f0'}} }}, {{displayModeBar:false}});

    const c2Vals = [C2X2.unemployed_with_degree.cate_usd, C2X2.unemployed_no_degree.cate_usd, C2X2.employed_with_degree.cate_usd, C2X2.employed_no_degree.cate_usd];
    Plotly.newPlot('cate-chart', [{{
      type:'bar',
      x:['Desemp.75 + Título', 'Desemp.75 + Sin Tít.', 'Ocupado 75 + Título', 'Ocupado 75 + Sin Tít.'],
      y:c2Vals,
      marker:{{color:c2Vals.map(v=>v>=0?'#10b981':'#f59e0b')}}
    }}], {{ margin:{{t:15,b:65,l:55,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{color:'#e2e8f0'}}, yaxis:{{title:'CATE ($)', color:'#e2e8f0', gridcolor:'#1e293b'}} }}, {{displayModeBar:false}});

    Plotly.newPlot('policy-chart', [{{
      type:'bar',
      x:['Programa Universal (100%)', `Focalizada CATE>0 (${{POL.targeted_share_pct}}%)`],
      y:[POL.universal_total_value_usd, POL.targeted_total_value_usd],
      marker:{{color:['#64748b', '#14b8a6']}}
    }}], {{ margin:{{t:15,b:50,l:65,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{color:'#e2e8f0'}}, yaxis:{{title:'Valor Agregado Total ($)', color:'#e2e8f0', gridcolor:'#1e293b'}} }}, {{displayModeBar:false}});

    Plotly.newPlot('occam-chart', [{{
      type:'bar',
      x:[`Simple (${{OCC.simple_model.params}}p)`, `Completo (${{OCC.full_model.params}}p)`, `Sobreparam. (${{OCC.overparameterized_model.params}}p)`],
      y:[OCC.simple_model.bic, OCC.full_model.bic, OCC.overparameterized_model.bic],
      marker:{{color:['#38bdf8','#10b981','#ef4444']}}
    }}], {{ margin:{{t:15,b:45,l:65,r:15}}, paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', xaxis:{{color:'#e2e8f0'}}, yaxis:{{title:'BIC (Menor = Mejor)', range:[{bic_min}, {bic_max}], color:'#e2e8f0', gridcolor:'#1e293b'}} }}, {{displayModeBar:false}});

    runSim();
  </script>
</body>
</html>"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path


if __name__ == "__main__":
    p = generate_causal_dashboard()
    print(f"[Causal Lab Dashboard] Exported: {p}")
