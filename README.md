# 🧬 Causal Inference & Counterfactual Decision Engine — From Selection Bias to +$976K Policy Uplift

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?logo=fastapi&logoColor=white)](src/api.py)
[![Tests](https://img.shields.io/badge/Pytest-3%2F3%20PASSED-10B981?logo=pytest&logoColor=white)](tests/test_causal_lab.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](LICENSE)

![Causal Inference & Counterfactual Engine Banner](images/causal_inference_banner.png)

> **Proyecto Odysseus — Laboratorio End-to-End de Inferencia Causal, Contrafactuales y Serving MLOps**  
> Implementación reproducible de los tres pilares fundamentales del razonamiento causal (**Causalidad Parcial**, **Contrafactuales AIPW/CATE** y **Correlación vs. Causalidad + Navaja de Occam**) sobre el dataset histórico **LaLonde (1986) National Supported Work (NSW) Job Training** (`N = 614`: `185` tratados y `429` controles).

---

## 📊 Resultados Verificados (Resumen Ejecutivo)

| Dimensión Analítica | Métrica Clave | Valor Verificado | Interpretación de Negocio |
| :--- | :--- | :---: | :--- |
| **Sesgo de Selección** | Diferencia Ingenua (`T=1` vs `T=0`) | **`-$635.03` USD** | Error clásico por selección negativa ($\text{corr}(T, \text{re75}) = -0.1302$) |
| **Contrafactuales (ATT)** | **AIPW ATT** (Doubly Robust) | **`+$1,315.05` USD** | Impacto causal real sobre los participantes del programa |
| **Causalidad Parcial** | **OLS-HC3** (`treat`) | **`+$1,548.24` USD** ($p = 0.0394$) | Coexiste con `re74` ($\Delta R^2=3.65\%$) y `educ` ($\Delta R^2=0.92\%$) |
| **Condición Combinada** | **CATE 2×2** (`Desemp. 75 + Título`) | **`+$2,748.15` USD** | IC 95% Bootstrap: `[$1,930.61, $3,633.58]` ($n = 84$) |
| **Política Prescriptiva** | Ganancia Neta por Focalizar (`CATE > 0`) | **`+$976,253.65` USD** | Focalizar `52.4%` (`$1,012,250`) vs. Universal (`$35,996`) |
| **Validación & Parsimonia** | **Test Placebo** / **Navaja de Occam (BIC)** | **`-$64.12` (PASSED)** / **10 params** | `BIC = 12,659.70` vence al modelo sobreparametrizado (`12,680.85`) |

### 🎬 Video Showcase Ejecutivo
![Causal Lab Video Showcase](reports/causal_lab_showcase.gif)  
📹 **Descargar / Ver Video HD 720p:** [`reports/causal_lab_showcase.mp4`](reports/causal_lab_showcase.mp4)

---

## 🎯 Los 3 Pilares del Proyecto

### 1. Causalidad Parcial (*Partial Causality*)
Una relación causal casi nunca es explicada por un único factor; múltiples causas actúan simultáneamente sobre el resultado $Y$ (`re78`, ingresos reales en 1978).
- **Modelo Multivariado OLS con errores robustos HC3:** $\text{re78}_i = \beta_0 + \beta_1 \text{treat}_i + \beta_2 \text{age}_i + \beta_3 \text{educ}_i + \beta_4 \text{nodegree}_i + \beta_5 \text{married}_i + \beta_6 \text{re74}_i + \beta_7 \text{re75}_i + \dots + \varepsilon_i$
- **Contribución Marginal Única ($\Delta R^2_{\text{parcial}}$):** Cuantificamos cuánto explica cada causa por separado (`re74`, `educ`, `re75`, `treat`, etc.) sobre la variabilidad total del ingreso futuro.

### 2. Contrafactuales y Condiciones Combinadas (*Counterfactuals & CATE*)
> *"Si $X$ no hubiera ocurrido, ¿habría ocurrido $Y$ de todos modos?"*

- **Sesgo de Selección (Diferencia Ingenua):** La comparación cruda entre tratados y controles arroja una diferencia negativa (`-$635.03`), porque al programa ingresaron personas con ingresos previos mucho menores (`corr(treat, re75) = -0.1302`).
- **Estimadores Contrafactuales:** Implementamos **IPW (Inverse Probability Weighting)** y **Doubly Robust (AIPW / DR-ATT)** mediante Propensity Score (`StandardScaler + LogisticRegression`) para estimar el efecto causal real sobre los tratados (**ATT**).
- **Condiciones Combinadas (CATE):** Evaluamos si el efecto depende del contexto previo (`re75 == 0` desempleados vs. `re75 > 0` empleados en 1975), demostrando por qué una causa puede producir su efecto solo bajo ciertas condiciones específicas.

### 3. Correlación frente a Causalidad & Navaja de Occam
Los diagramas de dispersión (*scatterplots*) muestran co-movimiento, pero no dirección causal.
- **Evaluación Bidireccional:** Contrastamos la dirección temporal válida (`re75 -> re78`) frente a explicaciones espurias o invertidas (`treat -> re78` crudo vs. `re75 -> treat`).
- **Navaja de Occam (Criterio BIC):** Comparamos tres modelos de complejidad creciente (Simple con 5 parámetros, Completo con 10 parámetros y Sobreparametrizado con 15 parámetros) para seleccionar la explicación más simple que mejor se ajusta a los hechos sin sobreajuste.

---

## 📁 Estructura del Proyecto

```text
causal-inference-counterfactuals-odysseus/
├── .github/workflows/
│   └── ci.yml                              # CI automatizado (GitHub Actions + Pytest)
├── data/
│   └── lalonde.csv                         # Dataset LaLonde (1986), N = 614
├── notebooks/
│   └── 01_eda_and_causal_visualization.ipynb  # EDA Senior, Fórmulas, RQ1–RQ6 y Visualizaciones
├── src/
│   ├── __init__.py
│   ├── causal_engine.py                    # Motor econométrico (OLS-HC3, IPW, AIPW-ATT, CATE 2x2, Placebo, BIC)
│   ├── visualize_causality.py              # Artefacto visual maestro de 6 paneles (causal_analysis_master.png)
│   ├── dashboard.py                        # Cockpit interactivo HTML + Simulador Contrafactual
│   ├── executive_dashboard.py              # Dashboard Ejecutivo de Artefactos y Métricas Clave
│   ├── video_showcase.py                   # Generador de Video Showcase HD 720p (MP4 + GIF)
│   └── api.py                              # API REST FastAPI (/health, /metrics/summary, /predict/counterfactual)
├── reports/
│   ├── causal_lab_report.json              # Resultados cuantitativos exportados
│   ├── causal_lab_dashboard.html           # Cockpit interactivo Plotly.js + Simulador
│   ├── executive_artifacts_dashboard.html  # Dashboard Ejecutivo de Artefactos y Métricas Clave
│   ├── causal_lab_showcase.mp4             # Video Showcase HD 720p
│   ├── causal_lab_showcase.gif             # Preview animado para GitHub
│   └── figures/
│       └── causal_analysis_master.png      # Artefacto visual maestro (6 paneles)
├── tests/
│   └── test_causal_lab.py                  # Suite de pruebas automatizadas (Pytest + FastAPI TestClient)
├── images/
│   ├── causal_inference_banner.png         # Banner oficial 16:9
│   └── guillen_logo.png
├── EXECUTIVE_DECISION_REPORT.md            # Reporte Ejecutivo C-Level (CoNVO + Toulmin + Escenarios)
├── Dockerfile                              # Contenedor reproducible para FastAPI Serving
├── LICENSE                                 # Licencia MIT
├── pytest.ini
├── requirements.txt
└── README.md
```

---

## 🚀 Ejecución Rápida (Quickstart)

```powershell
# 1. Instalar dependencias (si es necesario)
pip install -r requirements.txt

# 2. Ejecutar motor de inferencia causal
python -m src.causal_engine

# 3. Generar artefacto visual estático (PNG)
python -m src.visualize_causality

# 4. Generar dashboards interactivos (Cockpit + Executive Artifacts)
python -m src.dashboard
python -m src.executive_dashboard

# 5. Renderizar video showcase HD (MP4 + GIF)
python -m src.video_showcase

# 6. Levantar API REST en producción (FastAPI + Uvicorn)
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload

# 7. Ejecutar suite de pruebas
python -m pytest -v
```

### 🌐 Ejemplo de Consumo API (`POST /predict/counterfactual`)

```bash
curl -X POST "http://localhost:8000/predict/counterfactual" \
  -H "Content-Type: application/json" \
  -d '{"age": 28, "educ": 12, "married": 0, "nodegree": 0, "re74": 0, "re75": 0}'
```

```json
{
  "segment": "unemployed_with_degree",
  "counterfactual_y0_usd": 5277.23,
  "expected_y1_usd": 8025.38,
  "estimated_cate_usd": 2748.15,
  "cate_ci95_usd": [1930.61, 3633.58],
  "prescriptive_decision": "PRIORIZAR (CATE > 0)"
}
```

### 🐳 Ejecución en Contenedor (Docker / Podman)
```bash
docker build -t causal-decision-engine .
docker run -p 8000:8000 causal-decision-engine
```

---

## 👨‍💻 Autor & Arquitectura

<img src="images/guillen_logo.png" alt="Guillén Concepción" width="90" align="right"/>

**Guillén Concepción** — *Senior Data Scientist & MLOps Engineer*  
Especialista en diseño, desarrollo y despliegue de soluciones de Inteligencia Artificial, Inferencia Causal y MLOps centradas en valor de negocio.

- **Portfolio Hub:** https://guillenconcepcion.github.io/
- **LinkedIn:** https://www.linkedin.com/in/guillen-concepcion-25266b127
- **GitHub:** https://github.com/GuillenConcepcion
- **Email:** guillenconcepcion@gmail.com
