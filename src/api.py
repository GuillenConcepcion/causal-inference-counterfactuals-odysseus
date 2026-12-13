"""
API de Serving en Producción para Inferencia Causal y Contrafactuales (`src/api.py`).
Expone endpoints REST con FastAPI + Pydantic para consultar métricas auditadas y
prescribir decisiones contrafactuales individuales en tiempo real.

Endpoints:
- GET /health
- GET /metrics/summary
- POST /predict/counterfactual

Author: Guillén Concepción (Senior Data Scientist & MLOps Engineer)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.causal_engine import run_causal_lab

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORT_JSON = REPORTS_DIR / "causal_lab_report.json"

app = FastAPI(
    title="Odysseus Causal Inference & Counterfactual Engine API",
    description="Servicio MLOps de inferencia causal parcial, contrafactuales AIPW/CATE y política prescriptiva.",
    version="1.0.0",
)


def _load_report() -> Dict[str, Any]:
    if REPORT_JSON.exists():
        return json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    return run_causal_lab()


class CandidateProfile(BaseModel):
    age: int = Field(25, ge=16, le=75, description="Edad del individuo en años")
    educ: int = Field(12, ge=0, le=22, description="Años de educación formal")
    married: int = Field(0, ge=0, le=1, description="1 si está casado/a")
    nodegree: int = Field(0, ge=0, le=1, description="1 si no posee título secundario")
    re74: float = Field(0.0, ge=0.0, description="Ingresos reales 1974 (USD)")
    re75: float = Field(0.0, ge=0.0, description="Ingresos reales 1975 (USD)")
    is_black: int = Field(0, ge=0, le=1, description="Indicador demográfico")
    is_hispan: int = Field(0, ge=0, le=1, description="Indicador demográfico")


@app.get("/health")
def health() -> Dict[str, Any]:
    rep = _load_report()
    return {
        "status": "ok",
        "dataset": rep["dataset"]["name"],
        "n_rows": rep["dataset"]["n_rows"],
        "placebo_test_passed": rep["pillar_3_correlation_vs_causation_and_occam"]["placebo_refutation_test"]["passed"],
    }


@app.get("/metrics/summary")
def metrics_summary() -> Dict[str, Any]:
    return _load_report()


@app.post("/predict/counterfactual")
def predict_counterfactual(profile: CandidateProfile) -> Dict[str, Any]:
    rep = _load_report()
    coefs = {c["term"]: c["estimate"] for c in rep["pillar_1_partial_causality"]["ols_hc3"]["coefficients"]}
    c2x2 = rep["pillar_2_counterfactuals"]["combined_conditions_2x2_cate"]

    y0 = max(
        0.0,
        coefs.get("intercept", 0.0)
        + coefs.get("age", 0.0) * profile.age
        + coefs.get("educ", 0.0) * profile.educ
        + coefs.get("married", 0.0) * profile.married
        + coefs.get("nodegree", 0.0) * profile.nodegree
        + coefs.get("re74", 0.0) * profile.re74
        + coefs.get("re75", 0.0) * profile.re75
        + coefs.get("is_black", 0.0) * profile.is_black
        + coefs.get("is_hispan", 0.0) * profile.is_hispan,
    )

    if profile.re75 == 0 and profile.nodegree == 0:
        seg_key = "unemployed_with_degree"
    elif profile.re75 == 0 and profile.nodegree == 1:
        seg_key = "unemployed_no_degree"
    elif profile.re75 > 0 and profile.nodegree == 0:
        seg_key = "employed_with_degree"
    else:
        seg_key = "employed_no_degree"

    seg = c2x2[seg_key]
    cate = float(seg["cate_usd"])
    y1 = max(0.0, y0 + cate)

    return {
        "segment": seg_key,
        "counterfactual_y0_usd": round(y0, 2),
        "expected_y1_usd": round(y1, 2),
        "estimated_cate_usd": round(cate, 2),
        "cate_ci95_usd": seg["ci95_usd"],
        "prescriptive_decision": "PRIORIZAR (CATE > 0)" if cate > 0 else "NO FOCALIZAR (CATE <= 0)",
    }
