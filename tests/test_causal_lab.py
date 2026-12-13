from pathlib import Path
from fastapi.testclient import TestClient
from src.api import app
from src.causal_engine import run_causal_lab
from src.dashboard import DASHBOARD_HTML, generate_causal_dashboard
from src.executive_dashboard import EXEC_DASHBOARD_HTML, generate_executive_artifacts_dashboard
from src.visualize_causality import generate_causal_figures


def test_partial_causality_and_counterfactuals_lalonde() -> None:
    rep = run_causal_lab()
    assert rep["dataset"]["n_rows"] == 614
    p1 = rep["pillar_1_partial_causality"]
    assert 0.10 < p1["ols_hc3"]["r2"] < 0.30
    treat_coef = [c for c in p1["ols_hc3"]["coefficients"] if c["term"] == "treat"][0]
    assert treat_coef["estimate"] > 1000.0

    p2 = rep["pillar_2_counterfactuals"]
    # Naive difference is negative due to selection bias, while counterfactual ATT/IPW is positive
    assert p2["naive_difference_usd"] < 0.0
    assert p2["ipw_ate_usd"] > 0.0
    assert p2["doubly_robust_att_treated_usd"] > 500.0
    assert len(p2["doubly_robust_att_ci95_usd"]) == 2
    assert len(p2["covariate_balance_smd"]) == 8
    assert "unemployed_with_degree" in p2["combined_conditions_2x2_cate"]
    assert p2["prescriptive_policy_uplift"]["net_targeting_gain_usd"] > 0.0


def test_occam_razor_figures_and_dashboard() -> None:
    rep = run_causal_lab()
    p3 = rep["pillar_3_correlation_vs_causation_and_occam"]
    occ = p3["occam_razor_model_selection"]
    assert occ["full_model"]["bic"] < occ["overparameterized_model"]["bic"]
    assert p3["placebo_refutation_test"]["passed"] is True

    fig_path = generate_causal_figures()
    assert fig_path.exists()

    html_path = generate_causal_dashboard(DASHBOARD_HTML)
    assert html_path.exists()
    assert "Simulador Contrafactual Individual" in html_path.read_text(encoding="utf-8")

    exec_html = generate_executive_artifacts_dashboard(EXEC_DASHBOARD_HTML)
    assert exec_html.exists()
    assert "Executive Artifacts" in exec_html.read_text(encoding="utf-8")


def test_fastapi_serving_and_showcase_assets() -> None:
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_pred = client.post(
        "/predict/counterfactual",
        json={"age": 28, "educ": 12, "married": 0, "nodegree": 0, "re74": 0.0, "re75": 0.0},
    )
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["segment"] == "unemployed_with_degree"
    assert body["estimated_cate_usd"] > 0.0
    assert body["prescriptive_decision"] == "PRIORIZAR (CATE > 0)"

    root = Path(__file__).resolve().parent.parent
    assert (root / "images" / "causal_inference_banner.png").exists()
    assert (root / "reports" / "causal_lab_showcase.mp4").exists()
    assert (root / "reports" / "causal_lab_showcase.gif").exists()
