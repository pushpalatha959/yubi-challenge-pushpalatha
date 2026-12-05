"""Stage 5 tests: FastAPI endpoints, web UI HTML, sample CSV/JSON data, and error handling."""

from pathlib import Path

from fastapi.testclient import TestClient

from bond_engine.api import app

client = TestClient(app)
ROOT_DIR = Path(__file__).resolve().parents[1]


def test_ui_and_health() -> None:
    h = client.get("/health")
    assert h.status_code == 200
    assert h.json() == {"status": "ok"}

    page = client.get("/")
    assert page.status_code == 200
    assert "High-Precision Bond Pricing Engine" in page.text


def test_api_price_and_ytm_solve() -> None:
    bond_payload = {
        "bond_id": "API-EXCEL",
        "face_value": "100",
        "coupon_rate": "0.0575",
        "frequency": 2,
        "issue_date": "2007-11-15",
        "settlement_date": "2008-02-15",
        "maturity_date": "2017-11-15",
        "day_count": "30/360 US",
    }
    r1 = client.post("/api/v1/price", json={"bond": bond_payload, "yield_to_maturity": "0.065"})
    assert r1.status_code == 200
    data1 = r1.json()
    assert data1["clean_price"] == "94.63436162"
    assert len(data1["cash_flows"]) == 20

    r2 = client.post("/api/v1/price", json={"bond": bond_payload, "clean_price": "94.63436162"})
    assert r2.status_code == 200
    assert abs(float(r2.json()["yield_to_maturity"]) - 0.065) < 1e-6

    # Reject providing both ytm and clean_price
    r_bad = client.post(
        "/api/v1/price",
        json={"bond": bond_payload, "yield_to_maturity": "0.065", "clean_price": "95"},
    )
    assert r_bad.status_code == 422


def test_api_sample_csv_curve_and_elasticity() -> None:
    csv_text = (ROOT_DIR / "data" / "sample_bonds.csv").read_text(encoding="utf-8")
    r_csv = client.post("/api/v1/price-csv", json={"csv_text": csv_text})
    assert r_csv.status_code == 200
    assert r_csv.json()["count"] == 6

    r_curve = client.post(
        "/api/v1/curve/sample-price",
        json={
            "bond": {
                "bond_id": "API-CURVE",
                "face_value": "100",
                "coupon_rate": "0.06",
                "frequency": 2,
                "issue_date": "2026-05-15",
                "settlement_date": "2026-05-15",
                "maturity_date": "2031-05-15",
                "day_count": "ACT/365F",
            },
            "spread_bps": "125",
        },
    )
    assert r_curve.status_code == 200
    assert float(r_curve.json()["clean_price"]) > 0

    r_el = client.post(
        "/api/v1/elasticity",
        json={"seed": 42, "n_observations": 200, "true_elasticity": -1.85, "marginal_cost": 55.0},
    )
    assert r_el.status_code == 200
    d_el = r_el.json()
    assert d_el["is_synthetic"] is True
    assert d_el["data_source"] == "SYNTHETIC_SEEDED_DATA"
    assert d_el["optimal_price_valid"] is True
