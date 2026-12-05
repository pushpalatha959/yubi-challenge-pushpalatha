"""FastAPI REST API and minimal web UI for the bond pricing engine."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field

from bond_engine.curve import (
    InterpolationMethod,
    StaleMarketDataError,
    bootstrap_zero_curve,
    price_bond_on_curve,
)
from bond_engine.elasticity import estimate_price_elasticity, generate_synthetic_order_data
from bond_engine.models import (
    BondTermSheet,
    ZeroCurveQuote,
    parse_bonds_with_yields_csv,
    to_decimal,
)
from bond_engine.pricing import (
    BondPricingResult,
    SolverConvergenceError,
    price_bond_from_yield,
    solve_ytm_from_price,
)

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
SAMPLE_QUOTES_PATH = Path(__file__).resolve().parents[2] / "data" / "sample_market_quotes.json"

app = FastAPI(
    title="Yubi High-Precision Bond Pricing Engine",
    version="0.1.0",
    description="Deterministic Decimal bond pricing, zero-curve bootstrapping, and synthetic demand elasticity.",
)


class PriceRequest(BaseModel):
    """Request to price a bond from YTM or solve YTM from clean price."""

    model_config = ConfigDict(extra="forbid")

    bond: BondTermSheet
    yield_to_maturity: Decimal | None = None
    clean_price: Decimal | None = None


class CurvePriceRequest(BaseModel):
    """Request to bootstrap a zero curve and price a bond with spread."""

    model_config = ConfigDict(extra="forbid")

    bond: BondTermSheet
    valuation_time: datetime
    quotes: list[ZeroCurveQuote]
    spread_bps: Decimal = Decimal("0")
    interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF


class SampleCurvePriceRequest(BaseModel):
    """Request to price a bond over the bundled sample zero curve."""

    model_config = ConfigDict(extra="forbid")

    bond: BondTermSheet
    spread_bps: Decimal = Decimal("0")


class CsvPriceRequest(BaseModel):
    """Batch CSV term-sheet valuation request."""

    model_config = ConfigDict(extra="forbid")

    csv_text: str = Field(min_length=1)
    default_ytm: Decimal = Decimal("0.05")


class ElasticityRequest(BaseModel):
    """Seeded synthetic log-log demand elasticity estimation request."""

    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    n_observations: int = Field(default=200, ge=3, le=50_000)
    true_alpha: float = 14.0
    true_elasticity: float = -1.85
    price_min: float = Field(default=95.0, gt=0.0)
    price_max: float = Field(default=105.0, gt=0.0)
    noise_std: float = Field(default=0.05, ge=0.0)
    marginal_cost: float | None = None


def _serialize_decimal_obj(obj: Any) -> Any:
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _serialize_decimal_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_decimal_obj(v) for v in obj]
    return obj


def _result_to_json(res: BondPricingResult) -> dict[str, Any]:
    return _serialize_decimal_obj(asdict(res))


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the interactive bond pricing UI."""
    return HTMLResponse(STATIC_INDEX.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness endpoint."""
    return {"status": "ok"}


@app.post("/api/v1/price")
def api_price_bond(req: PriceRequest) -> dict[str, Any]:
    """Price a bond given either yield_to_maturity or clean_price."""
    if (req.yield_to_maturity is None) == (req.clean_price is None):
        raise HTTPException(
            status_code=422,
            detail="Provide exactly one of yield_to_maturity or clean_price",
        )
    try:
        if req.yield_to_maturity is not None:
            ytm = to_decimal(req.yield_to_maturity, "yield_to_maturity")
            res = price_bond_from_yield(req.bond, ytm)
        else:
            cp = to_decimal(req.clean_price, "clean_price")
            res = solve_ytm_from_price(req.bond, cp)
        return _result_to_json(res)
    except (ValueError, SolverConvergenceError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/price-csv")
def api_price_csv(req: CsvPriceRequest) -> dict[str, Any]:
    """Parse and price all bonds in a validated CSV payload."""
    try:
        rows = parse_bonds_with_yields_csv(req.csv_text)
        out = []
        for bond, row_ytm in rows:
            y = row_ytm if row_ytm is not None else req.default_ytm
            out.append(_result_to_json(price_bond_from_yield(bond, y)))
        return {"count": len(out), "results": out}
    except (ValueError, SolverConvergenceError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/curve/price")
def api_curve_price(req: CurvePriceRequest) -> dict[str, Any]:
    """Bootstrap zero curve (rejecting stale/invalid quotes) and price bond with spread."""
    try:
        curve = bootstrap_zero_curve(
            req.quotes,
            valuation_time=req.valuation_time,
            interpolation=req.interpolation,
        )
        res = price_bond_on_curve(req.bond, curve, spread_bps=req.spread_bps)
        return _serialize_decimal_obj(asdict(res))
    except (ValueError, StaleMarketDataError, SolverConvergenceError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/curve/sample-price")
def api_sample_curve_price(req: SampleCurvePriceRequest) -> dict[str, Any]:
    """Price bond over the bundled sample zero curve with given spread (bps)."""
    raw = json.loads(SAMPLE_QUOTES_PATH.read_text(encoding="utf-8"))
    val_time = datetime.fromisoformat(raw["valuation_time"].replace("Z", "+00:00"))
    quotes = [ZeroCurveQuote.model_validate(q) for q in raw["quotes"]]
    curve = bootstrap_zero_curve(
        quotes,
        valuation_time=val_time,
        interpolation=InterpolationMethod(raw["interpolation"]),
    )
    try:
        res = price_bond_on_curve(req.bond, curve, spread_bps=req.spread_bps)
        return _serialize_decimal_obj(asdict(res))
    except (ValueError, SolverConvergenceError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/elasticity")
def api_elasticity(req: ElasticityRequest) -> dict[str, Any]:
    """Estimate log-log OLS demand elasticity on seeded synthetic order data."""
    try:
        ds = generate_synthetic_order_data(
            seed=req.seed,
            n_observations=req.n_observations,
            true_alpha=req.true_alpha,
            true_elasticity=req.true_elasticity,
            price_min=req.price_min,
            price_max=req.price_max,
            noise_std=req.noise_std,
        )
        est = estimate_price_elasticity(
            ds.prices, ds.quantities, marginal_cost=req.marginal_cost
        )
        return asdict(est)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
