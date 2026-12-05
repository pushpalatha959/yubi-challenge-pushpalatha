"""Stage 3 tests: Excel PRICE parity, risk metrics, YTM solver, and zero-curve bootstrapping."""

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal

import pytest

from bond_engine.curve import (
    InterpolationMethod,
    StaleMarketDataError,
    bootstrap_zero_curve,
    price_bond_on_curve,
    solve_z_spread_bps,
)
from bond_engine.daycount import DayCountConvention
from bond_engine.models import AmortizationItem, BondTermSheet, ZeroCurveQuote
from bond_engine.pricing import (
    SolverConvergenceError,
    price_bond_from_yield,
    solve_ytm_from_price,
)


def test_excel_price_reference() -> None:
    """Verify exact match to published Excel PRICE result: 94.63436162."""
    bond = BondTermSheet(
        bond_id="EXCEL-REF-1",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.0575"),
        frequency=2,
        issue_date=date(2007, 11, 15),
        settlement_date=date(2008, 2, 15),
        maturity_date=date(2017, 11, 15),
        day_count=DayCountConvention.THIRTY_360_US,
        redemption_value=Decimal("100"),
    )
    res = price_bond_from_yield(bond, Decimal("0.065"))
    assert res.clean_price == Decimal("94.63436162")
    assert res.dirty_price == res.clean_price + res.accrued_interest

    # Round-trip back to yield
    solved = solve_ytm_from_price(bond, res.clean_price)
    assert abs(solved.yield_to_maturity - Decimal("0.065")) < Decimal("1e-7")


def test_par_bond_on_coupon_date_and_determinism() -> None:
    bond = BondTermSheet(
        bond_id="PAR-COUPON",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        issue_date=date(2024, 1, 15),
        settlement_date=date(2025, 1, 15),  # Exact coupon date
        maturity_date=date(2030, 1, 15),
        day_count=DayCountConvention.THIRTY_360_US,
    )
    res1 = price_bond_from_yield(bond, Decimal("0.05"))
    res2 = price_bond_from_yield(bond, Decimal("0.05"))
    assert res1 == res2
    assert res1.accrued_interest == Decimal("0.00000000")
    assert res1.clean_price == Decimal("100.00000000")
    assert res1.dirty_price == Decimal("100.00000000")


def test_risk_metrics_finite_difference_and_negative_yield() -> None:
    bond = BondTermSheet(
        bond_id="RISK-1",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0.04"),
        frequency=2,
        issue_date=date(2024, 5, 15),
        settlement_date=date(2024, 8, 15),
        maturity_date=date(2034, 5, 15),
        day_count=DayCountConvention.ACT_ACT_ICMA,
    )
    for ytm in (Decimal("-0.005"), Decimal("0.045"), Decimal("0.12")):
        res = price_bond_from_yield(bond, ytm, round_output=False)
        dy = Decimal("0.0001")
        p_up = price_bond_from_yield(bond, ytm + dy, round_output=False).dirty_price
        p_dn = price_bond_from_yield(bond, ytm - dy, round_output=False).dirty_price

        # Monotonicity
        assert p_dn > res.dirty_price > p_up

        # Central finite-difference DV01 and convexity checks
        fd_dv01 = (p_dn - p_up) / Decimal("2")
        assert abs(res.dv01 - fd_dv01) < Decimal("1e-4")

        fd_conv = (p_dn + p_up - Decimal("2") * res.dirty_price) / (res.dirty_price * dy * dy)
        assert abs(res.convexity - fd_conv) < Decimal("1e-2")

        # Round-trip YTM even for negative yield
        solved = solve_ytm_from_price(bond, res.clean_price)
        assert abs(solved.yield_to_maturity - ytm) < Decimal("1e-7")


def test_amortizing_bond_pricing_and_roundtrip() -> None:
    bond = BondTermSheet(
        bond_id="AMORT-PR",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.07"),
        frequency=2,
        issue_date=date(2024, 1, 15),
        settlement_date=date(2024, 4, 15),
        maturity_date=date(2026, 1, 15),
        day_count=DayCountConvention.THIRTY_360_US,
        amortization_schedule=(
            AmortizationItem(payment_date=date(2025, 1, 15), principal_amount=Decimal("50")),
            AmortizationItem(payment_date=date(2026, 1, 15), principal_amount=Decimal("50")),
        ),
    )
    res = price_bond_from_yield(bond, Decimal("0.08"))
    solved = solve_ytm_from_price(bond, res.clean_price)
    assert abs(solved.yield_to_maturity - Decimal("0.08")) < Decimal("1e-7")


def test_solver_non_convergence_conditions() -> None:
    bond = BondTermSheet(
        bond_id="CONV-ERR",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=2,
        issue_date=date(2024, 1, 15),
        settlement_date=date(2024, 1, 15),
        maturity_date=date(2029, 1, 15),
    )
    with pytest.raises(SolverConvergenceError):
        solve_ytm_from_price(bond, Decimal("-5"))
    with pytest.raises(SolverConvergenceError):
        solve_ytm_from_price(bond, Decimal("1e50"))
    with pytest.raises(SolverConvergenceError):
        solve_ytm_from_price(bond, Decimal("92"), max_iterations=1)


def test_zero_curve_bootstrap_spread_and_stale_rejection() -> None:
    now = datetime(2026, 5, 15, 12, 0, tzinfo=timezone.utc)
    quotes = [
        ZeroCurveQuote(tenor_years="0.5", rate="0.045", instrument_type="deposit", quote_timestamp=now),
        ZeroCurveQuote(tenor_years="1.0", rate="0.048", instrument_type="par_bond", frequency=2, quote_timestamp=now),
        ZeroCurveQuote(tenor_years="2.0", rate="0.052", instrument_type="par_bond", frequency=2, quote_timestamp=now),
        ZeroCurveQuote(tenor_years="5.0", rate="0.056", instrument_type="par_bond", frequency=2, quote_timestamp=now),
    ]
    curve = bootstrap_zero_curve(
        quotes, valuation_time=now, interpolation=InterpolationMethod.LOG_LINEAR_DF
    )
    # Par bond at 2Y must re-price to 1.0 on the bootstrapped curve
    pv_2y = (
        Decimal("0.026") * curve.discount_factor(Decimal("0.5"))
        + Decimal("0.026") * curve.discount_factor(Decimal("1.0"))
        + Decimal("0.026") * curve.discount_factor(Decimal("1.5"))
        + Decimal("1.026") * curve.discount_factor(Decimal("2.0"))
    )
    assert abs(pv_2y - Decimal("1")) < Decimal("1e-12")

    # Spread pricing + Z-spread round-trip
    bond = BondTermSheet(
        bond_id="CORP-5Y",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        issue_date=date(2026, 5, 15),
        settlement_date=date(2026, 5, 15),
        maturity_date=date(2031, 5, 15),
        day_count=DayCountConvention.ACT_365F,
    )
    c_res = price_bond_on_curve(bond, curve, spread_bps=Decimal("125"))
    z_bps = solve_z_spread_bps(bond, curve, c_res.clean_price)
    assert abs(z_bps - Decimal("125")) < Decimal("0.001")

    # Reject stale quote
    stale_quotes = quotes[:-1] + [
        ZeroCurveQuote(
            tenor_years="5.0",
            rate="0.056",
            instrument_type="par_bond",
            quote_timestamp=now - timedelta(hours=30),
        )
    ]
    with pytest.raises(StaleMarketDataError, match="Stale quote"):
        bootstrap_zero_curve(stale_quotes, valuation_time=now)

    # Reject future-dated quote
    future_quotes = quotes[:-1] + [
        ZeroCurveQuote(
            tenor_years="5.0",
            rate="0.056",
            instrument_type="par_bond",
            quote_timestamp=now + timedelta(hours=1),
        )
    ]
    with pytest.raises(StaleMarketDataError, match="Future-dated quote"):
        bootstrap_zero_curve(future_quotes, valuation_time=now)
