"""Property-based invariant tests using Hypothesis across unseen bond parameters."""

from datetime import date, timedelta
from decimal import Decimal

from hypothesis import given, settings
from hypothesis import strategies as st

from bond_engine.batch import price_bonds_batch
from bond_engine.daycount import DayCountConvention
from bond_engine.models import BondTermSheet
from bond_engine.pricing import price_bond_from_yield, solve_ytm_from_price


@st.composite
def valid_bond_and_yields(draw: st.DrawFn) -> tuple[BondTermSheet, Decimal, Decimal]:
    issue = draw(st.dates(min_value=date(2010, 1, 1), max_value=date(2030, 12, 31)))
    settle_offset = draw(st.integers(min_value=0, max_value=730))
    mat_offset = draw(st.integers(min_value=30, max_value=365 * 12))
    settle = issue + timedelta(days=settle_offset)
    mat = settle + timedelta(days=mat_offset)

    freq = draw(st.sampled_from([0, 1, 2, 4, 12]))
    coupon = (
        Decimal("0")
        if freq == 0
        else Decimal(draw(st.integers(min_value=0, max_value=1500))) / Decimal("10000")
    )
    face = Decimal(draw(st.sampled_from([100, 1000])))
    dc = draw(st.sampled_from(list(DayCountConvention)))

    y_low = Decimal(draw(st.integers(min_value=-200, max_value=1200))) / Decimal("10000")
    y_delta = Decimal(draw(st.integers(min_value=10, max_value=500))) / Decimal("10000")
    y_high = y_low + y_delta

    bond = BondTermSheet(
        bond_id="HYP-1",
        face_value=face,
        coupon_rate=coupon,
        frequency=freq,
        issue_date=issue,
        settlement_date=settle,
        maturity_date=mat,
        day_count=dc,
    )
    return bond, y_low, y_high


@settings(max_examples=60, deadline=None)
@given(data=valid_bond_and_yields())
def test_bond_pricing_invariants_property(
    data: tuple[BondTermSheet, Decimal, Decimal],
) -> None:
    bond, y_low, y_high = data

    res_low = price_bond_from_yield(bond, y_low, round_output=False)
    res_high = price_bond_from_yield(bond, y_high, round_output=False)

    # Invariant 1: dirty = clean + accrued
    assert abs(res_low.dirty_price - (res_low.clean_price + res_low.accrued_interest)) < Decimal("1e-20")

    # Invariant 2: price strictly falls as yield rises
    assert res_low.dirty_price > res_high.dirty_price
    assert res_low.clean_price > res_high.clean_price

    # Invariant 3: price -> ytm -> price round-trips
    solved = solve_ytm_from_price(bond, res_low.clean_price, round_output=False)
    assert abs(solved.yield_to_maturity - y_low) < Decimal("1e-9")
    assert abs(solved.clean_price - res_low.clean_price) < Decimal("1e-9")

    # Invariant 4: deterministic repeatability
    assert res_low == price_bond_from_yield(bond, y_low, round_output=False)

    # Invariant 5: vectorised batch matches single-bond engine
    batch_res = price_bonds_batch([bond], [y_low])
    tol = 1e-7 * float(bond.face_value) / 100.0
    assert abs(batch_res.clean_price[0] - float(res_low.clean_price)) < tol
    assert abs(batch_res.dirty_price[0] - float(res_low.dirty_price)) < tol
    assert abs(batch_res.dv01[0] - float(res_low.dv01)) < tol
