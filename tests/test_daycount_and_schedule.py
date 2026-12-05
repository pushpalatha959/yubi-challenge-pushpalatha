"""Stage 2 tests: all 6 day counts, regular/stub/EOM/leap/zero-coupon/amortizing schedules."""

from datetime import date
from decimal import Decimal

import pytest

from bond_engine.daycount import DayCountConvention, year_fraction
from bond_engine.models import AmortizationItem, BondTermSheet, StubType
from bond_engine.schedule import generate_schedule


def test_all_six_day_counts() -> None:
    d1 = date(2024, 1, 31)
    d2 = date(2024, 3, 31)

    # 30/360 US: Jan 31 -> 30, Mar 31 -> 30 (since d1 >= 30) => 60/360 = 1/6
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_360_US) == Decimal("60") / Decimal("360")
    # 30E/360: Jan 31 -> 30, Mar 31 -> 30 => 60/360
    assert year_fraction(d1, d2, DayCountConvention.THIRTY_E_360) == Decimal("60") / Decimal("360")

    # 30/360 US vs 30E/360 difference when d1=30 (e.g. Feb 29 leap year) and d2=31
    leap_feb = date(2024, 2, 29)
    mar_31 = date(2024, 3, 31)
    # 30/360 US: Feb 29 (last day of Feb) -> d1=30; d2=31 and d1>=30 -> d2=30 => 30 days
    assert year_fraction(leap_feb, mar_31, DayCountConvention.THIRTY_360_US) == Decimal("30") / Decimal("360")
    # 30E/360: d1=29, d2=31 -> d2=30 => 30*(3-2) + (30-29) = 31 days
    assert year_fraction(leap_feb, mar_31, DayCountConvention.THIRTY_E_360) == Decimal("31") / Decimal("360")

    # ACT/360 and ACT/365F over leap year Feb 2024 (60 actual days from Jan 31 to Mar 31)
    assert year_fraction(d1, d2, DayCountConvention.ACT_360) == Decimal("60") / Decimal("360")
    assert year_fraction(d1, d2, DayCountConvention.ACT_365F) == Decimal("60") / Decimal("365")

    # ACT/ACT ISDA spanning leap (2024) and non-leap (2025) years
    s = date(2024, 7, 1)
    e = date(2025, 7, 1)
    # 2024 has 184 days from Jul 1 to Jan 1 (out of 366); 2025 has 181 days (out of 365)
    expected_isda = Decimal(184) / Decimal(366) + Decimal(181) / Decimal(365)
    assert abs(year_fraction(s, e, DayCountConvention.ACT_ACT_ISDA) - expected_isda) < Decimal("1e-25")

    # ACT/ACT ICMA regular semiannual period (182 days) vs 91 accrued days
    icma_full = year_fraction(
        date(2024, 1, 15),
        date(2024, 7, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
        frequency=2,
    )
    assert abs(icma_full - Decimal("0.5")) < Decimal("1e-25")
    icma_half = year_fraction(
        date(2024, 1, 15),
        date(2024, 4, 15),
        DayCountConvention.ACT_ACT_ICMA,
        ref_start=date(2024, 1, 15),
        ref_end=date(2024, 7, 15),
        frequency=2,
    )
    assert icma_half == Decimal(91) / (Decimal(2) * Decimal(182))


def test_icma_requires_reference_dates() -> None:
    with pytest.raises(ValueError, match="ACT/ACT ICMA requires"):
        year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACT_ACT_ICMA)


def test_schedule_regular_eom_and_leap_day() -> None:
    bond = BondTermSheet(
        bond_id="EOM-LEAP",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        issue_date=date(2024, 2, 29),
        settlement_date=date(2024, 2, 29),
        maturity_date=date(2026, 2, 28),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        end_of_month=True,
    )
    sched = generate_schedule(bond)
    assert [p.accrual_end for p in sched] == [
        date(2024, 8, 31),
        date(2025, 2, 28),
        date(2025, 8, 31),
        date(2026, 2, 28),
    ]
    assert all(not p.is_stub for p in sched)
    assert all(p.coupon_amount == Decimal("3") for p in sched)


def test_schedule_short_and_long_stubs() -> None:
    # Short front stub: issue 2024-03-01, maturity 2025-07-15, semiannual
    short_front = BondTermSheet(
        bond_id="SF-1",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        issue_date=date(2024, 3, 1),
        settlement_date=date(2024, 3, 1),
        maturity_date=date(2025, 7, 15),
        stub_type=StubType.SHORT_FRONT,
    )
    sf_sched = generate_schedule(short_front)
    assert [p.accrual_end for p in sf_sched] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 7, 15),
    ]
    assert sf_sched[0].is_stub and sf_sched[0].is_front_stub and not sf_sched[0].is_long_stub

    # Long front stub: merges 2024-07-15 into 2025-01-15
    long_front = short_front.model_copy(update={"stub_type": StubType.LONG_FRONT})
    lf_sched = generate_schedule(long_front)
    assert [p.accrual_end for p in lf_sched] == [date(2025, 1, 15), date(2025, 7, 15)]
    assert lf_sched[0].is_stub and lf_sched[0].is_front_stub and lf_sched[0].is_long_stub

    # Short back stub: issue 2024-01-15, maturity 2025-03-01
    short_back = BondTermSheet(
        bond_id="SB-1",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        issue_date=date(2024, 1, 15),
        settlement_date=date(2024, 1, 15),
        maturity_date=date(2025, 3, 1),
        stub_type=StubType.SHORT_BACK,
    )
    sb_sched = generate_schedule(short_back)
    assert [p.accrual_end for p in sb_sched] == [
        date(2024, 7, 15),
        date(2025, 1, 15),
        date(2025, 3, 1),
    ]
    assert sb_sched[-1].is_stub and not sb_sched[-1].is_front_stub and not sb_sched[-1].is_long_stub

    # Long back stub: merges 2025-01-15 into 2025-03-01
    long_back = short_back.model_copy(update={"stub_type": StubType.LONG_BACK})
    lb_sched = generate_schedule(long_back)
    assert [p.accrual_end for p in lb_sched] == [date(2024, 7, 15), date(2025, 3, 1)]
    assert lb_sched[-1].is_stub and lb_sched[-1].is_long_stub


def test_schedule_zero_coupon_and_amortizing() -> None:
    zero = BondTermSheet(
        bond_id="ZERO-1",
        face_value=Decimal("1000"),
        coupon_rate=Decimal("0"),
        frequency=0,
        issue_date=date(2024, 1, 15),
        settlement_date=date(2024, 6, 15),
        maturity_date=date(2029, 1, 15),
    )
    z_sched = generate_schedule(zero)
    assert len(z_sched) == 1
    assert z_sched[0].coupon_amount == Decimal("0")
    assert z_sched[0].principal_amount == Decimal("1000")

    amort = BondTermSheet(
        bond_id="AMORT-1",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.08"),
        frequency=2,
        issue_date=date(2024, 1, 15),
        settlement_date=date(2024, 1, 15),
        maturity_date=date(2025, 1, 15),
        day_count=DayCountConvention.THIRTY_360_US,
        amortization_schedule=(
            AmortizationItem(payment_date=date(2024, 7, 15), principal_amount=Decimal("40")),
            AmortizationItem(payment_date=date(2025, 1, 15), principal_amount=Decimal("60")),
        ),
    )
    a_sched = generate_schedule(amort)
    assert len(a_sched) == 2
    assert a_sched[0].outstanding_principal == Decimal("100")
    assert a_sched[0].coupon_amount == Decimal("4")
    assert a_sched[0].principal_amount == Decimal("40")
    assert a_sched[1].outstanding_principal == Decimal("60")
    assert a_sched[1].coupon_amount == Decimal("2.4")
    assert a_sched[1].principal_amount == Decimal("60")
