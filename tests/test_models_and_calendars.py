"""Stage 1 tests: term-sheet validation, JSON/CSV parsing, calendars, business-day rules."""

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from bond_engine.calendars import (
    BusinessDayConvention,
    HolidayCalendar,
    add_months,
    adjust_business_day,
    is_business_day,
    is_leap_year,
)
from bond_engine.daycount import DayCountConvention
from bond_engine.models import BondTermSheet, parse_bond_json, parse_bonds_csv


def test_leap_year_and_add_months_eom() -> None:
    assert is_leap_year(2024)
    assert not is_leap_year(2100)
    assert is_leap_year(2000)

    # EOM preservation across Feb 28/29 and 30/31-day months
    assert add_months(date(2024, 2, 29), 6, preserve_eom=True) == date(2024, 8, 31)
    assert add_months(date(2024, 8, 31), 6, preserve_eom=True) == date(2025, 2, 28)
    assert add_months(date(2024, 2, 29), 6, preserve_eom=False) == date(2024, 8, 29)


def test_business_day_conventions_and_calendars() -> None:
    # 2026-10-31 is a Saturday; Following moves to Nov 2 (next month),
    # Modified Following moves back to Oct 30 (Friday).
    sat_eom = date(2026, 10, 31)
    assert adjust_business_day(sat_eom, BusinessDayConvention.FOLLOWING) == date(2026, 11, 2)
    assert adjust_business_day(sat_eom, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2026, 10, 30)

    # 2026-11-01 is a Sunday; Preceding moves to Oct 30 (prev month),
    # Modified Preceding moves forward to Nov 2.
    sun_bom = date(2026, 11, 1)
    assert adjust_business_day(sun_bom, BusinessDayConvention.PRECEDING) == date(2026, 10, 30)
    assert adjust_business_day(sun_bom, BusinessDayConvention.MODIFIED_PRECEDING) == date(2026, 11, 2)

    # US SIFMA July 4 observed (2026-07-04 is Saturday -> Friday 2026-07-03)
    assert not is_business_day(date(2026, 7, 3), HolidayCalendar.US_SIFMA)
    assert adjust_business_day(
        date(2026, 7, 3), BusinessDayConvention.FOLLOWING, HolidayCalendar.US_SIFMA
    ) == date(2026, 7, 6)

    # TARGET Easter (2024: Easter Sunday Mar 31 -> Good Friday Mar 29, Easter Mon Apr 1)
    assert not is_business_day(date(2024, 3, 29), HolidayCalendar.TARGET)
    assert not is_business_day(date(2024, 4, 1), HolidayCalendar.TARGET)

    # Custom extra holiday
    custom = (date(2026, 6, 10),)
    assert not is_business_day(date(2026, 6, 10), HolidayCalendar.WEEKEND_ONLY, custom)


def test_term_sheet_json_and_csv_parsing() -> None:
    json_str = """
    {
      "bond_id": "UST-2026",
      "face_value": "1000",
      "coupon_rate": "0.0575",
      "frequency": 2,
      "issue_date": "2007-11-15",
      "settlement_date": "2008-02-15",
      "maturity_date": "2017-11-15",
      "day_count": "30/360 US"
    }
    """
    bond = parse_bond_json(json_str)
    assert bond.face_value == Decimal("1000")
    assert bond.coupon_rate == Decimal("0.0575")
    assert bond.day_count == DayCountConvention.THIRTY_360_US

    csv_str = (
        "bond_id,face_value,coupon_rate,frequency,issue_date,settlement_date,maturity_date,day_count,amortization_schedule\n"
        "AMORT-1,100,0.06,2,2024-01-15,2024-01-15,2026-01-15,ACT/365F,2025-01-15:40;2026-01-15:60\n"
    )
    bonds = parse_bonds_csv(csv_str)
    assert len(bonds) == 1
    assert bonds[0].amortization_schedule[0].principal_amount == Decimal("40")
    assert bonds[0].amortization_schedule[1].principal_amount == Decimal("60")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"face_value": 0},
        {"face_value": -100},
        {"face_value": "NaN"},
        {"face_value": True},
        {"coupon_rate": -0.01},
        {"coupon_rate": 1.5},
        {"frequency": 3},
        {"frequency": 0, "coupon_rate": "0.05"},
        {"issue_date": date(2025, 1, 2), "settlement_date": date(2025, 1, 1)},
        {"settlement_date": date(2026, 1, 1), "maturity_date": date(2026, 1, 1)},
        {
            "amortization_schedule": [
                {"payment_date": "2025-01-15", "principal_amount": "50"},
                {"payment_date": "2026-01-15", "principal_amount": "40"},
            ]
        },
    ],
)
def test_term_sheet_validation_rejects_bad_inputs(kwargs: dict) -> None:
    base = {
        "bond_id": "BAD-1",
        "face_value": "100",
        "coupon_rate": "0.05",
        "frequency": 2,
        "issue_date": date(2024, 1, 15),
        "settlement_date": date(2024, 6, 15),
        "maturity_date": date(2026, 1, 15),
    }
    base.update(kwargs)
    with pytest.raises(ValidationError):
        BondTermSheet.model_validate(base)
