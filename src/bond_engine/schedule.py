"""Cash-flow schedule generation supporting stubs, EOM, leap years, zero-coupon, and amortizing bonds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bond_engine.calendars import (
    add_months,
    adjust_business_day,
    is_end_of_month,
)
from bond_engine.daycount import DECIMAL_PRECISION, DayCountConvention, year_fraction
from bond_engine.models import BondTermSheet, StubType


@dataclass(frozen=True)
class CashFlowPeriod:
    """Single accrual and payment period in a bond schedule."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    outstanding_principal: Decimal
    year_fraction: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_cashflow: Decimal
    is_stub: bool = False
    is_front_stub: bool = False
    is_long_stub: bool = False
    ref_start: date | None = None
    ref_end: date | None = None


def _generate_unadjusted_boundaries(bond: BondTermSheet) -> tuple[list[date], bool, bool]:
    """Generate unadjusted coupon boundary dates [d_0, d_1, ..., d_n] from issue to maturity.

    Returns (dates, has_front_stub, has_back_stub).
    """
    if bond.frequency == 0:
        return [bond.issue_date, bond.maturity_date], False, False

    step_months = 12 // bond.frequency
    stub = bond.stub_type

    # Explicit penultimate or back stub -> build forward from issue_date (or first_coupon_date)
    if stub in (StubType.SHORT_BACK, StubType.LONG_BACK) or (
        bond.penultimate_coupon_date is not None and bond.first_coupon_date is None
    ):
        anchor = bond.first_coupon_date or bond.issue_date
        preserve_eom = bond.end_of_month and is_end_of_month(anchor)
        dates: list[date] = [bond.issue_date]
        if bond.first_coupon_date is not None and bond.first_coupon_date != bond.issue_date:
            dates.append(bond.first_coupon_date)
        end_limit = bond.penultimate_coupon_date or bond.maturity_date
        k = 1
        while True:
            nxt = add_months(anchor, k * step_months, preserve_eom=preserve_eom)
            if nxt >= end_limit:
                break
            dates.append(nxt)
            k += 1
        if bond.penultimate_coupon_date is not None:
            if dates[-1] != bond.penultimate_coupon_date:
                dates.append(bond.penultimate_coupon_date)
        elif stub == StubType.LONG_BACK and len(dates) >= 2 and dates[-1] < bond.maturity_date:
            # Merge last regular boundary into maturity to create a long back stub
            # only if maturity does not fall exactly on the next regular step.
            exact_next = add_months(anchor, k * step_months, preserve_eom=preserve_eom)
            if exact_next != bond.maturity_date:
                dates.pop()
        if dates[-1] != bond.maturity_date:
            dates.append(bond.maturity_date)

        has_front = bond.first_coupon_date is not None and (
            add_months(bond.first_coupon_date, -step_months, preserve_eom=preserve_eom) != bond.issue_date
        )
        last_len_check = add_months(dates[-2], step_months, preserve_eom=preserve_eom)
        has_back = last_len_check != bond.maturity_date
        return dates, has_front, has_back

    # Backward generation from maturity_date (or penultimate_coupon_date)
    anchor_end = bond.penultimate_coupon_date or bond.maturity_date
    preserve_eom = bond.end_of_month and is_end_of_month(anchor_end)

    tail: list[date] = []
    if bond.penultimate_coupon_date is not None:
        tail.append(bond.maturity_date)

    lower_limit = bond.first_coupon_date or bond.issue_date
    rev_dates: list[date] = [anchor_end]
    k = 1
    while True:
        prev = add_months(anchor_end, -k * step_months, preserve_eom=preserve_eom)
        if prev <= lower_limit:
            break
        rev_dates.append(prev)
        k += 1

    # Check if exact alignment to lower_limit
    exact_prev = add_months(anchor_end, -k * step_months, preserve_eom=preserve_eom)
    if bond.first_coupon_date is not None:
        if rev_dates[-1] != bond.first_coupon_date:
            rev_dates.append(bond.first_coupon_date)
        if rev_dates[-1] != bond.issue_date:
            rev_dates.append(bond.issue_date)
        dates = list(reversed(rev_dates)) + tail
        first_regular_prev = add_months(dates[1], -step_months, preserve_eom=preserve_eom)
        has_front = first_regular_prev != bond.issue_date
        has_back = bond.penultimate_coupon_date is not None and (
            add_months(bond.penultimate_coupon_date, step_months, preserve_eom=preserve_eom) != bond.maturity_date
        )
        return dates, has_front, has_back

    if exact_prev == bond.issue_date:
        rev_dates.append(bond.issue_date)
        dates = list(reversed(rev_dates)) + tail
        return dates, False, False

    # Stub at front
    if stub == StubType.LONG_FRONT and len(rev_dates) >= 2:
        # Drop the nearest boundary after issue_date to create a long front stub
        rev_dates.pop()
    rev_dates.append(bond.issue_date)
    dates = list(reversed(rev_dates)) + tail
    return dates, True, False


def generate_schedule(bond: BondTermSheet) -> list[CashFlowPeriod]:
    """Generate the full deterministic cash-flow schedule from issue to maturity."""
    boundaries, has_front_stub, has_back_stub = _generate_unadjusted_boundaries(bond)
    step_months = (12 // bond.frequency) if bond.frequency > 0 else 0

    # Map amortization payments by date; insert off-cycle dates if any fall between boundaries
    amort_map: dict[date, Decimal] = {}
    if bond.amortization_schedule:
        for item in bond.amortization_schedule:
            amort_map[item.payment_date] = amort_map.get(item.payment_date, Decimal("0")) + item.principal_amount
        merged = sorted(set(boundaries) | set(amort_map.keys()))
    else:
        merged = boundaries
        amort_map[bond.maturity_date] = bond.effective_redemption_value

    periods: list[CashFlowPeriod] = []
    outstanding = bond.face_value

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        for idx in range(len(merged) - 1):
            start = merged[idx]
            end = merged[idx + 1]

            is_first = idx == 0
            is_last = idx == len(merged) - 2
            is_front = is_first and has_front_stub
            is_back = is_last and has_back_stub
            is_stub = is_front or is_back

            is_long = False
            if bond.frequency > 0 and is_stub:
                if is_front:
                    reg_start = add_months(
                        end, -step_months, preserve_eom=bond.end_of_month and is_end_of_month(end)
                    )
                    is_long = start < reg_start
                else:
                    reg_end = add_months(
                        start, step_months, preserve_eom=bond.end_of_month and is_end_of_month(start)
                    )
                    is_long = end > reg_end

            # Enclosing coupon boundary for ICMA reference period
            enc_start = max(b for b in boundaries if b <= start)
            enc_end = min(b for b in boundaries if b >= end)

            if bond.day_count == DayCountConvention.ACT_ACT_ICMA:
                freq_for_dc = bond.frequency if bond.frequency > 0 else 1
                yf = year_fraction(
                    start,
                    end,
                    bond.day_count,
                    ref_start=enc_start,
                    ref_end=enc_end,
                    frequency=freq_for_dc,
                    is_front_stub=is_front,
                )
            else:
                yf = year_fraction(start, end, bond.day_count)

            # Coupon amount on outstanding principal at period start
            if bond.frequency == 0 or bond.coupon_rate == Decimal("0"):
                coupon_amt = Decimal("0")
            elif (
                bond.day_count == DayCountConvention.ACT_ACT_ICMA
                and not is_stub
                and not bond.amortization_schedule
            ):
                # Regular ICMA coupon is exact face * coupon_rate / frequency
                coupon_amt = outstanding * bond.coupon_rate / Decimal(bond.frequency)
            else:
                coupon_amt = outstanding * bond.coupon_rate * yf

            principal_amt = amort_map.get(end, Decimal("0"))
            total_cf = coupon_amt + principal_amt

            pay_date = adjust_business_day(
                end,
                bond.business_day_convention,
                bond.holiday_calendar,
                bond.extra_holidays,
            )

            periods.append(
                CashFlowPeriod(
                    period_index=idx + 1,
                    accrual_start=start,
                    accrual_end=end,
                    payment_date=pay_date,
                    outstanding_principal=outstanding,
                    year_fraction=yf,
                    coupon_amount=coupon_amt,
                    principal_amount=principal_amt,
                    total_cashflow=total_cf,
                    is_stub=is_stub,
                    is_front_stub=is_front,
                    is_long_stub=is_long,
                    ref_start=enc_start,
                    ref_end=enc_end,
                )
            )
            outstanding -= principal_amt
            if outstanding < Decimal("0"):
                outstanding = Decimal("0")

    return periods
