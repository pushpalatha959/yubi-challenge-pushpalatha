"""Day-count fraction conventions with high-precision Decimal arithmetic."""

from __future__ import annotations

from datetime import date
from decimal import Decimal, localcontext
from enum import Enum

from bond_engine.calendars import add_months, days_in_year, is_leap_year

DECIMAL_PRECISION = 28


class DayCountConvention(str, Enum):
    """Supported day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


def _is_last_day_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == (29 if is_leap_year(d.year) else 28)


def day_count_days(
    start: date,
    end: date,
    convention: DayCountConvention,
) -> int:
    """Return the numerator day count between start (inclusive) and end (exclusive)."""
    if end < start:
        raise ValueError(f"end date {end} precedes start date {start}")
    if end == start:
        return 0

    if convention == DayCountConvention.THIRTY_360_US:
        d1, m1, y1 = start.day, start.month, start.year
        d2, m2, y2 = end.day, end.month, end.year
        if _is_last_day_of_feb(start) and _is_last_day_of_feb(end):
            d2 = 30
        if _is_last_day_of_feb(start):
            d1 = 30
        if d2 == 31 and d1 >= 30:
            d2 = 30
        if d1 == 31:
            d1 = 30
        return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2 - d1)

    if convention == DayCountConvention.THIRTY_E_360:
        d1 = 30 if start.day == 31 else start.day
        d2 = 30 if end.day == 31 else end.day
        return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)

    return (end - start).days


def year_fraction(
    start: date,
    end: date,
    convention: DayCountConvention,
    *,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
    is_front_stub: bool = False,
) -> Decimal:
    """Compute exact year fraction between start and end as a high-precision Decimal.

    For ACT/ACT ICMA, ``ref_start``, ``ref_end``, and ``frequency`` are required.
    """
    if end < start:
        raise ValueError(f"end date {end} precedes start date {start}")
    if end == start:
        return Decimal("0")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION

        if convention in (
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
        ):
            days = day_count_days(start, end, convention)
            return Decimal(days) / Decimal(360)

        if convention == DayCountConvention.ACT_360:
            return Decimal((end - start).days) / Decimal(360)

        if convention == DayCountConvention.ACT_365F:
            return Decimal((end - start).days) / Decimal(365)

        if convention == DayCountConvention.ACT_ACT_ISDA:
            if start.year == end.year:
                return Decimal((end - start).days) / Decimal(days_in_year(start.year))

            total = Decimal(0)
            first_jan = date(start.year + 1, 1, 1)
            total += Decimal((first_jan - start).days) / Decimal(days_in_year(start.year))
            full_years = end.year - start.year - 1
            if full_years > 0:
                total += Decimal(full_years)
            last_jan = date(end.year, 1, 1)
            total += Decimal((end - last_jan).days) / Decimal(days_in_year(end.year))
            return total

        if convention == DayCountConvention.ACT_ACT_ICMA:
            if ref_start is None or ref_end is None or frequency is None:
                raise ValueError(
                    "ACT/ACT ICMA requires ref_start, ref_end, and frequency"
                )
            if frequency <= 0 or 12 % frequency != 0:
                raise ValueError(f"Unsupported coupon frequency for ICMA: {frequency}")
            months_per_period = 12 // frequency
            freq_dec = Decimal(frequency)

            # Fast path: sub-period inside a single notional period
            notional_from_start = add_months(ref_start, months_per_period, preserve_eom=True)
            if ref_end <= notional_from_start and start >= ref_start and end <= ref_end:
                # Regular or short stub: use notional period if stub, else ref_end - ref_start
                if ref_end == notional_from_start:
                    denom_days = (ref_end - ref_start).days
                elif is_front_stub:
                    notional_start = add_months(ref_end, -months_per_period, preserve_eom=True)
                    denom_days = (ref_end - notional_start).days
                else:
                    denom_days = (notional_from_start - ref_start).days
                return Decimal((end - start).days) / (freq_dec * Decimal(denom_days))

            # Long stub or multi-period span under ICMA Rule 251:
            # Walk notional periods anchored from ref_end (for front stub) or ref_start.
            total = Decimal(0)
            if is_front_stub:
                # Build notional periods backwards from ref_end
                boundaries: list[tuple[date, date]] = []
                cur_end = ref_end
                while cur_end > start:
                    cur_start = add_months(cur_end, -months_per_period, preserve_eom=True)
                    boundaries.append((cur_start, cur_end))
                    cur_end = cur_start
                for b_start, b_end in boundaries:
                    seg_start = max(start, b_start)
                    seg_end = min(end, b_end)
                    if seg_end > seg_start:
                        denom_days = (b_end - b_start).days
                        total += Decimal((seg_end - seg_start).days) / (
                            freq_dec * Decimal(denom_days)
                        )
            else:
                cur_start = ref_start
                while cur_start < end:
                    cur_end = add_months(cur_start, months_per_period, preserve_eom=True)
                    seg_start = max(start, cur_start)
                    seg_end = min(end, cur_end)
                    if seg_end > seg_start:
                        denom_days = (cur_end - cur_start).days
                        total += Decimal((seg_end - seg_start).days) / (
                            freq_dec * Decimal(denom_days)
                        )
                    cur_start = cur_end
            return total

    raise ValueError(f"Unsupported day count convention: {convention}")
