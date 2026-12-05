"""Holiday calendars, business-day conventions, and calendar date arithmetic."""

from __future__ import annotations

import calendar
from datetime import date, timedelta
from enum import Enum
from functools import lru_cache
from typing import Iterable


class BusinessDayConvention(str, Enum):
    """Supported business-day adjustment conventions."""

    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


class HolidayCalendar(str, Enum):
    """Supported built-in holiday calendars."""

    NONE = "NONE"
    WEEKEND_ONLY = "WEEKEND_ONLY"
    US_SIFMA = "US_SIFMA"
    TARGET = "TARGET"
    INDIA_RBI = "INDIA_RBI"


def is_leap_year(year: int) -> bool:
    """Return True if the Gregorian year is a leap year."""
    return calendar.isleap(year)


def days_in_year(year: int) -> int:
    """Return 366 for leap years, 365 otherwise."""
    return 366 if is_leap_year(year) else 365


def last_day_of_month(year: int, month: int) -> int:
    """Return the last calendar day of the given year and month."""
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if date is the last calendar day of its month."""
    return d.day == last_day_of_month(d.year, d.month)


def add_months(d: date, months: int, preserve_eom: bool = False) -> date:
    """Add an integer number of months (positive or negative) to a date.

    If preserve_eom is True and the anchor date is the last day of its month,
    the result is pinned to the last day of the target month.
    """
    total_months = (d.year * 12 + (d.month - 1)) + months
    target_year, zero_month = divmod(total_months, 12)
    target_month = zero_month + 1
    max_day = last_day_of_month(target_year, target_month)
    if preserve_eom and is_end_of_month(d):
        target_day = max_day
    else:
        target_day = min(d.day, max_day)
    return date(target_year, target_month, target_day)


def _easter_sunday(year: int) -> date:
    """Compute Gregorian Easter Sunday using Meeus/Jones/Butcher algorithm."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    el = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * el) // 451
    month = (h + el - 7 * m + 114) // 31
    day = ((h + el - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def _observed_us(d: date) -> date:
    """Shift Saturday holiday to Friday and Sunday holiday to Monday."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """Return the n-th (1-indexed) occurrence of weekday (0=Mon..6=Sun) in month."""
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    """Return the last occurrence of weekday (0=Mon..6=Sun) in month."""
    last = date(year, month, last_day_of_month(year, month))
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


@lru_cache(maxsize=2048)
def _year_holidays(cal: HolidayCalendar, year: int) -> frozenset[date]:
    """Compute holidays algorithmically for any year without lookup tables."""
    if cal in (HolidayCalendar.NONE, HolidayCalendar.WEEKEND_ONLY):
        return frozenset()

    if cal == HolidayCalendar.TARGET:
        easter = _easter_sunday(year)
        return frozenset(
            {
                date(year, 1, 1),
                easter - timedelta(days=2),
                easter + timedelta(days=1),
                date(year, 5, 1),
                date(year, 12, 25),
                date(year, 12, 26),
            }
        )

    if cal == HolidayCalendar.US_SIFMA:
        easter = _easter_sunday(year)
        holidays = {
            _observed_us(date(year, 1, 1)),
            _nth_weekday(year, 1, 0, 3),  # MLK Day
            _nth_weekday(year, 2, 0, 3),  # Presidents' Day
            easter - timedelta(days=2),  # Good Friday
            _last_weekday(year, 5, 0),  # Memorial Day
            _observed_us(date(year, 7, 4)),  # Independence Day
            _nth_weekday(year, 9, 0, 1),  # Labor Day
            _nth_weekday(year, 10, 0, 2),  # Columbus Day
            _observed_us(date(year, 11, 11)),  # Veterans Day
            _nth_weekday(year, 11, 3, 4),  # Thanksgiving
            _observed_us(date(year, 12, 25)),  # Christmas
        }
        if year >= 2021:
            holidays.add(_observed_us(date(year, 6, 19)))  # Juneteenth
        return frozenset(holidays)

    if cal == HolidayCalendar.INDIA_RBI:
        return frozenset(
            {
                date(year, 1, 26),  # Republic Day
                date(year, 5, 1),   # Maharashtra Day
                date(year, 8, 15),  # Independence Day
                date(year, 10, 2),  # Gandhi Jayanti
                date(year, 12, 25), # Christmas
            }
        )

    return frozenset()


def is_business_day(
    d: date,
    cal: HolidayCalendar = HolidayCalendar.WEEKEND_ONLY,
    extra_holidays: Iterable[date] = (),
) -> bool:
    """Return True if date d is a business day under the given calendar."""
    if cal == HolidayCalendar.NONE:
        return d not in set(extra_holidays)
    if d.weekday() >= 5:
        return False
    if d in _year_holidays(cal, d.year):
        return False
    if extra_holidays and d in set(extra_holidays):
        return False
    return True


def adjust_business_day(
    d: date,
    convention: BusinessDayConvention,
    cal: HolidayCalendar = HolidayCalendar.WEEKEND_ONLY,
    extra_holidays: tuple[date, ...] = (),
) -> date:
    """Adjust date d according to the business-day convention and holiday calendar."""
    if convention == BusinessDayConvention.UNADJUSTED:
        return d

    extra_set = frozenset(extra_holidays)

    def _is_bd(cand: date) -> bool:
        return is_business_day(cand, cal, extra_set)

    if _is_bd(d):
        return d

    if convention in (
        BusinessDayConvention.FOLLOWING,
        BusinessDayConvention.MODIFIED_FOLLOWING,
    ):
        cand = d + timedelta(days=1)
        while not _is_bd(cand):
            cand += timedelta(days=1)
        if (
            convention == BusinessDayConvention.MODIFIED_FOLLOWING
            and cand.month != d.month
        ):
            cand = d - timedelta(days=1)
            while not _is_bd(cand):
                cand -= timedelta(days=1)
        return cand

    if convention in (
        BusinessDayConvention.PRECEDING,
        BusinessDayConvention.MODIFIED_PRECEDING,
    ):
        cand = d - timedelta(days=1)
        while not _is_bd(cand):
            cand -= timedelta(days=1)
        if (
            convention == BusinessDayConvention.MODIFIED_PRECEDING
            and cand.month != d.month
        ):
            cand = d + timedelta(days=1)
            while not _is_bd(cand):
                cand += timedelta(days=1)
        return cand

    raise ValueError(f"Unsupported business-day convention: {convention}")
