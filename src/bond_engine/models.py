"""Strict term-sheet, amortization, and market-data validation schemas."""

from __future__ import annotations

import csv
import io
import json
from datetime import date, datetime
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from bond_engine.calendars import BusinessDayConvention, HolidayCalendar
from bond_engine.daycount import DayCountConvention

MONEY_QUANT = Decimal("0.01")
PRICE_QUANT = Decimal("0.00000001")
RATE_QUANT = Decimal("0.00000001")


def round_decimal(value: Decimal, quant: Decimal = MONEY_QUANT) -> Decimal:
    """Round a Decimal deterministically using ROUND_HALF_EVEN."""
    with localcontext() as ctx:
        ctx.prec = 64
        return value.quantize(quant, rounding=ROUND_HALF_EVEN)


def to_decimal(val: Any, field_name: str = "value") -> Decimal:
    """Parse finite Decimal strictly, rejecting NaN, Inf, and booleans."""
    if isinstance(val, bool):
        raise ValueError(f"{field_name} must be a numeric value, not bool")
    try:
        dec = val if isinstance(val, Decimal) else Decimal(str(val).strip())
    except (InvalidOperation, ValueError, TypeError) as exc:
        raise ValueError(f"Invalid decimal for {field_name}: {val!r}") from exc
    if not dec.is_finite():
        raise ValueError(f"{field_name} must be finite, got {val!r}")
    return dec


class StubType(str, Enum):
    """Coupon schedule stub rule."""

    AUTO = "AUTO"
    SHORT_FRONT = "SHORT_FRONT"
    LONG_FRONT = "LONG_FRONT"
    SHORT_BACK = "SHORT_BACK"
    LONG_BACK = "LONG_BACK"


class AmortizationItem(BaseModel):
    """Single principal amortization event."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    payment_date: date
    principal_amount: Decimal

    @field_validator("principal_amount", mode="before")
    @classmethod
    def _validate_principal(cls, v: Any) -> Decimal:
        dec = to_decimal(v, "principal_amount")
        if dec <= Decimal("0"):
            raise ValueError("principal_amount must be strictly positive")
        return dec


class BondTermSheet(BaseModel):
    """Strictly validated fixed-income bond term sheet."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    bond_id: str = Field(default="BOND-1", min_length=1, max_length=128)
    face_value: Decimal = Field(default=Decimal("100"))
    coupon_rate: Decimal = Field(default=Decimal("0.05"))
    frequency: int = Field(default=2)
    issue_date: date
    settlement_date: date
    maturity_date: date
    day_count: DayCountConvention = DayCountConvention.THIRTY_360_US
    business_day_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    holiday_calendar: HolidayCalendar = HolidayCalendar.WEEKEND_ONLY
    extra_holidays: tuple[date, ...] = ()
    end_of_month: bool = True
    stub_type: StubType = StubType.AUTO
    first_coupon_date: date | None = None
    penultimate_coupon_date: date | None = None
    redemption_value: Decimal | None = None
    amortization_schedule: tuple[AmortizationItem, ...] = ()

    @field_validator("bond_id")
    @classmethod
    def _validate_bond_id(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("bond_id must be non-empty")
        return stripped

    @field_validator("face_value", mode="before")
    @classmethod
    def _validate_face_value(cls, v: Any) -> Decimal:
        dec = to_decimal(v, "face_value")
        if dec <= Decimal("0"):
            raise ValueError("face_value must be strictly positive")
        return dec

    @field_validator("coupon_rate", mode="before")
    @classmethod
    def _validate_coupon_rate(cls, v: Any) -> Decimal:
        dec = to_decimal(v, "coupon_rate")
        if dec < Decimal("0") or dec > Decimal("1"):
            raise ValueError("coupon_rate must be in [0, 1] (decimal form, e.g. 0.05 for 5%)")
        return dec

    @field_validator("redemption_value", mode="before")
    @classmethod
    def _validate_redemption(cls, v: Any) -> Decimal | None:
        if v is None or (isinstance(v, str) and not v.strip()):
            return None
        dec = to_decimal(v, "redemption_value")
        if dec <= Decimal("0"):
            raise ValueError("redemption_value must be strictly positive")
        return dec

    @field_validator("frequency")
    @classmethod
    def _validate_frequency(cls, v: int) -> int:
        if v not in (0, 1, 2, 4, 12):
            raise ValueError("frequency must be one of 0 (zero-coupon), 1, 2, 4, 12")
        return v

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> "BondTermSheet":
        if self.issue_date > self.settlement_date:
            raise ValueError(
                f"issue_date ({self.issue_date}) cannot be after settlement_date ({self.settlement_date})"
            )
        if self.settlement_date >= self.maturity_date:
            raise ValueError(
                f"settlement_date ({self.settlement_date}) must precede maturity_date ({self.maturity_date})"
            )
        if self.frequency == 0 and self.coupon_rate != Decimal("0"):
            raise ValueError("Zero-coupon bond (frequency=0) must have coupon_rate=0")
        if self.first_coupon_date is not None:
            if not (self.issue_date < self.first_coupon_date <= self.maturity_date):
                raise ValueError(
                    "first_coupon_date must satisfy issue_date < first_coupon_date <= maturity_date"
                )
        if self.penultimate_coupon_date is not None:
            if not (self.issue_date <= self.penultimate_coupon_date < self.maturity_date):
                raise ValueError(
                    "penultimate_coupon_date must satisfy issue_date <= penultimate_coupon_date < maturity_date"
                )
        if (
            self.first_coupon_date is not None
            and self.penultimate_coupon_date is not None
            and self.first_coupon_date > self.penultimate_coupon_date
        ):
            raise ValueError("first_coupon_date cannot exceed penultimate_coupon_date")

        target_redemption = self.effective_redemption_value
        if self.amortization_schedule:
            prev_date = self.issue_date
            total_amort = Decimal("0")
            for item in self.amortization_schedule:
                if item.payment_date <= prev_date:
                    raise ValueError(
                        "amortization_schedule dates must be strictly increasing and after issue_date"
                    )
                if item.payment_date > self.maturity_date:
                    raise ValueError(
                        "amortization_schedule payment_date cannot exceed maturity_date"
                    )
                prev_date = item.payment_date
                total_amort += item.principal_amount
            if total_amort != target_redemption:
                raise ValueError(
                    f"Sum of amortization payments ({total_amort}) must equal "
                    f"redemption/face value ({target_redemption})"
                )
        return self

    @property
    def effective_redemption_value(self) -> Decimal:
        """Return explicit redemption value or default to face_value."""
        return self.redemption_value if self.redemption_value is not None else self.face_value


class ZeroCurveQuote(BaseModel):
    """Market quote used to bootstrap or construct a zero curve."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tenor_years: Decimal
    rate: Decimal
    instrument_type: str = Field(default="par_bond")  # "deposit" | "par_bond" | "zero"
    frequency: int = Field(default=2)
    quote_timestamp: datetime

    @field_validator("tenor_years", mode="before")
    @classmethod
    def _val_tenor(cls, v: Any) -> Decimal:
        dec = to_decimal(v, "tenor_years")
        if dec <= Decimal("0") or dec > Decimal("100"):
            raise ValueError("tenor_years must be in (0, 100]")
        return dec

    @field_validator("rate", mode="before")
    @classmethod
    def _val_rate(cls, v: Any) -> Decimal:
        dec = to_decimal(v, "rate")
        if dec < Decimal("-0.25") or dec > Decimal("1.0"):
            raise ValueError("rate must be in [-0.25, 1.0]")
        return dec

    @field_validator("instrument_type")
    @classmethod
    def _val_inst(cls, v: str) -> str:
        norm = v.strip().lower()
        if norm not in ("deposit", "par_bond", "zero"):
            raise ValueError("instrument_type must be 'deposit', 'par_bond', or 'zero'")
        return norm

    @field_validator("frequency")
    @classmethod
    def _val_freq(cls, v: int) -> int:
        if v not in (1, 2, 4, 12):
            raise ValueError("quote frequency must be 1, 2, 4, or 12")
        return v


def parse_bond_json(raw: str | dict[str, Any]) -> BondTermSheet:
    """Parse and strictly validate a single BondTermSheet from JSON text or dict."""
    data = json.loads(raw) if isinstance(raw, str) else raw
    return BondTermSheet.model_validate(data)


def _parse_amortization_cell(cell: str) -> list[dict[str, str]]:
    text = cell.strip()
    if not text:
        return []
    if text.startswith("["):
        return json.loads(text)
    items: list[dict[str, str]] = []
    for part in text.split(";"):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Invalid amortization item {part!r}; expected YYYY-MM-DD:amount")
        d_str, amt_str = part.split(":", 1)
        items.append({"payment_date": d_str.strip(), "principal_amount": amt_str.strip()})
    return items


def _parse_csv_rows(
    csv_text: str, *, allow_yield_column: bool
) -> list[tuple[BondTermSheet, Decimal | None]]:
    """Shared strict CSV parser for bond term sheets with optional yield_to_maturity column."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if reader.fieldnames is None:
        raise ValueError("CSV input is empty or missing header row")

    required_cols = {"issue_date", "settlement_date", "maturity_date"}
    missing = required_cols - set(reader.fieldnames)
    if missing:
        raise ValueError(f"CSV missing required columns: {sorted(missing)}")

    results: list[tuple[BondTermSheet, Decimal | None]] = []
    for idx, row in enumerate(reader, start=1):
        payload: dict[str, Any] = {}
        ytm_val: Decimal | None = None
        for k, v in row.items():
            if k is None:
                raise ValueError(f"Row {idx}: unexpected extra column")
            key = k.strip()
            val = (v or "").strip()
            if allow_yield_column and key == "yield_to_maturity":
                if val:
                    ytm_val = to_decimal(val, "yield_to_maturity")
            elif key == "extra_holidays":
                payload[key] = [x.strip() for x in val.split(";") if x.strip()] if val else []
            elif key == "amortization_schedule":
                payload[key] = _parse_amortization_cell(val)
            elif key == "end_of_month":
                if val:
                    lowered = val.lower()
                    if lowered not in ("true", "false", "1", "0"):
                        raise ValueError(f"Row {idx}: invalid boolean for end_of_month: {val!r}")
                    payload[key] = lowered in ("true", "1")
            elif key in ("first_coupon_date", "penultimate_coupon_date", "redemption_value"):
                if val:
                    payload[key] = val
            elif val != "":
                payload[key] = val
        try:
            results.append((BondTermSheet.model_validate(payload), ytm_val))
        except Exception as exc:
            raise ValueError(f"CSV row {idx} validation error: {exc}") from exc

    if not results:
        raise ValueError("CSV contains no bond rows")
    return results


def parse_bonds_csv(csv_text: str) -> list[BondTermSheet]:
    """Parse and strictly validate one or more BondTermSheets from CSV text."""
    return [bond for bond, _ in _parse_csv_rows(csv_text, allow_yield_column=False)]


def parse_bonds_with_yields_csv(csv_text: str) -> list[tuple[BondTermSheet, Decimal | None]]:
    """Parse BondTermSheets alongside optional yield_to_maturity column from evaluation CSV."""
    return _parse_csv_rows(csv_text, allow_yield_column=True)
