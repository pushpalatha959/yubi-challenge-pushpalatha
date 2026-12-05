"""Single-bond Decimal pricing, accrued interest, YTM solver, and analytical risk metrics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from bond_engine.daycount import DECIMAL_PRECISION, DayCountConvention, year_fraction
from bond_engine.models import MONEY_QUANT, PRICE_QUANT, RATE_QUANT, BondTermSheet, round_decimal
from bond_engine.schedule import CashFlowPeriod, generate_schedule


class SolverConvergenceError(RuntimeError):
    """Raised when the YTM or spread solver cannot converge to a valid root."""


@dataclass(frozen=True)
class PricedCashFlow:
    """Remaining cash flow with discounting details."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    outstanding_principal: Decimal
    coupon_amount: Decimal
    principal_amount: Decimal
    total_cashflow: Decimal
    periods_from_settlement: Decimal
    years_from_settlement: Decimal
    discount_factor: Decimal
    present_value: Decimal


@dataclass(frozen=True)
class BondPricingResult:
    """Deterministic pricing and risk output for a single bond."""

    bond_id: str
    settlement_date: date
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    yield_to_maturity: Decimal
    macaulay_duration: Decimal
    modified_duration: Decimal
    convexity: Decimal
    dv01: Decimal
    cash_flows: tuple[PricedCashFlow, ...]


def _remaining_periods(
    bond: BondTermSheet,
    schedule: list[CashFlowPeriod],
) -> tuple[list[CashFlowPeriod], Decimal]:
    """Return remaining cash flows after settlement_date and exact accrued interest."""
    settle = bond.settlement_date
    remaining = [p for p in schedule if p.accrual_end > settle]
    if not remaining:
        raise ValueError(f"No cash flows remain after settlement_date {settle}")

    current = remaining[0]
    if (
        bond.frequency == 0
        or bond.coupon_rate == Decimal("0")
        or settle <= current.accrual_start
    ):
        return remaining, Decimal("0")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        if bond.day_count == DayCountConvention.ACT_ACT_ICMA:
            accrued_yf = year_fraction(
                current.accrual_start,
                settle,
                bond.day_count,
                ref_start=current.ref_start,
                ref_end=current.ref_end,
                frequency=bond.frequency,
                is_front_stub=current.is_front_stub,
            )
        else:
            accrued_yf = year_fraction(current.accrual_start, settle, bond.day_count)
        accrued = current.outstanding_principal * bond.coupon_rate * accrued_yf

    return remaining, accrued


def _period_exponents(
    bond: BondTermSheet,
    remaining: list[CashFlowPeriod],
) -> tuple[list[Decimal], int]:
    """Compute compounding period exponents n_k and compounding frequency f."""
    comp_freq = bond.frequency if bond.frequency > 0 else 2
    settle = bond.settlement_date
    exponents: list[Decimal] = []

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        freq_dec = Decimal(comp_freq)
        first = remaining[0]

        if bond.frequency == 0:
            # Zero-coupon bond: use exact year fraction * comp_freq
            if bond.day_count == DayCountConvention.ACT_ACT_ICMA:
                t_years = year_fraction(
                    settle,
                    first.accrual_end,
                    bond.day_count,
                    ref_start=first.ref_start,
                    ref_end=first.ref_end,
                    frequency=comp_freq,
                    is_front_stub=True,
                )
            else:
                t_years = year_fraction(settle, first.accrual_end, bond.day_count)
            exponents.append(t_years * freq_dec)
            for p in remaining[1:]:
                if bond.day_count == DayCountConvention.ACT_ACT_ICMA:
                    t_k = year_fraction(
                        settle,
                        p.accrual_end,
                        bond.day_count,
                        ref_start=p.ref_start,
                        ref_end=p.ref_end,
                        frequency=comp_freq,
                        is_front_stub=True,
                    )
                else:
                    t_k = year_fraction(settle, p.accrual_end, bond.day_count)
                exponents.append(t_k * freq_dec)
            return exponents, comp_freq

        # Compute tau_0 = remaining fraction of the current period in compounding periods
        if settle <= first.accrual_start:
            if first.is_stub or bond.amortization_schedule:
                tau_0 = first.year_fraction * freq_dec
            else:
                tau_0 = Decimal("1")
        else:
            if bond.day_count == DayCountConvention.ACT_ACT_ICMA:
                rem_yf = year_fraction(
                    settle,
                    first.accrual_end,
                    bond.day_count,
                    ref_start=first.ref_start,
                    ref_end=first.ref_end,
                    frequency=bond.frequency,
                    is_front_stub=first.is_front_stub,
                )
                tau_0 = rem_yf * freq_dec
            else:
                rem_yf = year_fraction(settle, first.accrual_end, bond.day_count)
                if first.year_fraction > Decimal("0"):
                    period_weight = (
                        first.year_fraction * freq_dec
                        if (first.is_stub or bond.amortization_schedule)
                        else Decimal("1")
                    )
                    tau_0 = (rem_yf / first.year_fraction) * period_weight
                else:
                    tau_0 = Decimal("0")

        exponents.append(tau_0)
        cum = tau_0
        for p in remaining[1:]:
            if p.is_stub or bond.amortization_schedule:
                step = p.year_fraction * freq_dec
            else:
                step = Decimal("1")
            cum += step
            exponents.append(cum)

    return exponents, comp_freq


def _evaluate_at_yield(
    remaining: list[CashFlowPeriod],
    exponents: list[Decimal],
    comp_freq: int,
    ytm: Decimal,
) -> tuple[Decimal, Decimal, Decimal, Decimal, list[tuple[Decimal, Decimal, Decimal]]]:
    """Evaluate dirty price, Mac duration, Mod duration, convexity, and cash-flow PVs."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        freq_dec = Decimal(comp_freq)
        one_plus_r = Decimal("1") + ytm / freq_dec
        if one_plus_r <= Decimal("0"):
            raise ValueError(f"Yield {ytm} implies non-positive compounding factor {one_plus_r}")

        dirty = Decimal("0")
        weighted_t = Decimal("0")
        conv_sum = Decimal("0")
        cf_details: list[tuple[Decimal, Decimal, Decimal]] = []

        for period, n_k in zip(remaining, exponents):
            t_k = n_k / freq_dec
            df_k = one_plus_r ** (-n_k)
            pv_k = period.total_cashflow * df_k
            dirty += pv_k
            weighted_t += t_k * pv_k
            conv_sum += t_k * (t_k + Decimal("1") / freq_dec) * pv_k
            cf_details.append((t_k, df_k, pv_k))

        if dirty <= Decimal("0"):
            return dirty, Decimal("0"), Decimal("0"), Decimal("0"), cf_details

        mac_dur = weighted_t / dirty
        mod_dur = mac_dur / one_plus_r
        convexity = conv_sum / (dirty * one_plus_r * one_plus_r)
        return dirty, mac_dur, mod_dur, convexity, cf_details


def price_bond_from_yield(
    bond: BondTermSheet,
    ytm: Decimal,
    *,
    round_output: bool = True,
) -> BondPricingResult:
    """Price a bond deterministically given a yield-to-maturity."""
    schedule = generate_schedule(bond)
    remaining, accrued = _remaining_periods(bond, schedule)
    exponents, comp_freq = _period_exponents(bond, remaining)
    dirty, mac_dur, mod_dur, convexity, cf_details = _evaluate_at_yield(
        remaining, exponents, comp_freq, ytm
    )
    clean = dirty - accrued
    dv01 = dirty * mod_dur * Decimal("0.0001")

    priced_cfs = tuple(
        PricedCashFlow(
            period_index=p.period_index,
            accrual_start=p.accrual_start,
            accrual_end=p.accrual_end,
            payment_date=p.payment_date,
            outstanding_principal=round_decimal(p.outstanding_principal, MONEY_QUANT)
            if round_output
            else p.outstanding_principal,
            coupon_amount=round_decimal(p.coupon_amount, MONEY_QUANT)
            if round_output
            else p.coupon_amount,
            principal_amount=round_decimal(p.principal_amount, MONEY_QUANT)
            if round_output
            else p.principal_amount,
            total_cashflow=round_decimal(p.total_cashflow, MONEY_QUANT)
            if round_output
            else p.total_cashflow,
            periods_from_settlement=round_decimal(n_k, PRICE_QUANT) if round_output else n_k,
            years_from_settlement=round_decimal(t_k, PRICE_QUANT) if round_output else t_k,
            discount_factor=round_decimal(df_k, PRICE_QUANT) if round_output else df_k,
            present_value=round_decimal(pv_k, PRICE_QUANT) if round_output else pv_k,
        )
        for p, n_k, (t_k, df_k, pv_k) in zip(remaining, exponents, cf_details)
    )

    if round_output:
        return BondPricingResult(
            bond_id=bond.bond_id,
            settlement_date=bond.settlement_date,
            clean_price=round_decimal(clean, PRICE_QUANT),
            dirty_price=round_decimal(dirty, PRICE_QUANT),
            accrued_interest=round_decimal(accrued, PRICE_QUANT),
            yield_to_maturity=round_decimal(ytm, RATE_QUANT),
            macaulay_duration=round_decimal(mac_dur, PRICE_QUANT),
            modified_duration=round_decimal(mod_dur, PRICE_QUANT),
            convexity=round_decimal(convexity, PRICE_QUANT),
            dv01=round_decimal(dv01, PRICE_QUANT),
            cash_flows=priced_cfs,
        )

    return BondPricingResult(
        bond_id=bond.bond_id,
        settlement_date=bond.settlement_date,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        yield_to_maturity=ytm,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
        cash_flows=priced_cfs,
    )


def solve_ytm_from_price(
    bond: BondTermSheet,
    clean_price: Decimal,
    *,
    is_dirty: bool = False,
    max_iterations: int = 100,
    tol: Decimal = Decimal("1e-12"),
    round_output: bool = True,
) -> BondPricingResult:
    """Solve YTM from clean (or dirty) price using safeguarded Newton-Raphson with bisection fallback."""
    if not clean_price.is_finite():
        raise ValueError("Target price must be finite")

    schedule = generate_schedule(bond)
    remaining, accrued = _remaining_periods(bond, schedule)
    exponents, comp_freq = _period_exponents(bond, remaining)

    target_dirty = clean_price if is_dirty else clean_price + accrued
    if target_dirty <= Decimal("0"):
        raise SolverConvergenceError(
            f"Target dirty price ({target_dirty}) must be strictly positive"
        )

    total_undiscounted = sum(p.total_cashflow for p in remaining)
    if total_undiscounted <= Decimal("0"):
        raise SolverConvergenceError("Bond has no positive cash flows")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        freq_dec = Decimal(comp_freq)
        min_yield = -freq_dec + Decimal("0.0001")

        # Initial guess using simple yield approximation
        total_years = exponents[-1] / freq_dec
        approx_coupon = bond.coupon_rate * bond.face_value
        redemption = bond.effective_redemption_value
        guess = (approx_coupon + (redemption - target_dirty) / max(total_years, Decimal("0.25"))) / (
            (redemption + target_dirty) / Decimal("2")
        )
        y = max(min_yield + Decimal("0.001"), min(guess, Decimal("5.0")))

        def _f_and_df(rate: Decimal) -> tuple[Decimal, Decimal]:
            dirty, _, mod_dur, _, _ = _evaluate_at_yield(remaining, exponents, comp_freq, rate)
            return dirty - target_dirty, -dirty * mod_dur

        # Establish valid bracket [lo, hi] where f(lo) >= 0 >= f(hi)
        lo = Decimal("-0.5") if min_yield < Decimal("-0.5") else min_yield
        f_lo, _ = _f_and_df(lo)
        step_exp = 0
        while f_lo < Decimal("0") and step_exp < 12:
            lo = (lo + (-freq_dec)) / Decimal("2")
            if lo <= min_yield:
                lo = min_yield
                f_lo, _ = _f_and_df(lo)
                break
            f_lo, _ = _f_and_df(lo)
            step_exp += 1

        if f_lo < Decimal("0"):
            raise SolverConvergenceError(
                f"Target dirty price {target_dirty} exceeds maximum achievable price near y -> -{comp_freq}"
            )

        hi = Decimal("0.5")
        f_hi, _ = _f_and_df(hi)
        while f_hi > Decimal("0") and hi < Decimal("100"):
            hi *= Decimal("2")
            f_hi, _ = _f_and_df(hi)

        if f_hi > Decimal("0"):
            raise SolverConvergenceError(
                f"Target dirty price {target_dirty} is below minimum achievable price at y={hi}"
            )

        if not (lo < y < hi):
            y = (lo + hi) / Decimal("2")

        price_tol = tol * max(Decimal("1"), target_dirty)
        for _ in range(max_iterations):
            f_val, df_val = _f_and_df(y)
            if abs(f_val) <= price_tol:
                return price_bond_from_yield(bond, y, round_output=round_output)

            # Update bracket
            if f_val > Decimal("0"):
                lo = y
            else:
                hi = y

            # Safeguarded Newton step with bisection fallback
            newton_valid = False
            if df_val < Decimal("-1e-30"):
                y_new = y - f_val / df_val
                if lo < y_new < hi:
                    newton_valid = True
                    delta = abs(y_new - y)
                    y = y_new
                    if delta <= Decimal("1e-15"):
                        f_check, _ = _f_and_df(y)
                        if abs(f_check) <= price_tol:
                            return price_bond_from_yield(bond, y, round_output=round_output)

            if not newton_valid:
                y = (lo + hi) / Decimal("2")

            if (hi - lo) <= Decimal("1e-15"):
                f_check, _ = _f_and_df(y)
                if abs(f_check) <= price_tol * Decimal("10"):
                    return price_bond_from_yield(bond, y, round_output=round_output)
                break

        raise SolverConvergenceError(
            f"YTM solver failed to converge within {max_iterations} iterations for {bond.bond_id}"
        )
