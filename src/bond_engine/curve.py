"""Zero-coupon yield curve bootstrapping, interpolation, stale-data validation, and spread pricing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, localcontext
from enum import Enum

from bond_engine.daycount import DECIMAL_PRECISION, DayCountConvention, year_fraction
from bond_engine.models import MONEY_QUANT, PRICE_QUANT, RATE_QUANT, BondTermSheet, ZeroCurveQuote, round_decimal
from bond_engine.pricing import (
    BondPricingResult,
    PricedCashFlow,
    SolverConvergenceError,
    _remaining_periods,
    solve_ytm_from_price,
)
from bond_engine.schedule import generate_schedule


class StaleMarketDataError(ValueError):
    """Raised when market quotes are stale, future-dated, or invalid."""


class InterpolationMethod(str, Enum):
    """Supported curve interpolation schemes."""

    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"


@dataclass(frozen=True)
class CurveNode:
    """Single bootstrapped zero-curve node."""

    tenor_years: Decimal
    discount_factor: Decimal
    zero_rate: Decimal  # continuous compounding


@dataclass(frozen=True)
class CurvePricingResult:
    """Bond pricing over a zero curve with optional spread."""

    bond_id: str
    clean_price: Decimal
    dirty_price: Decimal
    accrued_interest: Decimal
    implied_ytm: Decimal
    spread_bps: Decimal
    cash_flows: tuple[PricedCashFlow, ...]


class ZeroCurve:
    """Bootstrapped deterministic zero curve using Decimal arithmetic."""

    def __init__(
        self,
        nodes: list[CurveNode],
        *,
        valuation_time: datetime,
        interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
    ) -> None:
        if not nodes:
            raise ValueError("ZeroCurve requires at least one node")
        sorted_nodes = sorted(nodes, key=lambda n: n.tenor_years)
        for i in range(1, len(sorted_nodes)):
            if sorted_nodes[i].tenor_years <= sorted_nodes[i - 1].tenor_years:
                raise ValueError("Curve tenors must be strictly increasing")
        self.nodes: tuple[CurveNode, ...] = tuple(sorted_nodes)
        self.valuation_time = valuation_time
        self.interpolation = interpolation

    def discount_factor(self, t_years: Decimal) -> Decimal:
        """Compute interpolated discount factor DF(t) for t >= 0."""
        if t_years < Decimal("0"):
            raise ValueError(f"t_years must be non-negative, got {t_years}")
        if t_years == Decimal("0"):
            return Decimal("1")

        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            if t_years <= self.nodes[0].tenor_years:
                z = self.nodes[0].zero_rate
                return (-z * t_years).exp()
            if t_years >= self.nodes[-1].tenor_years:
                z = self.nodes[-1].zero_rate
                return (-z * t_years).exp()

            # Locate bracketing nodes
            for i in range(len(self.nodes) - 1):
                n0, n1 = self.nodes[i], self.nodes[i + 1]
                if n0.tenor_years <= t_years <= n1.tenor_years:
                    w = (t_years - n0.tenor_years) / (n1.tenor_years - n0.tenor_years)
                    if self.interpolation == InterpolationMethod.LOG_LINEAR_DF:
                        log_df = (Decimal("1") - w) * n0.discount_factor.ln() + w * n1.discount_factor.ln()
                        return log_df.exp()
                    z = (Decimal("1") - w) * n0.zero_rate + w * n1.zero_rate
                    return (-z * t_years).exp()

        raise RuntimeError("Failed to bracket tenor in ZeroCurve")

    def zero_rate(self, t_years: Decimal) -> Decimal:
        """Return continuous zero rate at tenor t_years."""
        if t_years <= Decimal("0"):
            return self.nodes[0].zero_rate
        with localcontext() as ctx:
            ctx.prec = DECIMAL_PRECISION
            df = self.discount_factor(t_years)
            return -df.ln() / t_years


def validate_market_quotes(
    quotes: list[ZeroCurveQuote],
    *,
    valuation_time: datetime,
    max_age: timedelta = timedelta(hours=24),
    future_tolerance: timedelta = timedelta(minutes=5),
) -> list[ZeroCurveQuote]:
    """Validate freshness, monotonicity, and absence of duplicates in market quotes."""
    if not quotes:
        raise StaleMarketDataError("Market quote list is empty")

    seen_tenors: set[Decimal] = set()
    for q in quotes:
        if q.quote_timestamp > valuation_time + future_tolerance:
            raise StaleMarketDataError(
                f"Future-dated quote at tenor {q.tenor_years}Y: {q.quote_timestamp} > {valuation_time}"
            )
        age = valuation_time - q.quote_timestamp
        if age > max_age:
            raise StaleMarketDataError(
                f"Stale quote at tenor {q.tenor_years}Y: age {age} exceeds max_age {max_age}"
            )
        if q.tenor_years in seen_tenors:
            raise ValueError(f"Duplicate tenor in market quotes: {q.tenor_years}")
        seen_tenors.add(q.tenor_years)

    return sorted(quotes, key=lambda q: q.tenor_years)


def bootstrap_zero_curve(
    quotes: list[ZeroCurveQuote],
    *,
    valuation_time: datetime,
    max_age: timedelta = timedelta(hours=24),
    interpolation: InterpolationMethod = InterpolationMethod.LOG_LINEAR_DF,
) -> ZeroCurve:
    """Bootstrap a ZeroCurve from deposit, zero, and par-bond quotes."""
    ordered = validate_market_quotes(
        quotes, valuation_time=valuation_time, max_age=max_age
    )
    nodes: list[CurveNode] = []

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        for q in ordered:
            t = q.tenor_years
            if q.instrument_type == "deposit":
                denom = Decimal("1") + q.rate * t
                if denom <= Decimal("0"):
                    raise StaleMarketDataError(f"Invalid deposit rate implies non-positive DF at {t}Y")
                df = Decimal("1") / denom
                z = -df.ln() / t
            elif q.instrument_type == "zero":
                df = (-q.rate * t).exp()
                z = q.rate
            else:  # par_bond
                freq_dec = Decimal(q.frequency)
                dt = Decimal("1") / freq_dec
                n_periods_dec = t * freq_dec
                n_periods = int(round(float(n_periods_dec)))
                if abs(Decimal(n_periods) - n_periods_dec) > Decimal("1e-9") or n_periods < 1:
                    raise ValueError(
                        f"Par bond tenor {t}Y must be a positive multiple of 1/{q.frequency}Y"
                    )
                coupon_per_period = q.rate / freq_dec
                times = [Decimal(j) * dt for j in range(1, n_periods + 1)]
                flows = [coupon_per_period] * (n_periods - 1) + [Decimal("1") + coupon_per_period]

                # Separate cash flows at or before last bootstrapped node vs. in (T_prev, t]
                prior_pv = Decimal("0")
                unknown_indices: list[int] = []
                if nodes:
                    partial_curve = ZeroCurve(
                        nodes, valuation_time=valuation_time, interpolation=interpolation
                    )
                    last_t = nodes[-1].tenor_years
                    for idx, tj in enumerate(times):
                        if tj <= last_t:
                            prior_pv += flows[idx] * partial_curve.discount_factor(tj)
                        else:
                            unknown_indices.append(idx)
                else:
                    unknown_indices = list(range(len(times)))

                if len(unknown_indices) == 1 and times[unknown_indices[0]] == t:
                    # Closed-form exact solution when no intermediate dates lie in (T_prev, t)
                    numer = Decimal("1") - prior_pv
                    denom = flows[-1]
                    if numer <= Decimal("0") or denom <= Decimal("0"):
                        raise StaleMarketDataError(
                            f"Arbitrage/invalid par quote at {t}Y produces non-positive DF ({numer}/{denom})"
                        )
                    df = numer / denom
                    z = -df.ln() / t
                else:
                    # Solve 1D root g(z_cand) = PV(z_cand) - 1 = 0 consistently with curve interpolation
                    prev_node = nodes[-1] if nodes else None

                    def _par_pv_minus_one(z_cand: Decimal) -> Decimal:
                        df_cand = (-z_cand * t).exp()
                        pv = prior_pv
                        for idx in unknown_indices:
                            tj = times[idx]
                            if prev_node is None:
                                df_j = (-z_cand * tj).exp()
                            else:
                                w = (tj - prev_node.tenor_years) / (t - prev_node.tenor_years)
                                if interpolation == InterpolationMethod.LOG_LINEAR_DF:
                                    df_j = (
                                        (Decimal("1") - w) * prev_node.discount_factor.ln()
                                        + w * df_cand.ln()
                                    ).exp()
                                else:
                                    z_j = (Decimal("1") - w) * prev_node.zero_rate + w * z_cand
                                    df_j = (-z_j * tj).exp()
                            pv += flows[idx] * df_j
                        return pv - Decimal("1")

                    lo_z, hi_z = Decimal("-0.25"), Decimal("1.50")
                    if _par_pv_minus_one(lo_z) < Decimal("0") or _par_pv_minus_one(hi_z) > Decimal("0"):
                        raise StaleMarketDataError(
                            f"Arbitrage/invalid par quote at {t}Y has no valid zero rate in [-25%, 150%]"
                        )
                    z = q.rate
                    if not (lo_z < z < hi_z):
                        z = (lo_z + hi_z) / Decimal("2")
                    for _ in range(80):
                        g_val = _par_pv_minus_one(z)
                        if abs(g_val) <= Decimal("1e-18"):
                            break
                        if g_val > Decimal("0"):
                            lo_z = z
                        else:
                            hi_z = z
                        # Secant / finite-diff Newton with bisection safeguard
                        eps = Decimal("1e-8")
                        dg = (_par_pv_minus_one(z + eps) - g_val) / eps
                        if dg < Decimal("-1e-20"):
                            z_new = z - g_val / dg
                            if lo_z < z_new < hi_z:
                                z = z_new
                                continue
                        z = (lo_z + hi_z) / Decimal("2")
                    df = (-z * t).exp()

            if df <= Decimal("0"):
                raise StaleMarketDataError(f"Non-positive discount factor at {t}Y: {df}")
            nodes.append(CurveNode(tenor_years=t, discount_factor=df, zero_rate=z))

    return ZeroCurve(nodes, valuation_time=valuation_time, interpolation=interpolation)


def price_bond_on_curve(
    bond: BondTermSheet,
    curve: ZeroCurve,
    *,
    spread_bps: Decimal = Decimal("0"),
    curve_day_count: DayCountConvention = DayCountConvention.ACT_365F,
    round_output: bool = True,
) -> CurvePricingResult:
    """Price a bond by discounting cash flows on a ZeroCurve plus continuous spread (in bps)."""
    schedule = generate_schedule(bond)
    remaining, accrued = _remaining_periods(bond, schedule)
    spread_rate = spread_bps / Decimal("10000")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        dirty = Decimal("0")
        priced_cfs: list[PricedCashFlow] = []
        for idx, p in enumerate(remaining, start=1):
            t_k = year_fraction(bond.settlement_date, p.payment_date, curve_day_count)
            df_curve = curve.discount_factor(t_k)
            df_spread = df_curve * (-spread_rate * t_k).exp()
            pv_k = p.total_cashflow * df_spread
            dirty += pv_k
            priced_cfs.append(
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
                    periods_from_settlement=Decimal(idx),
                    years_from_settlement=round_decimal(t_k, PRICE_QUANT) if round_output else t_k,
                    discount_factor=round_decimal(df_spread, PRICE_QUANT)
                    if round_output
                    else df_spread,
                    present_value=round_decimal(pv_k, PRICE_QUANT) if round_output else pv_k,
                )
            )
        clean = dirty - accrued

    implied: BondPricingResult = solve_ytm_from_price(
        bond, clean, round_output=False
    )

    if round_output:
        return CurvePricingResult(
            bond_id=bond.bond_id,
            clean_price=round_decimal(clean, PRICE_QUANT),
            dirty_price=round_decimal(dirty, PRICE_QUANT),
            accrued_interest=round_decimal(accrued, PRICE_QUANT),
            implied_ytm=round_decimal(implied.yield_to_maturity, RATE_QUANT),
            spread_bps=round_decimal(spread_bps, Decimal("0.01")),
            cash_flows=tuple(priced_cfs),
        )

    return CurvePricingResult(
        bond_id=bond.bond_id,
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        implied_ytm=implied.yield_to_maturity,
        spread_bps=spread_bps,
        cash_flows=tuple(priced_cfs),
    )


def solve_z_spread_bps(
    bond: BondTermSheet,
    curve: ZeroCurve,
    target_clean_price: Decimal,
    *,
    curve_day_count: DayCountConvention = DayCountConvention.ACT_365F,
    max_iterations: int = 80,
) -> Decimal:
    """Solve continuous Z-spread (in basis points) over a ZeroCurve for a target clean price."""
    schedule = generate_schedule(bond)
    remaining, accrued = _remaining_periods(bond, schedule)
    target_dirty = target_clean_price + accrued
    if target_dirty <= Decimal("0"):
        raise SolverConvergenceError("Target dirty price must be positive")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        times = [
            year_fraction(bond.settlement_date, p.payment_date, curve_day_count)
            for p in remaining
        ]
        cfs = [p.total_cashflow for p in remaining]
        base_dfs = [curve.discount_factor(t) for t in times]

        def _f_df(s: Decimal) -> tuple[Decimal, Decimal]:
            pv = Decimal("0")
            dpv = Decimal("0")
            for cf, df0, t in zip(cfs, base_dfs, times):
                term = cf * df0 * (-s * t).exp()
                pv += term
                dpv -= t * term
            return pv - target_dirty, dpv

        lo = Decimal("-0.50")
        hi = Decimal("2.00")
        f_lo, _ = _f_df(lo)
        f_hi, _ = _f_df(hi)
        if f_lo < Decimal("0") or f_hi > Decimal("0"):
            raise SolverConvergenceError("Z-spread root outside [-5000, +20000] bps")

        s = Decimal("0")
        tol = Decimal("1e-11") * max(Decimal("1"), target_dirty)
        for _ in range(max_iterations):
            f_val, df_val = _f_df(s)
            if abs(f_val) <= tol:
                return round_decimal(s * Decimal("10000"), Decimal("0.0001"))
            if f_val > Decimal("0"):
                lo = s
            else:
                hi = s
            if df_val < Decimal("-1e-30"):
                cand = s - f_val / df_val
                if lo < cand < hi:
                    s = cand
                    continue
            s = (lo + hi) / Decimal("2")

        raise SolverConvergenceError("Z-spread solver failed to converge")
