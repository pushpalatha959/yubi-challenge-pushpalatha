"""End-to-end sample evaluation, 100k batch benchmark, parity audit, and elasticity report."""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np

from bond_engine.batch import (
    BatchBondInputs,
    DAY_COUNT_TO_CODE,
    price_batch_vectorised,
)
from bond_engine.curve import InterpolationMethod, bootstrap_zero_curve, price_bond_on_curve, solve_z_spread_bps
from bond_engine.daycount import DayCountConvention
from bond_engine.elasticity import estimate_price_elasticity, generate_synthetic_order_data
from bond_engine.models import BondTermSheet, ZeroCurveQuote, parse_bonds_with_yields_csv
from bond_engine.pricing import price_bond_from_yield

SAMPLE_BONDS_PATH = ROOT_DIR / "data" / "sample_bonds.csv"
SAMPLE_QUOTES_PATH = ROOT_DIR / "data" / "sample_market_quotes.json"

CODE_TO_DAY_COUNT = {v: k for k, v in DAY_COUNT_TO_CODE.items()}
EPOCH_ORDINAL = date(1970, 1, 1).toordinal()


def _make_synthetic_portfolio(n: int, seed: int = 2026) -> BatchBondInputs:
    rng = np.random.default_rng(seed)
    base_issue = date(2021, 1, 15).toordinal() - EPOCH_ORDINAL
    base_settle = date(2025, 6, 15).toordinal() - EPOCH_ORDINAL
    freqs = rng.choice(np.array([0, 1, 2, 4], dtype=np.int32), size=n, p=[0.1, 0.2, 0.5, 0.2])
    c_rates = np.where(freqs == 0, 0.0, rng.uniform(0.02, 0.09, size=n))
    tenors = rng.integers(365, 365 * 15, size=n, dtype=np.int32)
    return BatchBondInputs(
        face_value=np.full(n, 100.0, dtype=np.float64),
        coupon_rate=c_rates,
        frequency=freqs,
        issue_days=np.full(n, base_issue, dtype=np.int32),
        settlement_days=np.full(n, base_settle, dtype=np.int32),
        maturity_days=base_settle + tenors,
        day_count_code=rng.integers(0, 6, size=n, dtype=np.int32),
        redemption_value=np.full(n, 100.0, dtype=np.float64),
        end_of_month=np.ones(n, dtype=bool),
        ytm=rng.uniform(0.01, 0.10, size=n),
    )


def _batch_row_to_term_sheet(inputs: BatchBondInputs, idx: int) -> tuple[BondTermSheet, Decimal]:
    issue_d = date.fromordinal(EPOCH_ORDINAL + int(inputs.issue_days[idx]))
    settle_d = date.fromordinal(EPOCH_ORDINAL + int(inputs.settlement_days[idx]))
    mat_d = date.fromordinal(EPOCH_ORDINAL + int(inputs.maturity_days[idx]))
    bond = BondTermSheet(
        bond_id=f"BENCH-{idx}",
        face_value=Decimal.from_float(float(inputs.face_value[idx])),
        coupon_rate=Decimal.from_float(float(inputs.coupon_rate[idx])),
        frequency=int(inputs.frequency[idx]),
        issue_date=issue_d,
        settlement_date=settle_d,
        maturity_date=mat_d,
        day_count=CODE_TO_DAY_COUNT[int(inputs.day_count_code[idx])],
        redemption_value=Decimal.from_float(float(inputs.redemption_value[idx])),
        end_of_month=bool(inputs.end_of_month[idx]),
    )
    return bond, Decimal.from_float(float(inputs.ytm[idx]))


def main() -> None:
    print("=" * 78)
    print("YUBI HIGH-PRECISION BOND PRICING ENGINE — EVALUATION & BENCHMARK REPORT")
    print("=" * 78)
    print(
        f"Environment: Python {platform.python_version()} | NumPy {np.__version__} | "
        f"OS {platform.system()} {platform.machine()} | CPU cores: {os.cpu_count()}"
    )

    # 1. Sample evaluation CSV pricing
    print("\n[1] SAMPLE EVALUATION PORTFOLIO (data/sample_bonds.csv)")
    rows = parse_bonds_with_yields_csv(SAMPLE_BONDS_PATH.read_text(encoding="utf-8"))
    print(
        f"{'Bond ID':<17} {'DayCount':<13} {'YTM':>7} {'Clean':>13} {'Accrued':>10} "
        f"{'Dirty':>13} {'ModDur':>8} {'DV01':>9}"
    )
    print("-" * 92)
    for bond, ytm in rows:
        y = ytm if ytm is not None else Decimal("0.05")
        res = price_bond_from_yield(bond, y)
        print(
            f"{res.bond_id:<17} {bond.day_count.value:<13} {float(res.yield_to_maturity):>7.4f} "
            f"{float(res.clean_price):>13.6f} {float(res.accrued_interest):>10.4f} "
            f"{float(res.dirty_price):>13.6f} {float(res.modified_duration):>8.4f} {float(res.dv01):>9.5f}"
        )

    # 2. Bootstrapped Zero Curve + Spread
    print("\n[2] ZERO-CURVE BOOTSTRAPPING & SPREAD PRICING (data/sample_market_quotes.json)")
    raw_q = json.loads(SAMPLE_QUOTES_PATH.read_text(encoding="utf-8"))
    val_time = datetime.fromisoformat(raw_q["valuation_time"].replace("Z", "+00:00"))
    quotes = [ZeroCurveQuote.model_validate(q) for q in raw_q["quotes"]]
    curve = bootstrap_zero_curve(
        quotes, valuation_time=val_time, interpolation=InterpolationMethod(raw_q["interpolation"])
    )
    curve_bond = BondTermSheet(
        bond_id="CORP-5Y-CURVE",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.06"),
        frequency=2,
        issue_date=date(2026, 5, 15),
        settlement_date=date(2026, 5, 15),
        maturity_date=date(2031, 5, 15),
        day_count=DayCountConvention.ACT_365F,
    )
    c_res = price_bond_on_curve(curve_bond, curve, spread_bps=Decimal("125"))
    z_solved = solve_z_spread_bps(curve_bond, curve, c_res.clean_price)
    print(
        f"Curve Nodes: {len(curve.nodes)} | Bond: {c_res.bond_id} (+125 bps) -> "
        f"Clean={c_res.clean_price}, Implied YTM={c_res.implied_ytm}, Solved Z-Spread={z_solved} bps"
    )

    # 3. Single-Bond Decimal Latency Profile
    print("\n[3] SINGLE-BOND DECIMAL LATENCY (500 iterations on 10Y semiannual bond)")
    ref_bond, ref_ytm = rows[0]
    ref_ytm = ref_ytm or Decimal("0.065")
    lat_us: list[float] = []
    for _ in range(500):
        t0 = time.perf_counter()
        price_bond_from_yield(ref_bond, ref_ytm)
        lat_us.append((time.perf_counter() - t0) * 1e6)
    lat_sorted = sorted(lat_us)
    p50 = statistics.median(lat_sorted)
    p95 = lat_sorted[int(0.95 * len(lat_sorted))]
    p99 = lat_sorted[int(0.99 * len(lat_sorted))]
    print(f"p50={p50:.1f} us | p95={p95:.1f} us | p99={p99:.1f} us | mean={statistics.mean(lat_sorted):.1f} us")

    # 4. 100,000-Bond Vectorised Batch Benchmark & Parity Check
    print("\n[4] 100,000-BOND VECTORISED BATCH BENCHMARK & PARITY AUDIT")
    portfolio = _make_synthetic_portfolio(100_000, seed=2026)
    _ = price_batch_vectorised(portfolio)  # warmup
    run_times: list[float] = []
    batch_out = None
    for _ in range(3):
        t0 = time.perf_counter()
        batch_out = price_batch_vectorised(portfolio)
        run_times.append(time.perf_counter() - t0)
    median_s = statistics.median(run_times)
    throughput = 100_000.0 / median_s

    # Scalar Decimal baseline on 1,000 bonds & parity check
    n_parity = 1_000
    t0 = time.perf_counter()
    max_clean_err = 0.0
    max_dv01_err = 0.0
    for i in range(n_parity):
        b_i, y_i = _batch_row_to_term_sheet(portfolio, i)
        dec_res = price_bond_from_yield(b_i, y_i, round_output=False)
        max_clean_err = max(max_clean_err, abs(float(dec_res.clean_price) - batch_out.clean_price[i]))
        max_dv01_err = max(max_dv01_err, abs(float(dec_res.dv01) - batch_out.dv01[i]))
    scalar_1k_s = time.perf_counter() - t0
    scalar_throughput = n_parity / scalar_1k_s
    speedup = throughput / scalar_throughput

    print(
        f"100k Vectorised Median: {median_s:.4f} s ({throughput:,.0f} bonds/sec) | "
        f"Scalar Decimal (1k): {scalar_throughput:,.0f} bonds/sec | Speedup: {speedup:.1f}x"
    )
    print(
        f"Parity (1,000 heterogeneous bonds vs 28-digit Decimal): "
        f"max |clean_err| = {max_clean_err:.3e}, max |dv01_err| = {max_dv01_err:.3e} (tolerance <= 1e-7)"
    )

    # 5. Synthetic Price Elasticity of Demand
    print("\n[5] PRICE ELASTICITY OF DEMAND (SYNTHETIC SEEDED DATA — SEPARATE FROM RATE RISK)")
    ds_el = generate_synthetic_order_data(seed=42, n_observations=200, true_elasticity=-1.85)
    est_el = estimate_price_elasticity(ds_el.prices, ds_el.quantities, marginal_cost=55.0)
    print(
        f"Elastic Regime [{est_el.data_source}]: epsilon={est_el.elasticity:.4f}, "
        f"95% CI=[{est_el.ci_95_low:.4f}, {est_el.ci_95_high:.4f}], R2={est_el.r_squared:.4f}, "
        f"P*={est_el.optimal_price} (valid={est_el.optimal_price_valid})"
    )
    ds_in = generate_synthetic_order_data(seed=7, n_observations=200, true_elasticity=-0.65)
    est_in = estimate_price_elasticity(ds_in.prices, ds_in.quantities, marginal_cost=55.0)
    print(
        f"Inelastic Regime [{est_in.data_source}]: epsilon={est_in.elasticity:.4f}, "
        f"95% CI=[{est_in.ci_95_low:.4f}, {est_in.ci_95_high:.4f}], "
        f"P*={est_in.optimal_price} (valid={est_in.optimal_price_valid})"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
