"""Stage 4 tests: vectorised 100k batch parity/speed and log-log demand elasticity."""

from datetime import date
from decimal import Decimal
import time

import numpy as np
import pytest

from bond_engine.batch import (
    BatchBondInputs,
    price_batch_vectorised,
    price_bonds_batch,
)
from bond_engine.daycount import DayCountConvention
from bond_engine.elasticity import (
    SYNTHETIC_LABEL,
    estimate_price_elasticity,
    generate_synthetic_order_data,
    student_t_critical_95,
)
from bond_engine.models import BondTermSheet
from bond_engine.pricing import price_bond_from_yield


def test_batch_parity_across_all_conventions() -> None:
    """Every day count, frequency, stub, EOM, and zero-coupon must match Decimal engine within 1e-8."""
    bonds = [
        BondTermSheet(
            bond_id="B-EXCEL",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.0575"),
            frequency=2,
            issue_date=date(2007, 11, 15),
            settlement_date=date(2008, 2, 15),
            maturity_date=date(2017, 11, 15),
            day_count=DayCountConvention.THIRTY_360_US,
        ),
        BondTermSheet(
            bond_id="B-30E",
            face_value=Decimal("1000"),
            coupon_rate=Decimal("0.045"),
            frequency=1,
            issue_date=date(2023, 1, 31),
            settlement_date=date(2024, 3, 31),
            maturity_date=date(2030, 1, 31),
            day_count=DayCountConvention.THIRTY_E_360,
        ),
        BondTermSheet(
            bond_id="B-ACT360",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.06"),
            frequency=4,
            issue_date=date(2024, 2, 29),
            settlement_date=date(2024, 7, 1),
            maturity_date=date(2028, 2, 29),
            day_count=DayCountConvention.ACT_360,
        ),
        BondTermSheet(
            bond_id="B-ACT365F",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.0725"),
            frequency=2,
            issue_date=date(2024, 3, 10),
            settlement_date=date(2025, 1, 5),
            maturity_date=date(2029, 9, 15),  # Front stub
            day_count=DayCountConvention.ACT_365F,
        ),
        BondTermSheet(
            bond_id="B-ISDA",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.05"),
            frequency=12,
            issue_date=date(2024, 1, 15),
            settlement_date=date(2024, 2, 29),
            maturity_date=date(2026, 1, 15),
            day_count=DayCountConvention.ACT_ACT_ISDA,
        ),
        BondTermSheet(
            bond_id="B-ICMA",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.055"),
            frequency=2,
            issue_date=date(2024, 2, 29),
            settlement_date=date(2024, 5, 1),
            maturity_date=date(2031, 2, 28),
            day_count=DayCountConvention.ACT_ACT_ICMA,
        ),
        BondTermSheet(
            bond_id="B-ZERO",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0"),
            frequency=0,
            issue_date=date(2024, 1, 15),
            settlement_date=date(2024, 6, 15),
            maturity_date=date(2034, 1, 15),
            day_count=DayCountConvention.ACT_365F,
        ),
    ]
    ytms = [
        Decimal("0.065"),
        Decimal("0.04"),
        Decimal("-0.005"),
        Decimal("0.08"),
        Decimal("0.05"),
        Decimal("0.061"),
        Decimal("0.052"),
    ]

    batch = price_bonds_batch(bonds, ytms)
    for i, (b, y) in enumerate(zip(bonds, ytms)):
        ref = price_bond_from_yield(b, y, round_output=False)
        tol = 1e-8 * float(b.face_value) / 100.0
        assert abs(batch.clean_price[i] - float(ref.clean_price)) < tol
        assert abs(batch.dirty_price[i] - float(ref.dirty_price)) < tol
        assert abs(batch.accrued_interest[i] - float(ref.accrued_interest)) < tol
        assert abs(batch.macaulay_duration[i] - float(ref.macaulay_duration)) < 1e-8
        assert abs(batch.modified_duration[i] - float(ref.modified_duration)) < 1e-8
        assert abs(batch.convexity[i] - float(ref.convexity)) < 1e-7
        assert abs(batch.dv01[i] - float(ref.dv01)) < tol


def test_batch_100k_vectorised_throughput_and_determinism() -> None:
    rng = np.random.default_rng(123)
    n = 100_000
    base_issue = date(2022, 1, 15).toordinal() - date(1970, 1, 1).toordinal()
    base_settle = date(2025, 6, 15).toordinal() - date(1970, 1, 1).toordinal()
    freqs = rng.choice(np.array([1, 2, 4], dtype=np.int32), size=n)
    tenors_days = rng.integers(365, 365 * 15, size=n, dtype=np.int32)
    inputs = BatchBondInputs(
        face_value=np.full(n, 100.0, dtype=np.float64),
        coupon_rate=rng.uniform(0.02, 0.09, size=n),
        frequency=freqs,
        issue_days=np.full(n, base_issue, dtype=np.int32),
        settlement_days=np.full(n, base_settle, dtype=np.int32),
        maturity_days=base_settle + tenors_days,
        day_count_code=rng.integers(0, 6, size=n, dtype=np.int32),
        redemption_value=np.full(n, 100.0, dtype=np.float64),
        end_of_month=np.ones(n, dtype=bool),
        ytm=rng.uniform(0.01, 0.10, size=n),
    )

    t0 = time.perf_counter()
    res1 = price_batch_vectorised(inputs)
    elapsed = time.perf_counter() - t0
    res2 = price_batch_vectorised(inputs)

    assert res1.clean_price.shape == (n,)
    assert np.all(np.isfinite(res1.clean_price))
    assert np.array_equal(res1.clean_price, res2.clean_price)
    assert elapsed < 10.0  # comfortably sub-10s (typically ~1s)


def test_elasticity_synthetic_ci_and_validity_gating() -> None:
    # Verify Student's t critical value against known table values
    assert abs(student_t_critical_95(10) - 2.22813885) < 1e-5
    assert abs(student_t_critical_95(100) - 1.98397152) < 1e-5

    # Elastic regime with valid marginal cost -> valid P*
    ds_elastic = generate_synthetic_order_data(
        seed=42, n_observations=250, true_alpha=15.0, true_elasticity=-2.2, noise_std=0.03
    )
    assert ds_elastic.is_synthetic is True
    assert ds_elastic.data_source == SYNTHETIC_LABEL

    est = estimate_price_elasticity(ds_elastic.prices, ds_elastic.quantities, marginal_cost=55.0)
    assert est.is_synthetic is True
    assert est.ci_95_low < est.elasticity < est.ci_95_high
    assert est.ci_95_low <= -2.2 <= est.ci_95_high
    assert 0.75 < est.r_squared <= 1.0
    assert est.optimal_price_valid is True
    assert est.optimal_price is not None
    expected_opt = 55.0 * (est.elasticity / (1.0 + est.elasticity))
    assert abs(est.optimal_price - expected_opt) < 1e-5

    # Without marginal cost -> suppressed
    est_no_cost = estimate_price_elasticity(ds_elastic.prices, ds_elastic.quantities)
    assert est_no_cost.optimal_price_valid is False
    assert est_no_cost.optimal_price is None

    # Inelastic regime -> suppressed even with marginal cost
    ds_inelastic = generate_synthetic_order_data(
        seed=7, n_observations=200, true_alpha=10.0, true_elasticity=-0.65, noise_std=0.03
    )
    est_inel = estimate_price_elasticity(
        ds_inelastic.prices, ds_inelastic.quantities, marginal_cost=55.0
    )
    assert est_inel.optimal_price_valid is False
    assert est_inel.optimal_price is None

    # Reject non-positive prices
    with pytest.raises(ValueError, match="strictly positive"):
        estimate_price_elasticity(np.array([0.0, 100.0, 102.0]), np.array([10.0, 9.0, 8.0]))
