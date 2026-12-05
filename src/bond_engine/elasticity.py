"""Commercial price elasticity of demand via log-log OLS on seeded synthetic order data.

NOTE: This module models investor order-quantity demand sensitivity to clean offer price
(commercial/distribution pricing) and is strictly separate from interest-rate sensitivity
(Macaulay/Modified duration, convexity, and DV01).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


SYNTHETIC_LABEL = "SYNTHETIC_SEEDED_DATA"


@dataclass(frozen=True)
class SyntheticOrderDataset:
    """Seeded synthetic order-book observations explicitly labeled as synthetic."""

    seed: int
    n_observations: int
    prices: np.ndarray
    quantities: np.ndarray
    data_source: str = SYNTHETIC_LABEL
    is_synthetic: bool = True


@dataclass(frozen=True)
class ElasticityEstimate:
    """Log-log OLS price elasticity estimate with 95% CI and validity-gated optimum."""

    n_observations: int
    intercept_alpha: float
    elasticity: float
    standard_error: float
    t_statistic: float
    r_squared: float
    ci_95_low: float
    ci_95_high: float
    degrees_of_freedom: int
    marginal_cost: float | None
    optimal_price: float | None
    optimal_price_valid: bool
    optimal_price_reason: str
    data_source: str
    is_synthetic: bool
    separation_note: str


def _student_t_cdf(t_val: float, df: int) -> float:
    """Exact Student's t CDF via Gauss-Simpson integration from 0 to |t_val|."""
    if t_val == 0.0:
        return 0.5
    sign = 1.0 if t_val > 0.0 else -1.0
    x = abs(t_val)
    # Use log-gamma constant for numerical stability at high df
    log_c = math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0) - 0.5 * math.log(df * math.pi)
    c = math.exp(log_c)

    # Composite Simpson's rule over [0, x]
    steps = 400
    h = x / steps
    s = 1.0 + (1.0 + (x * x) / df) ** (-(df + 1.0) / 2.0)
    for k in range(1, steps):
        u = k * h
        pdf_val = (1.0 + (u * u) / df) ** (-(df + 1.0) / 2.0)
        s += (4.0 if k % 2 == 1 else 2.0) * pdf_val
    integral = c * s * (h / 3.0)
    return 0.5 + sign * min(0.5, integral)


def student_t_critical_95(df: int) -> float:
    """Return two-sided 95% Student's t critical value t_{0.975, df}."""
    if df < 1:
        raise ValueError("Degrees of freedom must be >= 1")
    target = 0.975
    lo, hi = 1.5, 15.0
    while _student_t_cdf(hi, df) < target:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _student_t_cdf(mid, df) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def generate_synthetic_order_data(
    *,
    seed: int = 42,
    n_observations: int = 200,
    true_alpha: float = 14.0,
    true_elasticity: float = -1.85,
    price_min: float = 95.0,
    price_max: float = 105.0,
    noise_std: float = 0.05,
) -> SyntheticOrderDataset:
    """Generate deterministic, seeded synthetic order-quantity data for a price grid."""
    if n_observations < 3:
        raise ValueError("n_observations must be >= 3")
    if price_min <= 0.0 or price_max <= price_min:
        raise ValueError("Require 0 < price_min < price_max")
    if noise_std < 0.0:
        raise ValueError("noise_std must be non-negative")

    rng = np.random.default_rng(seed)
    prices = rng.uniform(price_min, price_max, size=n_observations)
    eps = rng.normal(0.0, noise_std, size=n_observations)
    log_q = true_alpha + true_elasticity * np.log(prices) + eps
    quantities = np.exp(log_q)
    return SyntheticOrderDataset(
        seed=seed,
        n_observations=n_observations,
        prices=prices,
        quantities=quantities,
        data_source=SYNTHETIC_LABEL,
        is_synthetic=True,
    )


def estimate_price_elasticity(
    prices: np.ndarray,
    quantities: np.ndarray,
    *,
    marginal_cost: float | None = None,
    data_source: str = SYNTHETIC_LABEL,
    is_synthetic: bool = True,
) -> ElasticityEstimate:
    """Estimate constant price elasticity via log-log OLS: ln(Q) = alpha + beta * ln(P) + eps.

    Revenue / net-proceeds maximizing price P* = c * beta / (1 + beta) is shown ONLY when:
      1) marginal_cost c > 0 is provided,
      2) estimated demand is strictly elastic (elasticity < -1 and 95% CI upper bound < -1),
      3) P* is finite, positive, and within [0.5 * min(P), 2.0 * max(P)].
    """
    p = np.asarray(prices, dtype=np.float64)
    q = np.asarray(quantities, dtype=np.float64)
    if p.ndim != 1 or q.ndim != 1 or p.shape[0] != q.shape[0]:
        raise ValueError("prices and quantities must be 1D arrays of equal length")
    n = int(p.shape[0])
    if n < 3:
        raise ValueError("At least 3 observations are required for OLS with CI")
    if not (np.all(np.isfinite(p)) and np.all(np.isfinite(q))):
        raise ValueError("prices and quantities must be finite")
    if np.any(p <= 0.0) or np.any(q <= 0.0):
        raise ValueError("prices and quantities must be strictly positive for log-log regression")

    x = np.log(p)
    y = np.log(q)
    x_mean = float(np.mean(x))
    y_mean = float(np.mean(y))
    dx = x - x_mean
    dy = y - y_mean
    sxx = float(np.sum(dx * dx))
    if sxx <= 1e-15:
        raise ValueError("Zero variance in log(prices); cannot identify slope")

    sxy = float(np.sum(dx * dy))
    beta = sxy / sxx
    alpha = y_mean - beta * x_mean

    residuals = y - (alpha + beta * x)
    ssr = float(np.sum(residuals * residuals))
    sst = float(np.sum(dy * dy))
    df = n - 2
    s2 = ssr / df
    se_beta = math.sqrt(s2 / sxx)
    t_stat = beta / se_beta if se_beta > 0.0 else (math.copysign(math.inf, beta) if beta != 0.0 else 0.0)
    r_sq = 1.0 - (ssr / sst) if sst > 0.0 else 1.0

    t_crit = student_t_critical_95(df)
    ci_low = beta - t_crit * se_beta
    ci_high = beta + t_crit * se_beta

    # Validity-gated revenue/margin maximizing price
    opt_price: float | None = None
    opt_valid = False
    p_min, p_max = float(np.min(p)), float(np.max(p))

    if marginal_cost is None or not math.isfinite(marginal_cost) or marginal_cost <= 0.0:
        reason = (
            "Suppressed: under log-log demand Q(P)=A*P^epsilon without a strictly positive "
            "marginal/funding cost c>0, gross revenue P*Q(P)=A*P^(1+epsilon) is monotonic "
            "and admits no finite interior maximum."
        )
    elif beta >= -1.0:
        reason = (
            f"Suppressed: demand is inelastic or unit-elastic (epsilon={beta:.4f} >= -1.0); "
            "net revenue rises monotonically with price with no interior optimum."
        )
    elif ci_high >= -1.0:
        reason = (
            f"Suppressed: 95% CI [{ci_low:.4f}, {ci_high:.4f}] crosses -1.0, so strict "
            "elasticity (epsilon < -1) is not statistically confirmed at the 95% level."
        )
    else:
        candidate = marginal_cost * (beta / (1.0 + beta))
        if not math.isfinite(candidate) or candidate <= 0.0:
            reason = "Suppressed: implied optimal price is non-positive or non-finite."
        elif candidate < 0.5 * p_min or candidate > 2.0 * p_max:
            reason = (
                f"Suppressed: implied P*={candidate:.4f} lies far outside observed price support "
                f"[{p_min:.2f}, {p_max:.2f}], violating local log-log validity."
            )
        else:
            opt_price = round(candidate, 6)
            opt_valid = True
            reason = (
                f"Valid interior net-proceeds optimum P* = c * epsilon / (1 + epsilon) = {opt_price:.4f} "
                f"(c={marginal_cost:.4f}, 95% CI upper bound {ci_high:.4f} < -1)."
            )

    return ElasticityEstimate(
        n_observations=n,
        intercept_alpha=alpha,
        elasticity=beta,
        standard_error=se_beta,
        t_statistic=t_stat,
        r_squared=r_sq,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        degrees_of_freedom=df,
        marginal_cost=marginal_cost,
        optimal_price=opt_price,
        optimal_price_valid=opt_valid,
        optimal_price_reason=reason,
        data_source=data_source,
        is_synthetic=is_synthetic,
        separation_note=(
            "Demand elasticity measures order-volume responsiveness to clean offer price; "
            "it is independent of bond interest-rate duration, convexity, and DV01."
        ),
    )
