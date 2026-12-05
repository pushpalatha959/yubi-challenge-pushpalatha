**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine  
**Candidate Name:** RAMISETTI PUSHPA LATHA  
**Institution & Roll Identifier:** VIT-AP UNIVERSITY | 23BCE9885  
**GitHub Repository Link:** https://github.com/pushpalatha959/yubi-challenge-pushpalatha  
**Target Commit Hash:** 90aa93848f08fd77ddf0ed74125673650d734883

## 1. Problem Definition
Institutional bond pricing demands deterministic arithmetic, exact day-count and stub schedules, arbitrage-free zero-curve bootstrapping, and high-throughput batch valuation without precision loss. Commercial demand elasticity must stay strictly separate from interest-rate sensitivity (duration, convexity, DV01).

## 2. Solution Approach with usecase
- **Validation:** Strict Pydantic schemas (`models.py`) parse JSON/CSV term sheets and quotes, rejecting negative notionals, bad date ordering, NaN/Inf, stale/future quotes, and mismatched amortization sums.
- **Schedules & Day Counts:** Generates regular, front/back short/long stub, EOM, zero-coupon, and amortizing schedules across six day counts (`30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA`) and algorithmic calendars (`US_SIFMA`, `TARGET`, `INDIA_RBI`).
- **Pricing & Curves:** Computes accrued interest, clean/dirty price, safeguarded Newton-bisection YTM, Macaulay/Modified duration, convexity, DV01, zero-curve bootstrapping, and Z-spread.
- **Scale & Elasticity:** Vectorised NumPy prices 100,000 bonds (`batch.py`); log-log OLS estimates synthetic demand elasticity (`elasticity.py`).
- **Trade-Off:** Dual-engine split—28-digit `Decimal` (`ROUND_HALF_EVEN`) for single-bond audit accuracy and chunked `float64` NumPy for batch throughput.

## 3. User Interface Design wherever applicable
FastAPI (`api.py`) serves a self-contained web UI (`index.html`) offering term-sheet entry, presets, three pricing modes (YTM, clean-price YTM solve, sample curve + spread), cash-flow tables, and an isolated Synthetic Demand Elasticity tab.

## 4. System Architecture & Technical Approach
- **Single-Bond Engine:** Uses 28-digit `Decimal` (`64`-digit rounding contexts) eliminating IEEE-754 drift, integer calendar math (`calendars.py`), and ICMA Rule 251 period splitting (`daycount.py`).
- **Curve Bootstrapping:** `bootstrap_zero_curve` solves a 1D root `PV(z) - 1 = 0` per sparse par-bond node under the target interpolator (`LOG_LINEAR_DF` or `LINEAR_ZERO`), guaranteeing exact par re-pricing.
- **Batch Engine:** Encodes dates via branchless integer civil-calendar transforms in NumPy and processes 25,000-bond chunks, bounding memory while matching `Decimal`.
- **Elasticity Module:** Fits `ln(Q) = alpha + beta * ln(P)` with Student-$t$ 95% CIs (Simpson integration + bisection) and suppresses `P* = c * beta / (1 + beta)` unless `c > 0`, `ci_95_high < -1`, and `P*` lies near observed prices.

## 5. Invariants, Concurrency & Edge Conditions
Verified invariants (`pytest` + 60-example `Hypothesis` fuzzing):
- `dirty_price == clean_price + accrued_interest`; price strictly falls as yield rises.
- `price -> solve_ytm -> price` round-trips within `1e-9`; par bond on coupon date prices at par with zero accrued.
- Stateless, deterministic execution yields identical repeated outputs.
- Edge tests: Feb 29 leap-day EOM, zero-coupon `ACT/ACT ICMA`, negative yields (`-2%`), `SolverConvergenceError`, and `StaleMarketDataError`.

## 6. Empirical Benchmarks & Performance Metrics
Measured locally on Windows (`12th Gen Intel Core i5-1235U`, 10 cores / 12 threads, `15.68 GB` RAM, Python `3.12.16`, NumPy `2.5.5`):
- **Reference Parity:** Excel `PRICE` (`2008-02-15` to `2017-11-15`, `5.75%` cpn, `6.5%` ytm, `30/360`) = `94.63436162` exact; Z-spread round-trip `125.0000 bps`.
- **Single-Bond Decimal Latency (500 runs, 10Y semiannual):** `p50 = 1110.0 us`, `p95 = 1444.5 us`, `p99 = 1921.9 us`, `mean = 1124.2 us`.
- **100k Batch Benchmark (3 runs, 6 day counts):** median `1.9712 s` (`50,731 bonds/sec`) vs scalar `Decimal` (`1,022 bonds/sec`) -> **`49.6x` speedup**.
- **Batch Parity (1,000 bonds):** `max |clean_err| = 5.684e-13`, `max |dv01_err| = 6.661e-16` (tolerance `<= 1e-7`).
- **Synthetic Elasticity (`SYNTHETIC_SEEDED_DATA`, `n=200`):** Elastic (`c=55`): `epsilon = -1.5211`, 95% CI `[-1.7692, -1.2731]`, `P* = 160.5436`; Inelastic: `epsilon = -0.6458`, `P* = None`.
- **Environment Note:** `32/32` tests and benchmarks passed locally in Python 3.12; Docker Desktop could not start locally because WSL2 is not installed on this Windows host.

## 7. Trade-Off Analysis & Scalability Limits
`Decimal` trades ~10x scalar speed for exactness, while chunked NumPy routes exotic amortizations to single-bond fallback for `49.6x` batch throughput. At 10x scale (1M bonds, ~20s single-process), bottlenecks are Python loops over `max_periods` and single-core execution; remediation is compiling the inner loop in Cython/Numba and sharding chunks across `ProcessPoolExecutor` workers.

## 8. AI Assistance Audit Log (Mandatory)
- **Utilities Used:** Gemini (Antigravity coding assistant).
- **Bugs Fixed (`AI_LOG.md`):**
  1. *Sparse Par-Bond Drift:* Sequential substitution extrapolated intermediate tenors, causing `2.0Y` re-pricing error (`9.77e-5`); fixed via interpolator-consistent 1D root-finding.
  2. *Zero-Coupon ICMA Crash:* Hypothesis caught missing ICMA reference periods when `frequency=0`; fixed in `pricing.py` and `batch.py`.
