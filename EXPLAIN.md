# Plain-English Guide: Math, Design Decisions & 20 Interview Q&As

## 1. How the Math Works (Simple Explanation)

### Clean Price, Dirty Price & Accrued Interest
- **Dirty Price (Full Price)** is the actual cash amount a buyer pays on the settlement date: the present value of all future coupons and principal repayments discounted at the yield-to-maturity (`y`).
- **Accrued Interest** is the seller's earned share of the current coupon since the last coupon date:
  $$\text{Accrued} = \text{Outstanding Principal} \times \text{Coupon Rate} \times \text{YearFraction}(\text{PrevCoupon}, \text{Settlement})$$
- **Clean Price** is the quoted market price:
  $$\text{Clean Price} = \text{Dirty Price} - \text{Accrued Interest}$$
  Markets quote clean price so the bond's price doesn't artificially jump up every day as interest accrues and crash on each coupon date.

### The 6 Day-Count Conventions
1. **30/360 US:** Treats every month as 30 days and every year as 360 days, with US end-of-February and 31st-day adjustment rules (used by US corporate bonds and Excel `PRICE`).
2. **30E/360 (Eurobond):** Simply caps day 31 to 30 on both start and end dates.
3. **ACT/360:** Exact calendar days divided by 360 (common in money markets).
4. **ACT/365F:** Exact calendar days divided by a fixed 365 (even in leap years).
5. **ACT/ACT ISDA:** Splits the period at Jan 1 boundaries and divides each slice by 366 (if leap year) or 365 (if non-leap year).
6. **ACT/ACT ICMA:** Divides actual accrued days by `frequency * days_in_notional_coupon_period`, ensuring every regular coupon pays exactly `coupon_rate / frequency`.

### Pricing & Yield-to-Maturity (YTM)
With compounding frequency `f` and period exponents `n_k` from settlement to each future cash flow `CF_k`:
$$P_{\text{dirty}}(y) = \sum_{k} \frac{CF_k}{(1 + y/f)^{n_k}}$$
To invert price back to YTM (`solve_ytm_from_price`), we solve `P_dirty(y) - Target = 0`. Since `P_dirty(y)` is strictly decreasing and convex for `y > -f`, **Newton-Raphson** (`y_new = y - f(y)/f'(y)`) converges quadratically in ~6 steps, while **bisection fallback** guarantees we never overshoot outside the valid bracket `[lo, hi]` even for negative yields or steep discounts.

### Duration, Convexity & DV01
Let `t_k = n_k / f` (years) and `PV_k = CF_k / (1 + y/f)^{n_k}`:
- **Macaulay Duration:** Weighted average time to cash flows: `sum(t_k * PV_k) / P_dirty`.
- **Modified Duration:** Percentage price drop per +1.00 (100%) yield rise: `D_Mac / (1 + y/f)`.
- **Convexity:** Curvature (second derivative `P''(y) / P_dirty`), capturing why prices rise faster when yields fall than they fall when yields rise.
- **DV01:** Dollar price change for a 1 basis point (`0.0001`) yield move: `P_dirty * D_Mod * 0.0001`.

### Zero-Curve Bootstrapping & Z-Spread
- Deposits give `DF(T) = 1 / (1 + r * T)`.
- Par bonds give `1 = sum_{j < N} (c/f) * DF(t_j) + (1 + c/f) * DF(T)`. When tenors have gaps (e.g., 2Y to 5Y), intermediate `t_j` values depend on the final node `DF(T)` via interpolation (`LOG_LINEAR_DF` or `LINEAR_ZERO`), so we solve a 1D root `PV(z) - 1 = 0` per tenor.
- **Spread over curve / Z-spread:** Multiplies curve discount factors by `exp(-s * t_k)` where `s = spread_bps / 10000`.

### Price Elasticity of Demand (Commercial, Not Rate Risk)
On seeded synthetic order data (`SYNTHETIC_SEEDED_DATA`), we fit:
$$\ln(Q_i) = \alpha + \beta \ln(P_i) + \varepsilon_i$$
Here `beta` is the constant price elasticity of demand (`% change in order quantity / % change in offer price`). With marginal funding/issuance cost `c > 0`, net proceeds `(P - c) * A * P^beta` peak at `P* = c * beta / (1 + beta)` **only when** `c > 0`, demand is strictly elastic (`95% CI upper bound < -1`), and `P*` is near observed prices. Otherwise `P*` is suppressed.

---

## 2. Key Design Decisions & Why

1. **Dual Engine (`Decimal` + NumPy):** `float64` loses ~1e-16 per operation and can drift on rounding boundaries, whereas 28-digit `Decimal` with explicit `ROUND_HALF_EVEN` gives exact financial auditability (`94.63436162` exact match to Excel `PRICE`). For 100,000 bonds, chunked NumPy (`25,000` rows/chunk) achieves ~50x speedup while staying within `5.7e-13` of `Decimal`.
2. **Algorithmic Holiday Calendars:** Computing Good Friday/Easter, US observed holidays, and Indian fixed holidays by rule works for any year (1900–9999) with zero hardcoded lookup tables.
3. **Branchless NumPy Calendar Math:** Using Howard Hinnant's integer civil-date formulas in `batch.py` lets NumPy generate schedules and day counts across 100,000 bonds without Python `datetime` loops.
4. **No Heavy SciPy Dependency:** Implementing exact Student-$t$ CDF integration + bisection in 25 lines keeps Docker builds fast and dependencies minimal.

---

## 3. 20 Likely Interview Questions & Answers

1. **Why use `Decimal` for single bonds instead of `float64`?**  
   Binary floating point cannot represent `0.1` or `0.0575` exactly and drifts on banker's rounding (`ROUND_HALF_EVEN`). `Decimal` guarantees deterministic, penny-accurate accounting.
2. **How do you still price 100,000 bonds in ~2 seconds if `Decimal` is slow?**  
   By separating the single-bond legal engine from the vectorised NumPy batch engine (`batch.py`), which computes exact day counts and schedules using integer arrays in 25k chunks, achieving 50,731 bonds/sec and `5.68e-13` max parity error against `Decimal`.
3. **What happens if a batch contains an amortizing bond or custom holiday adjustment?**  
   `term_sheets_to_batch_inputs` automatically routes exotic schedules (custom amortization, back stubs, non-`UNADJUSTED` conventions) to the exact single-bond engine while vectorising the rest.
4. **Why did you need a 64-digit context inside `round_decimal`?**  
   `Decimal.quantize(Decimal("1e-8"))` fails with `InvalidOperation` under the default 28-digit context whenever a number has >20 integer digits (e.g., extreme notionals or prices). A local 64-digit context prevents overflow.
5. **Explain the difference between `30/360 US` and `30E/360`.**  
   In `30/360 US`, end-of-February dates convert to 30, and `d2=31` becomes 30 only if `d1 >= 30`. In `30E/360`, any `31` becomes `30` independently, and February is left as 28/29.
6. **Why does `ACT/ACT ICMA` require reference period dates?**  
   Because ICMA divides actual days by `frequency * days_in_notional_period`. Without the coupon period's start/end dates (e.g. 181 vs 184 days in a half-year), you cannot compute the denominator.
7. **How does your schedule generator avoid End-of-Month (EOM) drift?**  
   Instead of stepping month-by-month from `Feb 28` (`28 -> 28 -> 28`), `add_months` always multiplies `-k * step_months` from the maturity anchor with `preserve_eom=True`, keeping `Aug 31` / `Feb 28` / `Feb 29` exact.
8. **Why combine Newton-Raphson with bisection for YTM?**  
   Pure Newton can step out of domain (`y <= -f`) or diverge on flat/extreme curves. Maintaining a verified bracket `[lo, hi]` and falling back to midpoint bisection guarantees convergence.
9. **Can a bond have a negative YTM? How does your solver handle it?**  
   Yes—when clean price exceeds undiscounted remaining coupons + par (`price > par` on zero-coupon or low-coupon bonds). Our bracket expands cleanly down to `-f + 0.001` (`-199.9%` semiannual).
10. **When does your YTM solver raise `SolverConvergenceError`?**  
    When `target_dirty <= 0`, when target price exceeds the practical lower yield limit, or if `max_iterations` is exhausted before meeting tolerance `1e-12`.
11. **What bug did you catch in zero-curve bootstrapping?**  
    Naive sequential bootstrapping extrapolated intermediate coupon dates (like `1.5Y` during `2Y` solve) flatly, then later interpolated `[1Y, 2Y]`, causing `9.77e-5` par re-pricing error. Solving a 1D root consistent with the interpolator eliminated the error.
12. **Why choose `LOG_LINEAR_DF` as the default curve interpolation?**  
    Log-linear interpolation on discount factors corresponds to piecewise-constant forward rates, guaranteeing strictly positive discount factors and smooth forward behavior.
13. **How do you prevent stale or toxic market data from corrupting prices?**  
    `validate_market_quotes` rejects empty lists, duplicate tenors, quotes older than `max_age`, future-dated quotes, and quotes whose bootstrapped discount factors are `<= 0` (arbitrage).
14. **What is the difference between Modified Duration and DV01?**  
    Modified Duration is a *relative* percentage sensitivity (`-(1/P) dP/dy`), whereas DV01 is an *absolute* currency sensitivity for a 1 bp shift (`P * ModDur * 1e-4`).
15. **How did you verify your analytical duration, convexity, and DV01 formulas?**  
    Against central finite-difference price bumps (`y +/- 1 bp`) across positive and negative yields in `tests/test_pricing_and_curve.py`.
16. **How is Price Elasticity of Demand different from Bond Duration?**  
    Duration measures how a bond's *fair value* responds to interest-rate changes (`dP/dy`). Demand elasticity (`beta` in `ln(Q) = alpha + beta * ln(P)`) measures how *investor order volume* responds to the offer price. Mixing them is a financial error.
17. **Why do you suppress `P*` when `marginal_cost` is missing or `elasticity >= -1`?**  
    Under constant-elasticity log-log demand `Q = A * P^beta`, gross revenue `P * Q = A * P^(1 + beta)` has zero interior maximum—it goes to infinity as `P -> inf` (if `beta > -1`) or `P -> 0` (if `beta < -1`). Only with `c > 0` and `95% CI upper bound < -1` does `P* = c * beta / (1 + beta)` exist as a valid interior maximum.
18. **How do you compute 95% Student-$t$ confidence intervals without SciPy?**  
    We compute the Student-$t$ CDF via composite Simpson integration of the exact log-gamma PDF and bisect for `t_{0.975, df}`, verified against published $t$-tables to `1e-5`.
19. **How would you scale the batch pricer from 100k to 10M bonds?**  
    Compile the inner period loop with Numba/Cython to remove Python per-period loop overhead, shard portfolios across worker processes (`ProcessPoolExecutor`), and store input portfolios in columnar Arrow/Parquet rather than Pydantic objects.
20. **How did property-based testing (Hypothesis) help beyond unit tests?**  
    Unit tests only checked known examples; Hypothesis generated random combinations and immediately exposed a real crash on zero-coupon (`frequency=0`) bonds paired with `ACT/ACT ICMA`.
