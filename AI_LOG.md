# AI Assistance Audit Log

This log records real mistakes, flawed assumptions, or bugs encountered during construction, how they were detected, and how they were fixed.

- **LLM Engines / Utilities Used**: Gemini (Antigravity coding assistant).
- **Incident 1 — Sparse Par-Bond Curve Bootstrapping Inconsistency**:
  - *What happened*: In Stage 3 (`src/bond_engine/curve.py`), the initial `bootstrap_zero_curve` implementation used naive sequential substitution, computing intermediate discount factors (e.g., `1.5Y` when bootstrapping `2.0Y` after `1.0Y`) via flat extrapolation from the previous node (`1.0Y`). Once the `2.0Y` node was appended, `ZeroCurve.discount_factor(1.5)` switched to interpolating between `1.0Y` and `2.0Y`, causing the `2.0Y` par bond to re-price at `0.99990234` instead of `1.00000000`.
  - *How detected*: Caught immediately by the Stage 3 par-bond re-pricing invariant check in `tests/test_pricing_and_curve.py` (`AssertionError: 0.00009765... < 1E-12`).
  - *Technical diagnosis & fix*: Replaced the naive sequential step for multi-period gaps `(T_prev, T_i]` with a safeguarded 1D Newton/bisection root-finder over `z(T_i)` that evaluates intermediate coupon discount factors `t_j in (T_prev, T_i)` using the exact target interpolator (`LOG_LINEAR_DF` or `LINEAR_ZERO`). Also corrected the non-convergence test case (`price=10000` has a valid root near `-120%` yield under semiannual compounding; replaced with `1e30` for bracket exhaustion).
- **Incident 2 — Zero-Coupon Bond with ACT/ACT ICMA Day Count**:
  - *What happened*: In Stage 4, `pricing.py` (`_period_exponents`) and `batch.py` (`tau0_zero`) assumed zero-coupon (`frequency=0`) bonds could call `year_fraction` without ICMA reference period arguments, raising `ValueError: ACT/ACT ICMA requires ref_start, ref_end, and frequency` and causing batch/single-bond divergence when `day_count == ACT/ACT ICMA`.
  - *How detected*: Caught by Hypothesis property-based fuzzing in `tests/test_properties_hypothesis.py` (`frequency=0, day_count=ACT/ACT ICMA`).
  - *Technical diagnosis & fix*: Passed `ref_start=first.ref_start`, `ref_end=first.ref_end`, `frequency=comp_freq` (`2`), `is_front_stub=True` in `pricing.py`, and added matching backward semiannual notional period accumulation in `batch.py` for `is_zero & (dc == 5)`.
