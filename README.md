# Yubi Engineering Campus Challenge — Problem 1: High-Precision Bond Pricing Engine

Deterministic, high-throughput fixed-income pricing engine built in Python 3.12, FastAPI, NumPy, pytest, Hypothesis, and Docker.

## Architecture & Execution Flow

1. **Term-Sheet & Market-Data Validation (`src/bond_engine/models.py`)**: Strict Pydantic schemas parse JSON/CSV term sheets (`face_value`, `coupon_rate`, `frequency`, `issue/settlement/maturity` dates, `day_count`, `business_day_convention`, `holiday_calendar`, `redemption_value`, `amortization_schedule`) and reject invalid, non-finite, or inconsistent inputs.
2. **Calendars & Day-Count Conventions (`src/bond_engine/calendars.py`, `src/bond_engine/daycount.py`)**: Algorithmic holiday calendars (`NONE`, `WEEKEND_ONLY`, `US_SIFMA`, `TARGET`, `INDIA_RBI`) and business-day conventions (`UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING`). Supports all six day-count conventions (`30/360 US`, `30E/360`, `ACT/360`, `ACT/365F`, `ACT/ACT ISDA`, `ACT/ACT ICMA`) in 28-digit `Decimal` arithmetic.
3. **Cash-Flow Schedules (`src/bond_engine/schedule.py`)**: Handles regular periods, short/long front and back stubs, end-of-month (EOM) preservation, leap years, zero-coupon bonds, and declining-principal amortizing bonds.
4. **Pricing, Risk & YTM Solver (`src/bond_engine/pricing.py`)**: Computes accrued interest, dirty price, clean price, safeguarded Newton-Raphson + bisection YTM, Macaulay duration, modified duration, convexity, and DV01 with explicit `ROUND_HALF_EVEN` money/price rounding.
5. **Zero-Curve Bootstrapping & Spreads (`src/bond_engine/curve.py`)**: Bootstraps deposit, zero, and par-bond quotes using exact interpolator-consistent root finding (`LOG_LINEAR_DF` or `LINEAR_ZERO`), rejects stale/future/arbitrage quotes, and supports spread pricing and Z-spread solving.
6. **Vectorised 100k Batch Pricer (`src/bond_engine/batch.py`)**: NumPy columnar engine pricing 100,000 heterogeneous bonds in bounded-memory chunks with verified parity against the 28-digit `Decimal` engine (`<= 1e-7` tolerance).
7. **Price Elasticity of Demand (`src/bond_engine/elasticity.py`)**: Log-log OLS regression on explicitly labeled seeded synthetic order data (`SYNTHETIC_SEEDED_DATA`), reporting 95% Student-$t$ confidence intervals and suppressing invalid revenue-maximising prices. Strictly isolated from interest-rate sensitivity.
8. **Web UI & REST API (`src/bond_engine/api.py`, `src/bond_engine/static/index.html`)**: FastAPI app serving an interactive bond valuation, cash-flow, risk, curve, and synthetic elasticity UI.

## Quick Start (One-Command Evaluation)

### Using `make` (Docker)
```bash
make run   # Builds pinned Docker image, runs full pytest + Hypothesis suite, prices data/, prints 100k benchmark
make ui    # Starts FastAPI web UI on http://localhost:8000
```

### Plain Docker Commands (No `make` Required)
```bash
# Clean build, run tests, evaluate data/sample_bonds.csv, and run 100k benchmark:
docker build --no-cache -t yubi-bond-engine:latest .
docker run --rm yubi-bond-engine:latest

# Start interactive FastAPI web UI:
docker run --rm -p 8000:8000 yubi-bond-engine:latest \
  uvicorn bond_engine.api:app --host 0.0.0.0 --port 8000
```

### Local Python 3.12 Execution
```bash
pip install --no-deps -r requirements.lock
PYTHONPATH=src pytest -v
PYTHONPATH=src python -m benchmarks.run_all
PYTHONPATH=src uvicorn bond_engine.api:app --host 0.0.0.0 --port 8000
```

## Repository Structure

```text
├── README.md
├── SUBMISSION.md
├── AI_LOG.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── requirements.lock
├── src/bond_engine/
│   ├── api.py
│   ├── batch.py
│   ├── calendars.py
│   ├── curve.py
│   ├── daycount.py
│   ├── elasticity.py
│   ├── models.py
│   ├── pricing.py
│   ├── schedule.py
│   └── static/index.html
├── tests/
├── data/
│   ├── sample_bonds.csv
│   └── sample_market_quotes.json
└── benchmarks/
    └── run_all.py
```
