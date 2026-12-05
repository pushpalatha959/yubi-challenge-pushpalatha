"""Vectorised NumPy batch pricing engine for 100,000+ bonds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Sequence

import numpy as np

from bond_engine.calendars import BusinessDayConvention
from bond_engine.daycount import DayCountConvention
from bond_engine.models import BondTermSheet
from bond_engine.pricing import price_bond_from_yield

_EPOCH_ORDINAL = date(1970, 1, 1).toordinal()

DAY_COUNT_TO_CODE: dict[DayCountConvention, int] = {
    DayCountConvention.THIRTY_360_US: 0,
    DayCountConvention.THIRTY_E_360: 1,
    DayCountConvention.ACT_360: 2,
    DayCountConvention.ACT_365F: 3,
    DayCountConvention.ACT_ACT_ISDA: 4,
    DayCountConvention.ACT_ACT_ICMA: 5,
}


@dataclass(frozen=True)
class BatchBondInputs:
    """Columnar NumPy arrays describing N bonds for vectorised pricing."""

    face_value: np.ndarray        # float64 (N,)
    coupon_rate: np.ndarray       # float64 (N,)
    frequency: np.ndarray         # int32   (N,) in {0, 1, 2, 4, 12}
    issue_days: np.ndarray        # int32   (N,) days since 1970-01-01
    settlement_days: np.ndarray   # int32   (N,) days since 1970-01-01
    maturity_days: np.ndarray     # int32   (N,) days since 1970-01-01
    day_count_code: np.ndarray    # int32   (N,) mapped via DAY_COUNT_TO_CODE
    redemption_value: np.ndarray  # float64 (N,)
    end_of_month: np.ndarray      # bool    (N,)
    ytm: np.ndarray               # float64 (N,)

    def __len__(self) -> int:
        return int(self.face_value.shape[0])


@dataclass(frozen=True)
class BatchPricingResult:
    """Vectorised pricing and risk output arrays matching single-bond definitions."""

    clean_price: np.ndarray
    dirty_price: np.ndarray
    accrued_interest: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray


def _days_from_civil(y: np.ndarray, m: np.ndarray, d: np.ndarray) -> np.ndarray:
    y_adj = y - (m <= 2).astype(np.int32)
    era = np.floor_divide(y_adj, 400)
    yoe = y_adj - era * 400
    doy = (153 * (m + np.where(m > 2, -3, 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


def _civil_from_days(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z = z.astype(np.int64) + 719468
    era = np.floor_divide(z, 146097)
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + np.where(mp < 10, 3, -9)
    y = y + (m <= 2).astype(np.int64)
    return y.astype(np.int32), m.astype(np.int32), d.astype(np.int32)


def _is_leap_year_vec(y: np.ndarray) -> np.ndarray:
    return ((y % 4 == 0) & (y % 100 != 0)) | (y % 400 == 0)


def _last_day_of_month_vec(y: np.ndarray, m: np.ndarray) -> np.ndarray:
    base = np.array([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int32)
    ld = base[m]
    return np.where((m == 2) & _is_leap_year_vec(y), 29, ld)


def _add_months_days_vec(
    base_days: np.ndarray,
    months: np.ndarray,
    preserve_eom: np.ndarray,
) -> np.ndarray:
    y, m, d = _civil_from_days(base_days)
    is_eom = d == _last_day_of_month_vec(y, m)
    total_m = y * 12 + (m - 1) + months
    ty = np.floor_divide(total_m, 12)
    tm = (total_m - ty * 12) + 1
    max_d = _last_day_of_month_vec(ty, tm)
    td = np.where(preserve_eom & is_eom, max_d, np.minimum(d, max_d))
    return _days_from_civil(ty, tm, td).astype(np.int32)


def _year_fraction_vec(
    start_days: np.ndarray,
    end_days: np.ndarray,
    dc_code: np.ndarray,
    frequency: np.ndarray,
) -> np.ndarray:
    """Vectorised exact year fraction for regular/stub periods matching daycount.py."""
    yf = np.zeros(start_days.shape, dtype=np.float64)
    valid = end_days > start_days
    if not np.any(valid):
        return yf

    s_y, s_m, s_d = _civil_from_days(start_days)
    e_y, e_m, e_d = _civil_from_days(end_days)
    act_days = (end_days - start_days).astype(np.float64)

    # 0: 30/360 US
    m0 = valid & (dc_code == 0)
    if np.any(m0):
        s_last_feb = (s_m == 2) & (s_d == np.where(_is_leap_year_vec(s_y), 29, 28))
        e_last_feb = (e_m == 2) & (e_d == np.where(_is_leap_year_vec(e_y), 29, 28))
        d1 = np.where(s_last_feb | (s_d == 31), 30, s_d)
        d2 = np.where((s_last_feb & e_last_feb) | ((e_d == 31) & (d1 >= 30)), 30, e_d)
        yf = np.where(m0, (360 * (e_y - s_y) + 30 * (e_m - s_m) + (d2 - d1)) / 360.0, yf)

    # 1: 30E/360
    m1 = valid & (dc_code == 1)
    if np.any(m1):
        d1 = np.where(s_d == 31, 30, s_d)
        d2 = np.where(e_d == 31, 30, e_d)
        yf = np.where(m1, (360 * (e_y - s_y) + 30 * (e_m - s_m) + (d2 - d1)) / 360.0, yf)

    # 2: ACT/360
    m2 = valid & (dc_code == 2)
    if np.any(m2):
        yf = np.where(m2, act_days / 360.0, yf)

    # 3: ACT/365F
    m3 = valid & (dc_code == 3)
    if np.any(m3):
        yf = np.where(m3, act_days / 365.0, yf)

    # 4: ACT/ACT ISDA
    m4 = valid & (dc_code == 4)
    if np.any(m4):
        diy_s = np.where(_is_leap_year_vec(s_y), 366.0, 365.0)
        diy_e = np.where(_is_leap_year_vec(e_y), 366.0, 365.0)
        same_yr = s_y == e_y
        jan1_next = _days_from_civil(s_y + 1, np.ones_like(s_m), np.ones_like(s_d))
        jan1_end = _days_from_civil(e_y, np.ones_like(e_m), np.ones_like(e_d))
        val_same = act_days / diy_s
        val_diff = (
            (jan1_next - start_days) / diy_s
            + np.maximum(0, e_y - s_y - 1).astype(np.float64)
            + (end_days - jan1_end) / diy_e
        )
        yf = np.where(m4, np.where(same_yr, val_same, val_diff), yf)

    # 5: ACT/ACT ICMA (caller provides ref period via helper for stubs/accrued; default full = 1/freq)
    m5 = valid & (dc_code == 5)
    if np.any(m5):
        safe_f = np.maximum(frequency, 1).astype(np.float64)
        yf = np.where(m5, 1.0 / safe_f, yf)

    return yf


def _icma_subperiod_yf_vec(
    start_days: np.ndarray,
    end_days: np.ndarray,
    ref_start: np.ndarray,
    ref_end: np.ndarray,
    frequency: np.ndarray,
    preserve_eom: np.ndarray,
) -> np.ndarray:
    """Vectorised ACT/ACT ICMA sub-period fraction (supports regular and front stubs)."""
    act = np.maximum(0, end_days - start_days).astype(np.float64)
    step_m = 12 // np.maximum(frequency, 1)
    notional_end = _add_months_days_vec(ref_start, step_m, preserve_eom)
    is_reg = ref_end == notional_end
    notional_start = _add_months_days_vec(ref_end, -step_m, preserve_eom)
    denom_days = np.where(is_reg, ref_end - ref_start, ref_end - notional_start).astype(np.float64)
    return act / (np.maximum(frequency, 1).astype(np.float64) * np.maximum(denom_days, 1.0))


def _price_batch_chunk(inputs: BatchBondInputs, s: int, e: int) -> BatchPricingResult:
    """Price a slice [s:e] of BatchBondInputs cleanly with bounded memory."""
    face = inputs.face_value[s:e]
    c_rate = inputs.coupon_rate[s:e]
    freq = inputs.frequency[s:e]
    issue = inputs.issue_days[s:e]
    settle = inputs.settlement_days[s:e]
    mat = inputs.maturity_days[s:e]
    dc = inputs.day_count_code[s:e]
    redemp = inputs.redemption_value[s:e]
    eom = inputs.end_of_month[s:e]
    ytm = inputs.ytm[s:e]

    n = face.shape[0]
    is_zero = freq == 0
    comp_freq = np.where(is_zero, 2, freq).astype(np.float64)
    one_plus_r = 1.0 + ytm / comp_freq
    if np.any(one_plus_r <= 0.0):
        raise ValueError("Batch contains yield <= -comp_freq")

    step_m = np.where(is_zero, 0, 12 // np.maximum(freq, 1)).astype(np.int32)
    mat_y, mat_m, mat_d = _civil_from_days(mat)
    mat_is_eom = mat_d == _last_day_of_month_vec(mat_y, mat_m)
    preserve_eom = eom & mat_is_eom

    # Locate current period p_0 containing settlement_date by stepping backward from maturity
    # Max periods across portfolio in this chunk:
    # Step backward from maturity until prev_boundary <= settle to locate remaining count M_i
    # First find maximum remaining periods in chunk
    approx_years = np.maximum(1.0, (mat - settle) / 365.0)
    max_periods = int(np.max(np.where(is_zero, 1, np.ceil(approx_years * np.maximum(freq, 1)) + 3)))

    # Build backward remaining boundaries: boundary_end[k] is end of remaining period k (from maturity backward)
    # Easier and clean: step backward from maturity in reverse order, storing remaining periods from maturity -> settle.
    # For zero-coupon, remaining has 1 period: [issue, maturity].
    rem_starts = np.empty((n, max_periods), dtype=np.int32)
    rem_ends = np.empty((n, max_periods), dtype=np.int32)
    rem_active = np.zeros((n, max_periods), dtype=bool)

    cur_end = mat.copy()
    done = np.zeros(n, dtype=bool)

    # Walk backward from maturity; stop when cur_start <= settle (or cur_start <= issue)
    for k in range(max_periods):
        active_k = ~done
        if not np.any(active_k):
            break
        raw_prev = np.where(
            is_zero,
            issue,
            _add_months_days_vec(mat, -(k + 1) * step_m, preserve_eom),
        )
        cur_start = np.maximum(raw_prev, issue)
        rem_starts[:, k] = cur_start
        rem_ends[:, k] = cur_end
        rem_active[:, k] = active_k

        # Finished if this period covers settle (cur_start <= settle) or reached issue
        hit_settle = (cur_start <= settle) | is_zero
        done = done | hit_settle
        cur_end = cur_start

    # Notice column k=0 is maturity period, and the LAST active column per row is p_0 (containing settle)!
    # Let num_rem be number of remaining periods per row.
    num_rem = np.sum(rem_active, axis=1)  # >= 1
    p0_col = num_rem - 1
    rows = np.arange(n)

    p0_start = rem_starts[rows, p0_col]
    p0_end = rem_ends[rows, p0_col]
    # Check if p0 is a front stub: its raw backward step fell strictly before issue
    raw_p0_prev = np.where(
        is_zero,
        issue,
        _add_months_days_vec(mat, -num_rem * step_m, preserve_eom),
    )
    p0_is_stub = (~is_zero) & (p0_start == issue) & (raw_p0_prev < issue)

    # Accrued interest & tau_0
    no_accrual = is_zero | (c_rate == 0.0) | (settle <= p0_start)
    # Year fraction of [p0_start, settle]
    acc_yf = np.where(
        dc == 5,
        _icma_subperiod_yf_vec(p0_start, settle, p0_start, p0_end, freq, preserve_eom),
        _year_fraction_vec(p0_start, settle, dc, freq),
    )
    accrued = np.where(no_accrual, 0.0, face * c_rate * acc_yf)

    # Year fraction of [p0_start, p0_end]
    p0_yf = np.where(
        (dc == 5) & p0_is_stub,
        _icma_subperiod_yf_vec(p0_start, p0_end, p0_start, p0_end, freq, preserve_eom),
        _year_fraction_vec(p0_start, p0_end, dc, freq),
    )

    # tau_0 in compounding periods
    rem_yf_icma = _icma_subperiod_yf_vec(settle, p0_end, p0_start, p0_end, freq, preserve_eom)
    rem_yf_std = _year_fraction_vec(settle, p0_end, dc, freq)
    tau0_zero = _year_fraction_vec(settle, mat, dc, freq) * 2.0

    # Handle zero-coupon bonds with ACT/ACT ICMA by walking semiannual notional periods backward from maturity
    zero_icma_mask = is_zero & (dc == 5)
    if np.any(zero_icma_mask):
        zi_idx = np.where(zero_icma_mask)[0]
        zi_settle = settle[zi_idx]
        zi_mat = mat[zi_idx]
        zi_eom = preserve_eom[zi_idx]
        zi_yf = np.zeros(zi_idx.shape[0], dtype=np.float64)
        cur_b_end = zi_mat.copy()
        step6 = np.full(zi_idx.shape[0], 6, dtype=np.int32)
        while np.any(cur_b_end > zi_settle):
            cur_b_start = _add_months_days_vec(cur_b_end, -step6, zi_eom)
            seg_s = np.maximum(zi_settle, cur_b_start)
            seg_e = np.minimum(zi_mat, cur_b_end)
            seg_days = np.maximum(0, seg_e - seg_s).astype(np.float64)
            denom = 2.0 * np.maximum(1, cur_b_end - cur_b_start).astype(np.float64)
            zi_yf += np.where(cur_b_end > zi_settle, seg_days / denom, 0.0)
            cur_b_end = cur_b_start
        tau0_zero[zi_idx] = zi_yf * 2.0

    tau0_icma = np.where(
        settle <= p0_start,
        np.where(p0_is_stub, p0_yf * comp_freq, 1.0),
        rem_yf_icma * comp_freq,
    )
    tau0_std = np.where(
        settle <= p0_start,
        np.where(p0_is_stub, p0_yf * comp_freq, 1.0),
        np.where(
            p0_yf > 0.0,
            (rem_yf_std / p0_yf) * np.where(p0_is_stub, p0_yf * comp_freq, 1.0),
            0.0,
        ),
    )
    tau_0 = np.where(is_zero, tau0_zero, np.where(dc == 5, tau0_icma, tau0_std))

    # Now accumulate PV, weighted_t, conv_sum over active periods from p0 forward to maturity.
    # For row i, period index in forward order is j = num_rem[i] - 1 - k (so k = p0_col is j=0, k=0 is j=num_rem-1).
    # Exponents n_k: at p0 (k == p0_col), exponent is tau_0; for each subsequent regular period, +1.0!
    dirty = np.zeros(n, dtype=np.float64)
    weighted_t = np.zeros(n, dtype=np.float64)
    conv_sum = np.zeros(n, dtype=np.float64)

    for k in range(max_periods):
        act = rem_active[:, k]
        if not np.any(act):
            continue
        # Forward index from p0: j_from_p0 = (num_rem - 1) - k
        j_from_p0 = (num_rem - 1) - k
        is_p0 = k == p0_col
        is_mat = k == 0

        # Year fraction for period k
        p_s = rem_starts[:, k]
        p_e = rem_ends[:, k]
        yf_k = np.where(
            is_p0,
            p0_yf,
            _year_fraction_vec(p_s, p_e, dc, freq),
        )
        cpn_k = np.where(is_zero | (c_rate == 0.0), 0.0, face * c_rate * yf_k)
        prin_k = np.where(is_mat, redemp, 0.0)
        cf_k = cpn_k + prin_k

        n_k = tau_0 + j_from_p0.astype(np.float64)
        t_k = n_k / comp_freq
        df_k = np.power(one_plus_r, -n_k)
        pv_k = np.where(act, cf_k * df_k, 0.0)

        dirty += pv_k
        weighted_t += t_k * pv_k
        conv_sum += t_k * (t_k + 1.0 / comp_freq) * pv_k

    clean = dirty - accrued
    mac_dur = weighted_t / dirty
    mod_dur = mac_dur / one_plus_r
    convexity = conv_sum / (dirty * one_plus_r * one_plus_r)
    dv01 = dirty * mod_dur * 0.0001

    return BatchPricingResult(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
    )


def price_batch_vectorised(
    inputs: BatchBondInputs,
    *,
    chunk_size: int = 25_000,
) -> BatchPricingResult:
    """Price N bonds using vectorised NumPy arrays in bounded-memory chunks."""
    n = len(inputs)
    if n == 0:
        empty = np.array([], dtype=np.float64)
        return BatchPricingResult(empty, empty, empty, empty, empty, empty, empty)

    clean = np.empty(n, dtype=np.float64)
    dirty = np.empty(n, dtype=np.float64)
    accrued = np.empty(n, dtype=np.float64)
    mac_dur = np.empty(n, dtype=np.float64)
    mod_dur = np.empty(n, dtype=np.float64)
    convexity = np.empty(n, dtype=np.float64)
    dv01 = np.empty(n, dtype=np.float64)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        res = _price_batch_chunk(inputs, start, end)
        clean[start:end] = res.clean_price
        dirty[start:end] = res.dirty_price
        accrued[start:end] = res.accrued_interest
        mac_dur[start:end] = res.macaulay_duration
        mod_dur[start:end] = res.modified_duration
        convexity[start:end] = res.convexity
        dv01[start:end] = res.dv01

    return BatchPricingResult(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
    )


def term_sheets_to_batch_inputs(
    bonds: Sequence[BondTermSheet],
    ytms: Sequence[Decimal | float],
) -> tuple[BatchBondInputs, list[int]]:
    """Convert BondTermSheets into BatchBondInputs plus indices requiring single-bond fallback.

    Bonds with explicit amortization schedules, custom stubs, or non-UNADJUSTED business-day
    conventions are flagged in fallback_indices so full schedule parity is preserved.
    """
    n = len(bonds)
    if len(ytms) != n:
        raise ValueError("bonds and ytms must have identical length")

    vec_indices: list[int] = []
    fallback_indices: list[int] = []
    for i, b in enumerate(bonds):
        if (
            b.amortization_schedule
            or b.business_day_convention != BusinessDayConvention.UNADJUSTED
            or b.first_coupon_date is not None
            or b.penultimate_coupon_date is not None
            or b.stub_type.value not in ("AUTO", "SHORT_FRONT")
        ):
            fallback_indices.append(i)
        else:
            vec_indices.append(i)

    m = len(vec_indices)
    face = np.empty(m, dtype=np.float64)
    c_rate = np.empty(m, dtype=np.float64)
    freq = np.empty(m, dtype=np.int32)
    issue = np.empty(m, dtype=np.int32)
    settle = np.empty(m, dtype=np.int32)
    mat = np.empty(m, dtype=np.int32)
    dc = np.empty(m, dtype=np.int32)
    redemp = np.empty(m, dtype=np.float64)
    eom = np.empty(m, dtype=bool)
    ytm_arr = np.empty(m, dtype=np.float64)

    for j, idx in enumerate(vec_indices):
        b = bonds[idx]
        face[j] = float(b.face_value)
        c_rate[j] = float(b.coupon_rate)
        freq[j] = b.frequency
        issue[j] = b.issue_date.toordinal() - _EPOCH_ORDINAL
        settle[j] = b.settlement_date.toordinal() - _EPOCH_ORDINAL
        mat[j] = b.maturity_date.toordinal() - _EPOCH_ORDINAL
        dc[j] = DAY_COUNT_TO_CODE[b.day_count]
        redemp[j] = float(b.effective_redemption_value)
        eom[j] = b.end_of_month
        ytm_arr[j] = float(ytms[idx])

    return (
        BatchBondInputs(
            face_value=face,
            coupon_rate=c_rate,
            frequency=freq,
            issue_days=issue,
            settlement_days=settle,
            maturity_days=mat,
            day_count_code=dc,
            redemption_value=redemp,
            end_of_month=eom,
            ytm=ytm_arr,
        ),
        fallback_indices,
    )


def price_bonds_batch(
    bonds: Sequence[BondTermSheet],
    ytms: Sequence[Decimal | float],
) -> BatchPricingResult:
    """Price arbitrary BondTermSheets via vectorised NumPy + exact fallback for exotic schedules."""
    n = len(bonds)
    if n == 0:
        empty = np.array([], dtype=np.float64)
        return BatchPricingResult(empty, empty, empty, empty, empty, empty, empty)

    inputs, fallback_idx = term_sheets_to_batch_inputs(bonds, ytms)
    vec_res = price_batch_vectorised(inputs)

    if not fallback_idx:
        return vec_res

    clean = np.empty(n, dtype=np.float64)
    dirty = np.empty(n, dtype=np.float64)
    accrued = np.empty(n, dtype=np.float64)
    mac_dur = np.empty(n, dtype=np.float64)
    mod_dur = np.empty(n, dtype=np.float64)
    convexity = np.empty(n, dtype=np.float64)
    dv01 = np.empty(n, dtype=np.float64)

    fb_set = set(fallback_idx)
    vec_pos = 0
    for i in range(n):
        if i in fb_set:
            res = price_bond_from_yield(bonds[i], Decimal(str(ytms[i])), round_output=False)
            clean[i] = float(res.clean_price)
            dirty[i] = float(res.dirty_price)
            accrued[i] = float(res.accrued_interest)
            mac_dur[i] = float(res.macaulay_duration)
            mod_dur[i] = float(res.modified_duration)
            convexity[i] = float(res.convexity)
            dv01[i] = float(res.dv01)
        else:
            clean[i] = vec_res.clean_price[vec_pos]
            dirty[i] = vec_res.dirty_price[vec_pos]
            accrued[i] = vec_res.accrued_interest[vec_pos]
            mac_dur[i] = vec_res.macaulay_duration[vec_pos]
            mod_dur[i] = vec_res.modified_duration[vec_pos]
            convexity[i] = vec_res.convexity[vec_pos]
            dv01[i] = vec_res.dv01[vec_pos]
            vec_pos += 1

    return BatchPricingResult(
        clean_price=clean,
        dirty_price=dirty,
        accrued_interest=accrued,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
    )
