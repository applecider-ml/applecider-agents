"""Strictly causal exposure-level intra-night photometry features for fast transients."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

INTRANIGHT_FEATURE_KEYS = (
    "intranight_max_fade_mag_per_day",
    "intranight_max_rise_mag_per_day",
    "raw_max_fade_2sigma_mag_per_day",
    "raw_fade_max_snr",
    "g_r_2d_raw",
    "g_r_change_2d_raw",
)


def _round_finite(value: float | None, ndigits: int = 3) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return round(float(value), ndigits)


def extract_intranight_features(
    detections: np.ndarray | list[list[float]],
    t_cut: float | None = None,
    *,
    min_dt_days: float = 0.01,
    max_dt_days: float = 5.0,
) -> dict[str, float]:
    """Extract six causal exposure-level intra-night features strictly using ``t <= t_cut``.

    Parameters
    ----------
    detections : array-like of shape (N, 4)
        Columns ``(mjd, band_id, mag, magerr)`` where ``band_id`` is ``1`` (g),
        ``2`` (r), or ``3`` (i).
    t_cut : float | None
        Optional causal truncation epoch in the same units as column 0 (MJD or days).
    """
    arr = np.asarray(detections, dtype=np.float64).reshape(-1, 4)
    if len(arr) == 0:
        return {}
    valid = np.isfinite(arr).all(axis=1) & (arr[:, 3] > 0.0)
    arr = arr[valid]
    if t_cut is not None:
        arr = arr[arr[:, 0] <= float(t_cut)]
    if len(arr) == 0:
        return {}
    arr = arr[np.argsort(arr[:, 0])]

    fade3: float | None = None
    rise3: float | None = None
    fade2: float | None = None
    max_snr: float | None = None

    for band in (1, 2, 3):
        sub = arr[arr[:, 1] == band]
        n = len(sub)
        if n < 2:
            continue
        for i in range(n):
            ti, mi, ei = sub[i, 0], sub[i, 2], sub[i, 3]
            for j in range(i + 1, n):
                dt = sub[j, 0] - ti
                if dt < min_dt_days:
                    continue
                if dt > max_dt_days:
                    break
                dm = sub[j, 2] - mi  # positive = fading
                sig = math.hypot(ei, sub[j, 3])
                if sig <= 0.0:
                    continue
                snr = dm / sig
                if max_snr is None or snr > max_snr:
                    max_snr = snr
                if dm > 2.0 * sig:
                    rate = dm / dt
                    if fade2 is None or rate > fade2:
                        fade2 = rate
                if abs(dm) > 3.0 * sig:
                    if dm > 0.0:
                        rate = dm / dt
                        if fade3 is None or rate > fade3:
                            fade3 = rate
                    else:
                        rate = -dm / dt
                        if rise3 is None or rate > rise3:
                            rise3 = rate

    gg = arr[arr[:, 1] == 1]
    rr = arr[arr[:, 1] == 2]
    gr_raw: float | None = None
    gr_chg: float | None = None
    if len(gg) and len(rr):
        gr_raw = float(np.median(gg[:, 2]) - np.median(rr[:, 2]))
        rt, gt = rr[:, 0], gg[:, 0]
        idx = np.clip(np.searchsorted(rt, gt), 0, len(rt) - 1)
        idx_prev = np.clip(idx - 1, 0, len(rt) - 1)
        d1 = np.abs(rt[idx] - gt)
        d0 = np.abs(rt[idx_prev] - gt)
        best = np.where(d0 < d1, idx_prev, idx)
        dist = np.minimum(d0, d1)
        paired = dist <= 0.5
        if int(paired.sum()) >= 2:
            t_p = 0.5 * (gt[paired] + rt[best[paired]])
            c_p = gg[paired, 2] - rr[best[paired], 2]
            order = np.argsort(t_p)
            dt_c = float(t_p[order[-1]] - t_p[order[0]])
            if dt_c >= 0.25:
                gr_chg = float((c_p[order[-1]] - c_p[order[0]]) / dt_c)

    raw_out: dict[str, Any] = {
        "intranight_max_fade_mag_per_day": _round_finite(fade3, 3),
        "intranight_max_rise_mag_per_day": _round_finite(rise3, 3),
        "raw_max_fade_2sigma_mag_per_day": _round_finite(fade2, 3),
        "raw_fade_max_snr": _round_finite(max_snr, 2),
        "g_r_2d_raw": _round_finite(gr_raw, 3),
        "g_r_change_2d_raw": _round_finite(gr_chg, 3),
    }
    return {k: v for k, v in raw_out.items() if v is not None}


def verify_causal_invariance(
    detections: np.ndarray | list[list[float]],
    t_cut: float,
) -> bool:
    """Verify that appending or perturbing detections strictly after ``t_cut`` alters 0 features."""
    arr = np.asarray(detections, dtype=np.float64).reshape(-1, 4)
    base = extract_intranight_features(arr, t_cut=t_cut)
    perturbed = arr.copy()
    if len(perturbed):
        perturbed[perturbed[:, 0] > t_cut, 2] += 1.5
    future_rows = np.array(
        [
            [t_cut + 0.5, 1.0, 14.2, 0.03],
            [t_cut + 1.0, 2.0, 15.8, 0.03],
            [t_cut + 3.0, 1.0, 21.5, 0.05],
        ],
        dtype=np.float64,
    )
    perturbed = np.vstack([perturbed, future_rows]) if len(perturbed) else future_rows
    after = extract_intranight_features(perturbed, t_cut=t_cut)
    return base == after
