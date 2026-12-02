"""Leak-free light-curve prompt serialization and validator-in-the-loop open-model evaluation.

Implements the open-model workflow:
  1. Anonymize and causally truncate multi-band photometry (`recompute_colors`, prefix `M_pseudo`, `leak_scan == []`).
  2. Query any OpenAI-compatible open-weight model endpoint (vLLM, Ollama, llama.cpp, SGLang) to ask what it thinks.
  3. Validate the response with `PhysicsResponseValidator` (4 axes); if a physical hallucination or domain pitfall
     is detected, feed the structured violation back once for self-correction.
"""
from __future__ import annotations

import json
import math
from typing import Any
import urllib.request
import numpy as np

from ..core import config as C
from .validator import PhysicsResponseValidator, PhysicsValidationResult, ZTF_CLASSES, prompt_leak_scan

LOG_CONST = 1.0 / math.log(10.0)
BAND_NAMES = {0: "g", 1: "r", 2: "i"}


def recompute_prefix_colors(events: np.ndarray, color_window_days: float = 1.5) -> np.ndarray:
    """Rebuild g-r (col 8) and r-i (col 10) strictly from detections inside the causal prefix."""
    a = np.asarray(events, dtype=np.float64).copy()
    if len(a) == 0 or a.shape[1] < 14:
        return a
    dt = a[:, 0]
    band = a[:, 2].astype(int)
    lf, lfe = a[:, 3], np.clip(a[:, 4], 1e-4, None)
    for c_val, c_err, c_has, b1, b2 in ((8, 9, 12, 0, 1), (10, 11, 13, 1, 2)):
        a[:, [c_val, c_err, c_has]] = 0.0
        i1, i2 = np.flatnonzero(band == b1), np.flatnonzero(band == b2)
        if len(i1) == 0 or len(i2) == 0:
            continue
        for i in range(len(a)):
            if band[i] not in (b1, b2):
                continue
            other = i2 if band[i] == b1 else i1
            j = int(other[np.argmin(np.abs(dt[other] - dt[i]))])
            if abs(float(dt[j] - dt[i])) <= color_window_days:
                lf1 = lf[i] if band[i] == b1 else lf[j]
                lf2 = lf[j] if band[i] == b1 else lf[i]
                a[i, c_val] = -2.5 * (lf1 - lf2)
                a[i, c_err] = 2.5 * math.hypot(float(lfe[i]), float(lfe[j]))
                a[i, c_has] = 1.0
    return a


def summarize_causal_prefix(events: np.ndarray, horizon_days: float = 100.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Truncate event array to [0, horizon_days], recompute colors, and extract causal physical summary."""
    raw = np.asarray(events, dtype=np.float64)
    trunc = raw[(raw[:, 0] >= 0.0) & (raw[:, 0] <= horizon_days)]
    if len(trunc) == 0 and len(raw) > 0:
        trunc = raw[:1]
    arr = recompute_prefix_colors(trunc)
    if len(arr) == 0:
        return arr, dict(span_days=0.0, n_det=0, bands_present=[], median_snr=0.0, m_peak_ab=None, g_minus_r=None, rise_days=None, fade_rate_mag_day=None)

    dt = arr[:, 0]
    band = arr[:, 2].astype(int)
    lf = arr[:, 3]
    lfe = np.clip(arr[:, 4], 1e-4, None)
    snr = LOG_CONST / lfe
    bands_present = [BAND_NAMES[b] for b in (0, 1, 2) if np.any(band == b)]
    m_peak = float(23.9 - 2.5 * np.max(lf))

    rise_d, fade_r = None, None
    for b in (0, 1):
        mb = band == b
        if int(np.sum(mb)) >= 3:
            tb, magb = dt[mb], 23.9 - 2.5 * lf[mb]
            ipk = int(np.argmin(magb))
            if ipk > 0 and (tb[ipk] - tb[0]) > 0.1 and rise_d is None:
                rise_d = round(float(tb[ipk] - tb[0]), 2)
            if ipk < len(tb) - 1 and (tb[-1] - tb[ipk]) > 0.2 and fade_r is None:
                fade_r = round(float((magb[-1] - magb[ipk]) / max(tb[-1] - tb[ipk], 0.25)), 4)

    g_r = None
    if arr.shape[1] >= 13 and np.any(arr[:, 12] > 0.5):
        m_gr = arr[:, 12] > 0.5
        w = 1.0 / np.clip(arr[m_gr, 9], 1e-3, None) ** 2
        g_r = round(float(np.average(arr[m_gr, 8], weights=w)), 3)

    summary = dict(
        span_days=round(float(dt[-1] - dt[0]) if len(dt) > 1 else 0.0, 2),
        n_det=int(len(dt)),
        bands_present=bands_present,
        median_snr=round(float(np.median(snr)), 2),
        m_peak_ab=round(m_peak, 2),
        g_minus_r=g_r,
        rise_days=rise_d,
        fade_rate_mag_day=fade_r,
    )
    return arr, summary


def serialize_blind_lightcurve(
    events: np.ndarray,
    context: dict[str, Any] | None = None,
    horizon_days: float = 100.0,
    include_causal_summary: bool = False,
    max_points: int = 24,
) -> tuple[str, dict[str, Any]]:
    """Build a leak-free (`leak_scan == []`) light-curve prompt for open-weight LLM evaluation."""
    arr, summary = summarize_causal_prefix(events, horizon_days=horizon_days)
    if len(arr) > max_points:
        ipk = int(np.argmax(arr[:, 3]))
        idx = np.unique(np.round(np.linspace(0, len(arr) - 1, max_points)).astype(int))
        if ipk not in idx:
            idx[np.argmin(np.abs(idx - ipk))] = ipk
            idx = np.sort(idx)
        sub = arr[idx]
    else:
        sub = arr

    pts = [
        f"(+{float(r[0]):.1f}d,{BAND_NAMES.get(int(r[2]), '?')},{23.9 - 2.5 * float(r[3]):.2f}+/-{2.5 * float(r[4]):.2f})"
        for r in sub
    ]
    ctx = context or {}
    ctx_bits = []
    for k, lbl in (
        ("host_sep", "host_offset_arcsec"), ("host_r", "host_r_mag"), ("z_phot", "host_z_phot"),
        ("M_pseudo", "M_pseudo"), ("parallax_over_error", "gaia_plx_snr"),
        ("pm_over_error", "gaia_pm_snr"), ("w1w2", "wise_W1-W2"), ("abs_gal_b", "abs_gal_b_deg"),
    ):
        v = ctx.get(k)
        if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)):
            ctx_bits.append(f"{lbl}={float(v):.3f}")
    ctx_line = ", ".join(ctx_bits) if ctx_bits else "none (external catalog context unavailable)"

    sum_line = ""
    if include_causal_summary:
        sum_line = (
            f"Causal Summary: n_det={summary['n_det']}; span={summary['span_days']}d; "
            f"bands={','.join(summary['bands_present'])}; median_SNR={summary['median_snr']}; "
            f"m_peak={summary['m_peak_ab']}; g-r={summary['g_minus_r']}; rise={summary['rise_days']}d\n"
        )

    prompt = (
        f"Classify this anonymized astronomical transient into one of [{', '.join(ZTF_CLASSES)}].\n"
        f"{sum_line}"
        f"External Context: {ctx_line}\n"
        f"Photometry (dt_days,band,AB_mag+/-err): {' '.join(pts)}\n"
        f"Cite observed detection span/SNR and rise/decline/color morphology while avoiding M_pseudo photo-z or missingness shortcuts, "
        f"ending with 'Final Class: <CLASS>'."
    )
    leaks = prompt_leak_scan(prompt)
    if leaks:
        raise ValueError(f"Blind prompt failed prompt_leak_scan: {leaks}")
    return prompt, summary


def _chat_completion(messages: list[dict[str, str]], base_url: str, model: str, api_key: str = "") -> str:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = dict(model=model, messages=messages, temperature=0.0, max_tokens=512)
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(payload).encode(), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=C.REQUEST_TIMEOUT) as r:
        out = json.load(r)
    return str(out["choices"][0]["message"].get("content") or "")


def ask_and_validate_open_model(
    events: np.ndarray,
    context: dict[str, Any] | None = None,
    horizon_days: float = 100.0,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    max_repair_turns: int = 1,
) -> dict[str, Any]:
    """Query an OpenAI-compatible open LLM on a light curve and validate/repair its response via PRV."""
    url = base_url if base_url is not None else C.BASE_URL
    mdl = model if model is not None else C.MODEL
    key = api_key if api_key is not None else C.API_KEY
    if not url:
        raise RuntimeError("base_url or APPLECIDER_AGENTS_BASE_URL is required for open-model evaluation")

    prompt, summary = serialize_blind_lightcurve(events, context=context, horizon_days=horizon_days, include_causal_summary=False)
    prv = PhysicsResponseValidator()
    messages = [{"role": "user", "content": prompt}]
    reply = _chat_completion(messages, url, mdl, key)
    audit: PhysicsValidationResult = prv.validate(reply, summary, context=context)
    repairs = 0

    while not audit.passed and repairs < max_repair_turns:
        repairs += 1
        messages.append({"role": "assistant", "content": reply})
        messages.append({
            "role": "user",
            "content": (
                f"Physics Response Validator flagged {audit.violations}. "
                f"Revise your reasoning strictly from the observed bands {summary['bands_present']}, "
                f"span {summary['span_days']}d, and measured morphology without shortcuts, ending with 'Final Class: <CLASS>'."
            ),
        })
        reply = _chat_completion(messages, url, mdl, key)
        audit = prv.validate(reply, summary, context=context)

    return dict(
        prompt=prompt,
        lc_summary=summary,
        response=reply,
        predicted_class=audit.predicted_class,
        validation=audit.as_dict(),
        repair_turns=repairs,
    )
