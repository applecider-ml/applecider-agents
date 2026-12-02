"""Archival Multi-Survey Veto, M-Dwarf Flare Locus, and Mid-IR Progenitor Diagnostics.

Addresses three failure modes identified in empirical benchmarks:
1. Fast-fading CV/AGN contamination: detects prior historical outbursts (>60 d prior
   or >365 d activity baseline) in BOOM history / optional external ATLAS/ASAS-SN records.
2. Faint M-dwarf flares on empty sky: a red point source (r-z > 0.8 or i-z > 0.4, stellar morphology) in
   Legacy Survey / PS1 within 1 arcsec and with no galaxy nearby is a veto; a red point source next to a
   galaxy is reported as a caution only, since it is usually the compact core of the host.
3. Dust-enshrouded progenitors (ILRT/LBV) vs AGN: separates mid-IR AGN colour (W1-W2 > 0.6) from
   non-nuclear dusty mid-IR sources in WISE/NEOWISE cross-matches.
"""
from __future__ import annotations

import math
from typing import Any


def _mag(v: Any) -> float | None:
    """A catalogue magnitude, or None for missing values and sentinels such as -999."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if (math.isfinite(f) and 5.0 < f < 35.0) else None


def _flux_to_mag(flux: float | None) -> float | None:
    if flux is None or not isinstance(flux, (int, float)) or flux <= 0 or not math.isfinite(flux):
        return None
    return 22.5 - 2.5 * math.log10(flux)


def evaluate_archival_evidence(
    boom_record: dict[str, Any],
    *,
    trigger_mjd: float | None = None,
    external_history: list[dict[str, Any]] | None = None,
    asteroid_match: dict[str, Any] | None = None,
    match_radius_arcsec: float = 2.0,
) -> dict[str, Any]:
    """Run deterministic archival vetoes and progenitor diagnostics on a BOOM record + optional archival data."""
    oid = str(boom_record.get("objectId") or boom_record.get("obj_id") or "unknown")
    xm = boom_record.get("cross_matches") or {}
    cand = boom_record.get("candidate") or {}
    props = boom_record.get("properties") or {}

    vetoes: list[str] = []
    progenitor_hints: list[str] = []
    diagnostics: dict[str, Any] = {}

    # 1. Asteroid / moving object check (BOOM + optional MPChecker result)
    if props.get("rock") or props.get("stationary") is False:
        vetoes.append("boom_moving_object")
    if asteroid_match and asteroid_match.get("matched"):
        vetoes.append(f"mpchecker_asteroid:{asteroid_match.get('designation', 'known')}")

    # 2. Long-baseline outburst / pre-trigger history (BOOM prv_candidates + fp_hists + optional ATLAS/ASAS-SN)
    det_mjds: list[float] = []
    for d in list(boom_record.get("prv_candidates") or []) + ([cand] if cand else []):
        if d.get("isdiffpos") is False:
            continue
        mjd = d.get("midpointMjdTai")
        if mjd is None and d.get("jd") is not None:
            mjd = float(d["jd"]) - 2400000.5
        if mjd is not None and math.isfinite(float(mjd)):
            det_mjds.append(float(mjd))

    for fp in boom_record.get("fp_hists") or []:
        f, e = fp.get("psfFlux"), fp.get("psfFluxErr")
        mjd = fp.get("midpointMjdTai")
        if mjd is None and fp.get("jd") is not None:
            mjd = float(fp["jd"]) - 2400000.5
        if mjd is not None and f is not None and e and float(e) > 0 and float(f) >= 5.0 * float(e):
            det_mjds.append(float(mjd))

    for ext in external_history or []:
        if ext.get("detected") and ext.get("mjd") is not None:
            det_mjds.append(float(ext["mjd"]))

    det_mjds.sort()
    span_days = round(det_mjds[-1] - det_mjds[0], 2) if len(det_mjds) >= 2 else 0.0
    max_gap_days = round(max((det_mjds[i + 1] - det_mjds[i] for i in range(len(det_mjds) - 1)), default=0.0), 2)
    diagnostics["archival_n_detections"] = len(det_mjds)
    diagnostics["archival_span_days"] = span_days
    diagnostics["archival_max_gap_days"] = max_gap_days

    if trigger_mjd is not None and any(t < float(trigger_mjd) - 0.1 for t in det_mjds):
        vetoes.append("archival_pre_trigger_detection")
    if span_days > 365.0 and max_gap_days > 90.0:
        # Distinct recurring outbursts separated by >90 days over >1 year (classic CV / AGN / LBV flag)
        diagnostics["recurring_multi_year_activity"] = True
        if props.get("star") or (cand.get("sgscore1") is not None and float(cand["sgscore1"]) > 0.7):
            vetoes.append("recurring_stellar_outburst_cv")
        else:
            progenitor_hints.append("multi_year_recurring_activity_check_lbv_or_agn")

    # 3. Faint red M-dwarf stellar-locus check (Legacy Survey / PS1 within 2 arcsec)
    # BOOM names the catalogues LSDR10 / LSDR9 and PS1_DR2 and stores the Legacy morphology in `objtype`
    ls_rows = xm.get("LSDR10") or xm.get("LSDR9") or xm.get("LS_DR10") or xm.get("Legacy_Survey") or []
    ls_matches = [m for m in ls_rows if (m.get("distance_arcsec") or 99.0) <= match_radius_arcsec]
    ps1_matches = [m for m in (xm.get("PS1_DR2") or xm.get("PS1_DR1") or []) if (m.get("distance_arcsec") or 99.0) <= match_radius_arcsec]

    def _red(rz: float | None, iz: float | None) -> bool:
        return (rz is not None and rz > 0.8) or (iz is not None and iz > 0.4)

    mdwarf_flag = False
    for m in ls_matches:
        mtype = str(m.get("objtype") or m.get("type") or "").strip().upper()
        if mtype != "PSF":
            continue
        mr = _mag(m.get("mag_r")) or _flux_to_mag(m.get("flux_r"))
        mz = _mag(m.get("mag_z")) or _flux_to_mag(m.get("flux_z"))
        mi = _mag(m.get("mag_i")) or _flux_to_mag(m.get("flux_i"))
        rz = (mr - mz) if (mr is not None and mz is not None) else None
        iz = (mi - mz) if (mi is not None and mz is not None) else None
        if _red(rz, iz):
            mdwarf_flag = True
            diagnostics["mdwarf_locus_source"] = {"catalog": "LS", "type": mtype, "r_minus_z": round(rz, 2) if rz is not None else None, "i_minus_z": round(iz, 2) if iz is not None else None, "sep_arcsec": m.get("distance_arcsec")}
            break

    if not mdwarf_flag:
        sg = cand.get("sgscore1")
        distps = cand.get("distpsnr1")
        for m in ps1_matches:
            psf_i, kron_i = _mag(m.get("iMeanPSFMag")), _mag(m.get("iMeanKronMag"))
            is_psf = (sg is not None and float(sg) > 0.8 and distps is not None and 0 <= float(distps) <= match_radius_arcsec) or (
                psf_i is not None and kron_i is not None and (psf_i - kron_i) < 0.05
            )
            if not is_psf:
                continue
            mr, mi, mz = _mag(m.get("rMeanPSFMag")), psf_i, _mag(m.get("zMeanPSFMag"))
            rz = (mr - mz) if (mr is not None and mz is not None) else None
            iz = (mi - mz) if (mi is not None and mz is not None) else None
            if _red(rz, iz):
                mdwarf_flag = True
                diagnostics["mdwarf_locus_source"] = {"catalog": "PS1", "r_minus_z": round(rz, 2) if rz is not None else None, "i_minus_z": round(iz, 2) if iz is not None else None, "sep_arcsec": m.get("distance_arcsec")}
                break

    if mdwarf_flag:
        # A red point source near a transient is often the compact core of its host galaxy. It counts as a
        # stellar counterpart only when it coincides with the transient (<= 1 arcsec) and no galaxy is nearby;
        # otherwise it is reported as a caution and never downgrades the candidate.
        src = diagnostics["mdwarf_locus_source"]
        sep = src.get("sep_arcsec")
        ned_near = any((m.get("distance_arcsec") or 99.0) <= 30.0 for m in (xm.get("NED") or []))
        ls_gal_near = any(
            str(m.get("objtype") or m.get("type") or "").strip().upper() not in ("PSF", "DUP", "") and (m.get("distance_arcsec") or 99.0) <= 10.0
            for m in ls_rows
        )
        diagnostics["mdwarf_galaxy_nearby"] = bool(ned_near or ls_gal_near)
        if sep is not None and float(sep) <= 1.0 and not (ned_near or ls_gal_near):
            vetoes.append("faint_red_mdwarf_stellar_counterpart")
        else:
            progenitor_hints.append("red_point_source_within_2arcsec:possible_host_core_or_foreground_star")

    # 4. WISE / NEOWISE mid-IR diagnostics (AGN vs dusty ILRT/LBV progenitor)
    wise = [m for m in (xm.get("AllWISE") or xm.get("CatWISE2020") or xm.get("CatWISE") or xm.get("WISE") or []) if (m.get("distance_arcsec") or 99.0) <= 2.5]
    if wise:
        w = min(wise, key=lambda x: x.get("distance_arcsec") or 99.0)
        w1, w2 = w.get("w1mpro") or w.get("W1"), w.get("w2mpro") or w.get("W2")
        if w1 is not None and w2 is not None:
            w12 = round(float(w1) - float(w2), 3)
            diagnostics["wise_w1_minus_w2"] = w12
            diagnostics["wise_w1"] = float(w1)
            if w12 > 0.6:
                # Strong Stern/Assef AGN colour if nuclear, or dusty IR progenitor if off-nuclear in nearby galaxy!
                progenitor_hints.append(f"red_mid_ir_source(W1-W2={w12}):check_agn_vs_dusty_ilrt_progenitor")
                if span_days > 365.0:
                    vetoes.append("wise_agn_with_multiyear_activity")

    return {
        "obj_id": oid,
        "vetoes": vetoes,
        "progenitor_hints": progenitor_hints,
        "diagnostics": diagnostics,
    }
