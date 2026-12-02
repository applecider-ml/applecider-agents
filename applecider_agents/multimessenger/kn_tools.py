"""Kilonova / GW counterpart deterministic vetoes and forced-photometry fade diagnostics.

Encapsulates the BOOM-record vetoes (star flag, moving/rock, Gaia DR3
parallax/pm, VSX, Milliquas AGN, pre-trigger detection) and forced-flux decline checks.
"""
from __future__ import annotations

import math
import re
from typing import Any


# VSX also lists explosive transients (supernovae, classical novae, GRB afterglows) under their discovery names.
# Such an entry is a record of the transient itself, so it is no evidence of a persistent variable star.
_VSX_TRANSIENT_TYPE = re.compile(r"^(?:SN(?:\b|[ :]|$).*|N[ABC]?:?|N:|NR:?|GRB:?|KN:?|TDE:?|LRN:?|ILOT:?|Transient:?|Microlens:?|L?FBOT:?)$", re.I)


def _vsx_is_transient_entry(match: dict[str, Any]) -> bool:
    types = match.get("types") or []
    if isinstance(types, str):
        types = [t for t in re.split(r"[+|/]", types) if t]
    types = [str(t).strip() for t in types if str(t).strip()]
    if types:
        # a transient type among the alternatives, or an uncertain type (trailing colon), is no hard evidence
        return any(_VSX_TRANSIENT_TYPE.match(t) or t.endswith(":") for t in types)
    return bool(re.match(r"^(?:SN|AT|GRB)\s?\d{4}", str(match.get("name") or "")))


def kn_vetoes(boom_record: dict[str, Any], trigger_mjd: float | None = None, match_radius_arcsec: float = 1.5) -> list[str]:
    """Return list of hard deterministic vetoes from a BOOM object record."""
    props = boom_record.get("properties") or {}
    xm = boom_record.get("cross_matches") or {}
    vetoes: list[str] = []

    if props.get("star"):
        vetoes.append("boom_star_flag")
    if props.get("rock") or props.get("stationary") is False:
        vetoes.append("moving_object")

    gaia = [m for m in (xm.get("Gaia_DR3") or []) if (m.get("distance_arcsec") or 99.0) <= match_radius_arcsec]
    if any(m.get("parallax") and m.get("parallax_error") and float(m["parallax"]) / float(m["parallax_error"]) > 3.0 for m in gaia) or any(
        (m.get("pm") or 0.0) > 10.0 for m in gaia
    ):
        vetoes.append("gaia_stellar_astrometry")

    if any((m.get("distance_arcsec") or 99.0) <= match_radius_arcsec and not _vsx_is_transient_entry(m) for m in (xm.get("VSX") or [])):
        vetoes.append("vsx_known_variable")

    if any((m.get("distance_arcsec") or 99.0) <= match_radius_arcsec for m in (xm.get("milliquas_v8") or [])):
        vetoes.append("milliquas_known_agn")

    if trigger_mjd is not None:
        all_dets = list(boom_record.get("prv_candidates") or [])
        if boom_record.get("candidate"):
            all_dets.append(boom_record["candidate"])
        for d in all_dets:
            if d.get("isdiffpos") is False:
                continue
            mjd = d.get("midpointMjdTai")
            if mjd is None and d.get("jd") is not None:
                mjd = float(d["jd"]) - 2400000.5
            if mjd is not None and float(mjd) < float(trigger_mjd):
                vetoes.append("detected_before_trigger")
                break
        # Also check forced photometry >= 5 sigma detections before trigger
        if "detected_before_trigger" not in vetoes:
            for fp in boom_record.get("fp_hists") or []:
                f, e = fp.get("psfFlux"), fp.get("psfFluxErr")
                mjd = fp.get("midpointMjdTai")
                if mjd is None and fp.get("jd") is not None:
                    mjd = float(fp["jd"]) - 2400000.5
                if mjd is not None and f is not None and e and float(e) > 0 and float(f) >= 5.0 * float(e):
                    if float(mjd) < float(trigger_mjd):
                        vetoes.append("forced_detection_before_trigger")
                        break

    return vetoes


def _forced_fade_summary(boom_record: dict[str, Any], trigger_mjd: float | None = None) -> dict[str, Any]:
    """Compute simple band-matched decline and post-detection forced upper-bound drop."""
    pts: list[tuple[float, str, float, float, bool]] = []  # (mjd, band, flux_uJy, err_uJy, is_det)
    for src in (boom_record.get("prv_candidates") or [], [boom_record["candidate"]] if boom_record.get("candidate") else []):
        for d in src:
            if d.get("isdiffpos") is False:
                continue
            mjd = d.get("midpointMjdTai")
            if mjd is None and d.get("jd") is not None:
                mjd = float(d["jd"]) - 2400000.5
            band = str(d.get("band") or d.get("fid") or "")
            if mjd is None or not band:
                continue
            if trigger_mjd is not None and float(mjd) < float(trigger_mjd):
                continue
            if d.get("psfFlux") is not None and d.get("psfFluxErr"):
                pts.append((float(mjd), band, float(d["psfFlux"]) / 1e3, float(d["psfFluxErr"]) / 1e3, True))
            elif d.get("magpsf") is not None:
                f = 10.0 ** ((23.9 - float(d["magpsf"])) / 2.5)
                e = f * float(d.get("sigmapsf") or 0.1) / 1.0857
                pts.append((float(mjd), band, f, e, True))

    for fp in boom_record.get("fp_hists") or []:
        f, e = fp.get("psfFlux"), fp.get("psfFluxErr")
        mjd = fp.get("midpointMjdTai")
        if mjd is None and fp.get("jd") is not None:
            mjd = float(fp["jd"]) - 2400000.5
        band = str(fp.get("band") or fp.get("fid") or "")
        if mjd is None or f is None or not e or float(e) <= 0 or not band:
            continue
        if trigger_mjd is not None and float(mjd) < float(trigger_mjd):
            continue
        fu, eu = float(f) / 1e3, float(e) / 1e3
        pts.append((float(mjd), band, fu, eu, fu >= 5.0 * eu))

    pts.sort(key=lambda x: x[0])
    dets = [p for p in pts if p[4]]
    bands_seen = sorted({p[1] for p in dets})
    max_fade_rate = None
    for b in bands_seen:
        bpts = [p for p in pts if p[1] == b]
        bdets = [p for p in bpts if p[4]]
        if not bdets:
            continue
        peak = max(bdets, key=lambda x: x[2])
        later = [p for p in bpts if p[0] > peak[0] + 0.25]
        for lp in later:
            # 95% upper bound on flux at later visit (same principle as forced-flux step 1)
            f_up = max(lp[2] + 1.645 * lp[3], 1e-4)
            dm = -2.5 * math.log10(f_up / max(peak[2], 1e-4))
            rate = dm / (lp[0] - peak[0])
            if max_fade_rate is None or rate > max_fade_rate:
                max_fade_rate = rate

    return {
        "n_post_trigger_visits": len(pts),
        "n_post_trigger_detections": len(dets),
        "bands_detected": bands_seen,
        "max_forced_fade_mag_per_day": round(max_fade_rate, 3) if max_fade_rate is not None else None,
    }


def evaluate_kn_candidate(boom_record: dict[str, Any], trigger_mjd: float | None = None, match_radius_arcsec: float = 1.5) -> dict[str, Any]:
    """Run deterministic KN vetoes + forced-flux fade diagnostics on a BOOM object record."""
    oid = str(boom_record.get("objectId") or boom_record.get("obj_id") or "unknown")
    vetoes = kn_vetoes(boom_record, trigger_mjd=trigger_mjd, match_radius_arcsec=match_radius_arcsec)
    fade = _forced_fade_summary(boom_record, trigger_mjd=trigger_mjd)

    rate = fade["max_forced_fade_mag_per_day"]
    bands = set(fade["bands_detected"])
    if vetoes:
        status = "vetoed"
        action = f"Reject as GW counterpart due to hard veto(es): {', '.join(vetoes)}."
    elif rate is not None and rate >= 0.4:
        status = "fast_fading_candidate"
        if not (bands & {"i", "z", "y", "J", "H", "3"}):
            action = "High-priority fast-fading GW candidate: obtain red/NIR epoch (i/z/J) and rapid spectrum to separate KN from hot IIb/cocoon."
        else:
            action = "High-priority fast-fading GW candidate with red/NIR coverage: check 3D GW distance consistency and trigger spectroscopy."
    else:
        status = "unvetoed_monitoring"
        action = "No hard veto; monitor next night with forced photometry to measure fade rate."

    return {
        "obj_id": oid,
        "status": status,
        "vetoes": vetoes,
        "forced_fade": fade,
        "suggested_action": action,
    }
