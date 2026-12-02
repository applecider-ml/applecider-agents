"""GRB afterglow candidate filtering (first-alert DRB >= 0.5 + second-detection ranking + GCN localization containment).

Rules:
- A first-alert drb below 0.5 marks a likely artefact; ZTF afterglows have first-alert drb near 1.
- Candidates with >= 2 positive detections rank ahead of single-detection survivors.
- Optional circular localization or IPN annulus containment further isolates the counterpart.
"""
from __future__ import annotations

import math
from typing import Any

from .gcn import annulus_contains, sep_deg


def filter_grb_candidates(
    candidates: list[dict[str, Any]],
    min_drb: float = 0.5,
    localization: dict[str, float] | None = None,
    ipn_annulus: dict[str, float] | None = None,
    trigger_mjd: float | None = None,
    localization_scale: float = 1.0,
    cut_containment: float = 0.99,
) -> dict[str, Any]:
    """Filter and rank GRB optical candidates deterministically.

    Each candidate dict may carry: obj_id, ra, dec, drb, n_detections, is_rock/moving,
    first_det_mjd, pre_trigger_detection, mag, fade_rate_mag_per_day.
    """
    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    # A hard cut needs a radius that contains the source with high probability. A radius quoted at 68% (or
    # 1 sigma, e.g. Fermi GBM statistical errors) is scaled to `cut_containment` for a 2D Gaussian; a radius
    # with unknown containment is used as quoted, times `localization_scale`.
    loc_cut_deg = None
    if localization:
        loc_cut_deg = float(localization["radius_deg"]) * float(localization_scale)
        cont = localization.get("containment")
        if cont is not None and 0.0 < float(cont) < cut_containment:
            loc_cut_deg *= math.sqrt(math.log(1.0 - cut_containment) / math.log(1.0 - float(cont)))

    for c in candidates:
        oid = str(c.get("obj_id") or c.get("objectId") or "unknown")
        reasons: list[str] = []

        if c.get("is_rock") or c.get("moving"):
            reasons.append("moving_object")
        if c.get("pre_trigger_detection"):
            reasons.append("pre_trigger_detection")
        elif trigger_mjd is not None and c.get("first_det_mjd") is not None and float(c["first_det_mjd"]) < float(trigger_mjd):
            reasons.append("detected_before_trigger")

        drb = c.get("drb")
        if drb is not None and float(drb) < min_drb:
            reasons.append(f"drb_below_{min_drb}")

        ra, dec = c.get("ra"), c.get("dec")
        sep_val = None
        if localization and ra is not None and dec is not None:
            sep_val = sep_deg(float(ra), float(dec), float(localization["ra"]), float(localization["dec"]))
            if sep_val > loc_cut_deg:
                reasons.append("outside_gcn_localization")

        if ipn_annulus and ra is not None and dec is not None:
            in_ann = annulus_contains(
                float(ra),
                float(dec),
                float(ipn_annulus["ra_center_deg"]),
                float(ipn_annulus["dec_center_deg"]),
                float(ipn_annulus["radius_deg"]),
                float(ipn_annulus["half_width_deg"]),
            )
            if not in_ann:
                reasons.append("outside_ipn_annulus")

        if reasons:
            rejected.append({"obj_id": oid, "reasons": reasons})
            continue

        n_det = int(c.get("n_detections") or 1)
        fade = float(c.get("fade_rate_mag_per_day") or 0.0)
        tier = "confirmed_multi_detection" if n_det >= 2 else "single_detection_needs_confirm"
        action = (
            "Priority afterglow candidate (>=2 detections): inspect light curve/cutouts and trigger rapid spectrum."
            if n_det >= 2
            else "Single-detection DRB survivor: schedule 1 fast confirmation epoch to test for rapid fade."
        )
        kept.append({
            "obj_id": oid,
            "tier": tier,
            "n_detections": n_det,
            "drb": float(drb) if drb is not None else None,
            "fade_rate_mag_per_day": fade,
            "sep_deg": round(sep_val, 5) if sep_val is not None else None,
            "suggested_action": action,
        })

    # Rank: multi-detection first, then faster fade, then higher DRB, then closer to localization center
    kept.sort(
        key=lambda x: (
            0 if x["n_detections"] >= 2 else 1,
            -x["fade_rate_mag_per_day"],
            -(x["drb"] if x["drb"] is not None else 0.0),
            x["sep_deg"] if x["sep_deg"] is not None else 999.0,
        )
    )

    return {
        "n_input": len(candidates),
        "n_kept": len(kept),
        "n_rejected": len(rejected),
        "min_drb": min_drb,
        "localization_cut_deg": round(loc_cut_deg, 6) if loc_cut_deg is not None else None,
        "kept": kept,
        "rejected": rejected,
    }
