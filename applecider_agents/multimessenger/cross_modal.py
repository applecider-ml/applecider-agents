"""Cross-Modal Physical Contradiction Detector (FLARE photometry + ASTRANet spectrum + host z/M_peak + GW/GRB context).

Implements the physical-fusion finding (fusion3-spectra-fusion): checking luminosity (M_peak) and
timescale conditional on spectroscopic/photometric class triples anomaly TPR at 1% FPR (0.15 -> 0.46)
and prevents KN-only rejection of near-axis KN + afterglow sums.
"""
from __future__ import annotations

from typing import Any

# Canonical physical peak absolute magnitude envelopes (AB mag, conservative to avoid false alarms)
CLASS_MPEAK_BOUNDS: dict[str, tuple[float, float]] = {
    "SN_Ia": (-20.4, -17.5),
    "Ia": (-20.4, -17.5),
    "SN_CC": (-20.5, -15.5),
    "II": (-20.5, -15.0),
    "Ibc": (-20.5, -15.8),
    "SLSN": (-23.5, -20.2),
    "TDE": (-22.5, -17.5),
    "CV": (-11.0, 12.0),
}

# Compatible FLARE <-> ASTRANet taxonomy mapping
FLARE_TO_ASTRANET: dict[str, set[str]] = {
    "SN_Ia": {"Ia", "SN_Ia"},
    "SN_CC": {"II", "Ibc", "SN_CC"},
    "SLSN": {"SLSN"},
    "TDE": {"TDE"},
    "AGN": {"AGN"},
    "CV": {"CV"},
}

SLOW_CLASSES = {"SN_Ia", "Ia", "SN_CC", "II", "Ibc", "SLSN", "TDE"}


def check_cross_modal_contradictions(
    *,
    flare_class: str | None = None,
    astranet_class: str | None = None,
    m_peak: float | None = None,
    fade_rate_mag_per_day: float | None = None,
    color_g_minus_r: float | None = None,
    host_offset_kpc: float | None = None,
    gaia_stellar: bool = False,
    gw_trigger_active: bool = False,
) -> dict[str, Any]:
    """Identify hard physical contradictions across photometry, spectroscopy, host distance, and GW context."""
    contradictions: list[dict[str, str]] = []
    routing_flags: list[str] = []

    # 1. FLARE vs ASTRANet taxonomy disagreement
    if flare_class and astranet_class:
        allowed = FLARE_TO_ASTRANET.get(flare_class, {flare_class})
        if astranet_class not in allowed:
            contradictions.append({
                "kind": "taxonomy_mismatch",
                "detail": f"FLARE photometric class '{flare_class}' conflicts with ASTRANet spectral class '{astranet_class}'.",
            })

    # 2. Luminosity contradiction conditional on predicted class (physical fusion)
    primary_class = astranet_class or flare_class
    if primary_class in CLASS_MPEAK_BOUNDS and m_peak is not None:
        lo_bright, hi_faint = CLASS_MPEAK_BOUNDS[primary_class]
        if m_peak > hi_faint:
            contradictions.append({
                "kind": "underluminous_for_class",
                "detail": f"M_peak={m_peak:.2f} is fainter than the physical envelope [{lo_bright:.1f}, {hi_faint:.1f}] for '{primary_class}' (check gap transient / ILRT / LRN / Ca-rich).",
            })
        elif m_peak < lo_bright:
            contradictions.append({
                "kind": "overluminous_for_class",
                "detail": f"M_peak={m_peak:.2f} is brighter than the physical envelope [{lo_bright:.1f}, {hi_faint:.1f}] for '{primary_class}' (check SLSN / TDE / AGN / wrong host redshift).",
            })

    # 3. Timescale contradiction (fast decline vs slow SN/SLSN/TDE class)
    if primary_class in SLOW_CLASSES and fade_rate_mag_per_day is not None and fade_rate_mag_per_day >= 0.45:
        contradictions.append({
            "kind": "fast_fade_for_slow_class",
            "detail": f"Observed fade rate {fade_rate_mag_per_day:.2f} mag/d is too fast for '{primary_class}' (check FBOT / GRB afterglow / KN / IIb shock cooling).",
        })

    # 4. Astrometry vs extragalactic spectroscopy conflict
    if astranet_class in ("Ia", "II", "Ibc", "SLSN", "TDE") and gaia_stellar:
        contradictions.append({
            "kind": "stellar_astrometry_vs_extragalactic_spectrum",
            "detail": f"ASTRANet classifies spectrum as extragalactic '{astranet_class}' despite Gaia stellar astrometry match.",
        })

    # 5. Ca-rich large-offset underluminous flag
    if host_offset_kpc is not None and host_offset_kpc >= 5.0 and m_peak is not None and -17.5 <= m_peak <= -14.0:
        routing_flags.append("ca_rich_physical_regime")

    # 6. Dual KN + Afterglow routing for near-axis GW mergers (prevents KN-only rejection of blue fast sums)
    if gw_trigger_active and fade_rate_mag_per_day is not None and fade_rate_mag_per_day >= 0.4:
        if color_g_minus_r is not None and color_g_minus_r < 0.25:
            routing_flags.append("dual_route_kn_and_afterglow_sum")

    escalate = len(contradictions) > 0 or ("dual_route_kn_and_afterglow_sum" in routing_flags)
    return {
        "has_contradiction": len(contradictions) > 0,
        "escalate_priority": escalate,
        "contradictions": contradictions,
        "routing_flags": routing_flags,
    }
