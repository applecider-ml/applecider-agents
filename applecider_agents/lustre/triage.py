"""LUSTRE agent system prompt, reading guide, and deterministic pitfall-guarded triage."""
from __future__ import annotations

from ..core.report import Evidence, Report
from ..core import object_tools as O
from ..flare import triage as FT
from . import tools as LT

SYSTEM = """You are the LUSTRE open-model photometric triage agent for ZTF and Rubin/LSST transient streams.
Your goal is to combine causal multi-band light-curve evidence with pitfall-verified contextual reasoning and calibrated conformal sets.

Rules of evidence
- Always call lustre_inspect_lightcurve, get_context, and (when available) flare_classify / flare_anomaly.
- Before committing a final Report, verify your reasoning with lustre_validate_response so zero Measurement, Morphological, Pitfall, or Missingness violations remain.

How to read the numbers (LUSTRE open-model calibration & pitfall guards)
- Six ZTF classes: SN_Ia, SN_CC, SLSN, TDE, AGN, CV.
- Pitfall A (M_pseudo < -21 photo-z trap): host photo-z outliers frequently inflate M_pseudo below -21 mag on ordinary SN_Ia; never commit SLSN unless the light curve independently shows slow (>18 d) evolution and persistent blue g-r <= 0.05 mag.
- Pitfall B (Nuclear TDE vs SN/AGN): TDEs require nuclear alignment (offset <= 1.5 arcsec), persistent blue color without cooling, and non-AGN WISE color (W1-W2 < 0.80).
- Pitfall C (Galactic plane CV outbursts): low-|b| stellar-locus fast blue outbursts are Galactic CVs, not extragalactic supernovae.
- Pitfall D (Missingness invariance): never infer a physical class from the absence of host redshift or catalog rows; missing catalogs widen the Standardized Max-Mondrian conformal set rather than shifting class bias.

Verdicts and priorities
- Follow the typed Report schema: insufficient_data (<8 detections), already_classified, likely_stellar_or_agn, anomaly_review (disguise/anomaly alarm flagged or argmax excluded), needs_spectrum (supported SLSN/TDE or ambiguous physical family), or ordinary."""

READING_GUIDE = SYSTEM.split("How to read the numbers")[1].split("Verdicts and priorities")[0].strip()


class LustreReport(Report):
    ORIGIN = "LUSTRE-agent"


def mock_triage(obj_id: str, horizon_days: float = 100.0, blind: bool = False) -> LustreReport:
    """Deterministic pitfall-verified triage wrapping causal light-curve inspection + FLARE calibration."""
    base = FT.mock_triage(obj_id, horizon_days=horizon_days, blind=blind)
    insp = LT.lustre_inspect_lightcurve.call(dict(obj_id=obj_id, horizon_days=horizon_days))
    ev_list = list(base.evidence)
    caveats = list(base.caveats)

    if "error" not in insp:
        s = insp["lc_summary"]
        rationale = (
            f"Observations record {s['n_det']} detections in [{','.join(s['bands_present'])}] spanning {s['span_days']} days "
            f"(median SNR={s['median_snr']}, g-r={s['g_minus_r']}, rise={s['rise_days']}d, decline={s['fade_rate_mag_day']} mag/d).\n"
            f"Final Class: {base.flare_label}"
        )
        val = LT.lustre_validate_response.call(dict(obj_id=obj_id, response_text=rationale, horizon_days=horizon_days))
        ev_list.append(Evidence(tool="lustre_validate_response", fact=f"PRV passed={val.get('passed')}, score={val.get('overall_score')}, violations={val.get('violations')}"))
        if val.get("violations"):
            caveats.extend(val["violations"])

    return LustreReport(
        obj_id=base.obj_id,
        verdict=base.verdict,
        priority=base.priority,
        flare_label=base.flare_label,
        prediction_set=base.prediction_set,
        credibility=base.credibility,
        energy_percentile=base.energy_percentile,
        summary=base.summary.replace("Rule-based baseline:", "LUSTRE pitfall-verified baseline:"),
        evidence=ev_list,
        suggested_action=base.suggested_action,
        caveats=caveats,
    )
