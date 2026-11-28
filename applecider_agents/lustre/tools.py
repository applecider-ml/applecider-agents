"""LUSTRE-specific deterministic tools for open-model light-curve analysis & validation."""
from __future__ import annotations

from anthropic.lib.tools import beta_tool

from ..core import data as DATA
from .open_lc_eval import serialize_blind_lightcurve, summarize_causal_prefix
from .validator import PhysicsResponseValidator, ZTF_CLASSES

_VALIDATOR = PhysicsResponseValidator()


@beta_tool
def lustre_inspect_lightcurve(obj_id: str, horizon_days: float = 100.0) -> dict:
    """Serialize an anonymized causal light-curve prefix [0, horizon_days] with recomputed
    paired g-r / r-i colors and prefix M_pseudo, ready for leak-free open-model evaluation."""
    try:
        ev = DATA.events(obj_id, horizon_days)
        _, summary = summarize_causal_prefix(ev, horizon_days=horizon_days)
        ctx = DATA.context(obj_id, peak_mag=summary["m_peak_ab"])
        clean_ctx = {k: v for k, v in ctx.items() if not k.startswith("_") and k != "z_spec"}
        prompt, _ = serialize_blind_lightcurve(ev, context=clean_ctx, horizon_days=horizon_days, include_causal_summary=False)
        return dict(obj_id=obj_id, horizon_days=horizon_days, lc_summary=summary, blind_prompt=prompt)
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {e}")


@beta_tool
def lustre_validate_response(obj_id: str, response_text: str, horizon_days: float = 100.0) -> dict:
    """Validate an open-weight language model's transient interpretation across 4 physical axes:
    Measurement Fidelity, Morphological Consistency, Pitfall Immunity (e.g. M_pseudo < -21 SLSN impostors),
    and Missingness Invariance."""
    try:
        ev = DATA.events(obj_id, horizon_days)
        _, summary = summarize_causal_prefix(ev, horizon_days=horizon_days)
        ctx = DATA.context(obj_id, peak_mag=summary["m_peak_ab"])
        clean_ctx = {k: v for k, v in ctx.items() if not k.startswith("_") and k != "z_spec"}
        res = _VALIDATOR.validate(response_text, summary, context=clean_ctx, valid_classes=ZTF_CLASSES)
        return dict(obj_id=obj_id, **res.as_dict())
    except Exception as e:
        return dict(error=f"{type(e).__name__}: {e}")


def lustre_analyze_inline_photometry(events: list[list[float]], context: dict | None = None, response_text: str = "", horizon_days: float = 100.0) -> dict:
    """Inline MCP helper: serialize and optionally physics-validate an inline event table."""
    import numpy as np
    arr = np.asarray(events, dtype=float)
    prompt, summary = serialize_blind_lightcurve(arr, context=context, horizon_days=horizon_days, include_causal_summary=False)
    out = dict(lc_summary=summary, blind_prompt=prompt)
    if response_text:
        out["validation"] = _VALIDATOR.validate(response_text, summary, context=context, valid_classes=ZTF_CLASSES).as_dict()
    return out


TOOLS = [lustre_inspect_lightcurve, lustre_validate_response]
