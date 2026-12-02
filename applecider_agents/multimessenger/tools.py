"""@beta_tool and MCP-ready wrappers for all AppleCiDEr multi-messenger and anomaly-triage tools."""
from __future__ import annotations

from typing import Any

try:
    from anthropic.lib.tools import beta_tool
except ImportError:  # pragma: no cover - allows minimal non-Anthropic environments
    def beta_tool(fn):  # type: ignore[misc]
        return fn

from .archival_veto import evaluate_archival_evidence
from .cross_modal import check_cross_modal_contradictions
from .gcn import parse_grb_circulars, parse_gw_circulars
from .grb_filter import filter_grb_candidates
from .host_resolver import resolve_wide_host
from .kn_tools import evaluate_kn_candidate
from .skymap_3d import evaluate_3d_skymap_consistency


@beta_tool
def flare_rare_score(obj_id: str, boom_record: dict[str, Any] | None = None) -> dict[str, Any]:
    """Score an object with flare.rare (supervised rare-class LightGBM on 114 BOOM features + NED distance).

    Complements the label-free FLARE/LUNA anomaly layer for known rare families (novae, afterglows,
    FBOTs, LRNe, ILRTs, Ca-rich, LBVs). Requires a FLARE release that ships flare.rare
    and FLARE_RARE_DIR (or models/rare); returns an explicit availability message otherwise.
    """
    try:
        from flare import rare as flare_rare
    except Exception as e:
        return {"obj_id": obj_id, "available": False, "error": f"flare.rare not installed: {type(e).__name__}: {e}"}

    try:
        model = flare_rare.load()
        if boom_record is not None:
            red = flare_rare.reduce_record(boom_record)
            feat = flare_rare.features(red)
            out = model.score(feat)
        else:
            out = flare_rare.score_boom(obj_id, model=model)
        return {"obj_id": obj_id, "available": True, **out}
    except Exception as e:
        return {"obj_id": obj_id, "available": False, "error": f"{type(e).__name__}: {e}"}


@beta_tool
def grb_filter_candidates(
    candidates: list[dict[str, Any]],
    min_drb: float = 0.5,
    localization: dict[str, float] | None = None,
    ipn_annulus: dict[str, float] | None = None,
    trigger_mjd: float | None = None,
) -> dict[str, Any]:
    """Filter and rank GRB afterglow sky-map candidates using the DRB >= 0.5 and multi-detection rule; a localization with a `containment` below 0.99 is widened before it cuts."""
    return filter_grb_candidates(
        candidates,
        min_drb=min_drb,
        localization=localization,
        ipn_annulus=ipn_annulus,
        trigger_mjd=trigger_mjd,
    )


@beta_tool
def kn_evaluate_candidate(boom_record: dict[str, Any], trigger_mjd: float | None = None) -> dict[str, Any]:
    """Apply deterministic GW/KN vetoes (star, moving, Gaia, VSX, Milliquas, pre-trigger) and forced-photometry fade diagnostics."""
    return evaluate_kn_candidate(boom_record, trigger_mjd=trigger_mjd)


@beta_tool
def gcn_track_gw_event(event_id: str, circulars: list[dict[str, Any]]) -> dict[str, Any]:
    """Track GW alert status (active/retracted/downgraded), deduplicate optical candidate aliases, and extract grounded eliminations from GCN circulars."""
    return parse_gw_circulars(event_id, circulars)


@beta_tool
def gcn_extract_grb_constraints(
    grb_id: str,
    circulars: list[dict[str, Any]],
    circex_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Extract grounded GRB physical constraints (T90 short/long, IPN annuli, X-ray flux -> beta_OX optical range, optical detections/upper limits, redshift, quoted sky positions) from GCN circulars, optionally merging Circex / gcn-schema records."""
    return parse_grb_circulars(grb_id, circulars, circex_records=circex_records)


@beta_tool
def skymap_3d_check(
    skymap_path: str,
    ra_deg: float,
    dec_deg: float,
    host_z: float | None = None,
    host_dist_mpc: float | None = None,
    host_dist_err_mpc: float | None = None,
) -> dict[str, Any]:
    """Check 2D credible level and exact Singer+2016 3D conditional distance consistency P(D_L | ra, dec) for a GW counterpart host."""
    return evaluate_3d_skymap_consistency(
        skymap_path,
        ra_deg,
        dec_deg,
        host_z=host_z,
        host_dist_mpc=host_dist_mpc,
        host_dist_err_mpc=host_dist_err_mpc,
    )


@beta_tool
def resolve_wide_host_tool(
    ra_deg: float,
    dec_deg: float,
    peak_mag: float | None = None,
    boom_record: dict[str, Any] | None = None,
    catalog_50mgc_path: str | None = None,
) -> dict[str, Any]:
    """Resolve wide-field host association (up to 5 arcmin / 50 kpc) via d_DLR and projected kpc offset with Local Group angular guard."""
    return resolve_wide_host(
        ra_deg,
        dec_deg,
        peak_mag=peak_mag,
        boom_record=boom_record,
        catalog_50mgc_path=catalog_50mgc_path,
    )


@beta_tool
def archival_veto_check(
    boom_record: dict[str, Any],
    trigger_mjd: float | None = None,
    external_history: list[dict[str, Any]] | None = None,
    asteroid_match: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run deterministic archival vetoes (pre-trigger / recurring CV outbursts, faint red M-dwarf locus, WISE AGN vs dusty ILRT progenitor, asteroid check)."""
    return evaluate_archival_evidence(
        boom_record,
        trigger_mjd=trigger_mjd,
        external_history=external_history,
        asteroid_match=asteroid_match,
    )


@beta_tool
def cross_modal_contradiction_check(
    flare_class: str | None = None,
    astranet_class: str | None = None,
    m_peak: float | None = None,
    fade_rate_mag_per_day: float | None = None,
    color_g_minus_r: float | None = None,
    host_offset_kpc: float | None = None,
    gaia_stellar: bool = False,
    gw_trigger_active: bool = False,
) -> dict[str, Any]:
    """Detect physical contradictions across FLARE photometry, ASTRANet spectrum, host M_peak/offset, fade rate, and GW context (including dual KN+afterglow routing)."""
    return check_cross_modal_contradictions(
        flare_class=flare_class,
        astranet_class=astranet_class,
        m_peak=m_peak,
        fade_rate_mag_per_day=fade_rate_mag_per_day,
        color_g_minus_r=color_g_minus_r,
        host_offset_kpc=host_offset_kpc,
        gaia_stellar=gaia_stellar,
        gw_trigger_active=gw_trigger_active,
    )


MULTIMESSENGER_TOOLS = [
    flare_rare_score,
    grb_filter_candidates,
    kn_evaluate_candidate,
    gcn_track_gw_event,
    gcn_extract_grb_constraints,
    skymap_3d_check,
    resolve_wide_host_tool,
    archival_veto_check,
    cross_modal_contradiction_check,
]
