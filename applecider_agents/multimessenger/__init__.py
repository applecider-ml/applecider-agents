"""Multi-messenger and anomaly-triage tools for AppleCiDEr Agents."""
from .archival_veto import evaluate_archival_evidence
from .campaign import CAMPAIGN_SYSTEM_PROMPT, MultiPipelineCampaignRunner
from .cross_modal import check_cross_modal_contradictions
from .gcn import (
    annulus_contains,
    extract_localizations,
    ingest_circex_records,
    parse_grb_circulars,
    parse_gw_circulars,
    predict_opt_mag_from_xray,
    verify_grb_constraints,
    verify_gw_dossier,
)
from .grb_filter import filter_grb_candidates
from .host_resolver import resolve_wide_host
from .kn_tools import evaluate_kn_candidate, kn_vetoes
from .provenance import (
    ProvenanceGuard,
    apply_optical_pretrigger_override,
    deduplicate_candidates_by_sky_position,
    match_xrt_astrometry,
)
from .skymap_3d import conditional_distance_cdf, evaluate_3d_skymap_consistency, redshift_to_lumdist_mpc
from .supervisor import (
    ARBITER_SYSTEM_PROMPT,
    SelectiveConflictArbiter,
    build_guard_repair_feedback,
    combine_specialist_snapshots,
)
from .tools import (
    MULTIMESSENGER_TOOLS,
    archival_veto_check,
    cross_modal_contradiction_check,
    flare_rare_score,
    gcn_extract_grb_constraints,
    gcn_track_gw_event,
    grb_filter_candidates,
    kn_evaluate_candidate,
    resolve_wide_host_tool,
    skymap_3d_check,
)

__all__ = [
    "ARBITER_SYSTEM_PROMPT",
    "CAMPAIGN_SYSTEM_PROMPT",
    "MULTIMESSENGER_TOOLS",
    "MultiPipelineCampaignRunner",
    "ProvenanceGuard",
    "SelectiveConflictArbiter",
    "annulus_contains",
    "apply_optical_pretrigger_override",
    "archival_veto_check",
    "build_guard_repair_feedback",
    "check_cross_modal_contradictions",
    "combine_specialist_snapshots",
    "conditional_distance_cdf",
    "cross_modal_contradiction_check",
    "deduplicate_candidates_by_sky_position",
    "evaluate_3d_skymap_consistency",
    "evaluate_archival_evidence",
    "evaluate_kn_candidate",
    "extract_localizations",
    "filter_grb_candidates",
    "flare_rare_score",
    "gcn_extract_grb_constraints",
    "gcn_track_gw_event",
    "grb_filter_candidates",
    "ingest_circex_records",
    "kn_evaluate_candidate",
    "kn_vetoes",
    "match_xrt_astrometry",
    "parse_grb_circulars",
    "parse_gw_circulars",
    "predict_opt_mag_from_xray",
    "redshift_to_lumdist_mpc",
    "resolve_wide_host",
    "resolve_wide_host_tool",
    "skymap_3d_check",
    "verify_grb_constraints",
    "verify_gw_dossier",
]
