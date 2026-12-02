"""Evidence-gated falsifier and actionable follow-up recommender (replaces subjective second-reader vetting).

Design invariant (from PREREG arm N2): never downgrade an anomaly or rare candidate based on
subjective sub-label textbook checks. A candidate is falsified ONLY when a deterministic, cited
external fact rules it out (catalogue classification, pre-trigger detection, Gaia astrometry,
known AGN/VSX, moving object, 3D GW skymap distance mismatch, faint red M-dwarf / recurring CV
outburst, or a verbatim-grounded GCN circular ruling it out). Conversely, cross-modal physical
contradictions (FLARE vs ASTRANet, M_peak mismatch, fast fade vs slow class, dual KN+afterglow)
and rare host regimes escalate priority.
"""
from __future__ import annotations

from typing import Any


def apply_evidence_gated_falsifier(
    report_dict: dict[str, Any],
    *,
    channel: str = "rare_anomaly",
    kn_eval: dict[str, Any] | None = None,
    gcn_gw_dossier: dict[str, Any] | None = None,
    gcn_grb_constraints: dict[str, Any] | None = None,
    rare_score: dict[str, Any] | None = None,
    skymap_3d_eval: dict[str, Any] | None = None,
    archival_eval: dict[str, Any] | None = None,
    host_eval: dict[str, Any] | None = None,
    cross_modal_eval: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate hard deterministic falsifiers and physical escalations on a candidate report."""
    obj_id = str(report_dict.get("obj_id") or "")
    hard_vetoes: list[dict[str, Any]] = []
    escalations: list[str] = []

    # 1. Existing catalogue classification
    if report_dict.get("verdict") == "already_classified":
        hard_vetoes.append({"source": "catalog", "reason": "already_classified_in_bts_or_tns"})

    # 2. Hard KN / BOOM vetoes (pre-trigger, star, Gaia, VSX, Milliquas, moving)
    if kn_eval and kn_eval.get("vetoes"):
        for v in kn_eval["vetoes"]:
            hard_vetoes.append({"source": "kn_vetoes", "reason": v})

    # 3. 3D GW skymap 2D/distance vetoes (SN IIb / background imposter elimination)
    if skymap_3d_eval and skymap_3d_eval.get("vetoes"):
        for v in skymap_3d_eval["vetoes"]:
            hard_vetoes.append({
                "source": "skymap_3d",
                "reason": v,
                "host_dist_mpc": skymap_3d_eval.get("host_dist_mpc"),
                "gw_conditional_distance": skymap_3d_eval.get("gw_conditional_distance"),
            })

    # 4. Archival multi-survey vetoes (M-dwarf locus, recurring CV outburst, pre-trigger, asteroid, WISE AGN)
    if archival_eval and archival_eval.get("vetoes"):
        for v in archival_eval["vetoes"]:
            hard_vetoes.append({"source": "archival_veto", "reason": v})

    # 5. Verbatim-grounded GCN circular ruling out this candidate (or GW event retraction)
    if gcn_gw_dossier:
        ev_st = gcn_gw_dossier.get("event_status") or {}
        if ev_st.get("status") == "retracted" and ev_st.get("grounded"):
            hard_vetoes.append({
                "source": f"GCN {ev_st.get('circular_id')}",
                "reason": "gw_event_retracted",
                "quote": ev_st.get("evidence_quote", ""),
            })
        for cand in gcn_gw_dossier.get("candidates") or []:
            names = {str(cand.get("primary_id", "")).lower()} | {str(a).lower() for a in (cand.get("aliases") or [])}
            if obj_id.lower() in names and str(cand.get("status", "")).startswith("ruled_out") and cand.get("quote_grounded"):
                hard_vetoes.append({
                    "source": f"GCN {cand.get('status_circular_id')}",
                    "reason": cand["status"],
                    "classification": cand.get("classification", ""),
                    "quote": cand.get("evidence_quote", ""),
                })

    falsified = len(hard_vetoes) > 0

    if falsified:
        recommendation = (
            "Downgraded by hard deterministic evidence: "
            + "; ".join(f"{v['reason']} ({v['source']})" for v in hard_vetoes)
        )
        new_priority = 0
    else:
        new_priority = int(report_dict.get("priority") or 0)
        if rare_score and rare_score.get("available") and rare_score.get("known_fraction_above") is not None:
            if float(rare_score["known_fraction_above"]) <= 0.02:
                new_priority = max(new_priority, 2)
                escalations.append(f"flare.rare top 2% (known_frac={rare_score['known_fraction_above']})")

        if host_eval and host_eval.get("physical_regimes"):
            regimes = host_eval["physical_regimes"]
            if "local_volume_gap_candidate" in regimes or "ca_rich_outskirts_regime" in regimes:
                new_priority = max(new_priority, 2)
                escalations.append(f"wide_host regimes={regimes}")

        if cross_modal_eval and cross_modal_eval.get("escalate_priority"):
            new_priority = max(new_priority, 2)
            for c in cross_modal_eval.get("contradictions") or []:
                escalations.append(f"cross_modal:{c['kind']}")
            for rf in cross_modal_eval.get("routing_flags") or []:
                escalations.append(f"routing:{rf}")

        extra_notes: list[str] = []
        if archival_eval and archival_eval.get("progenitor_hints"):
            extra_notes.append("Progenitor hints: " + "; ".join(archival_eval["progenitor_hints"]) + ".")
        if cross_modal_eval and "dual_route_kn_and_afterglow_sum" in (cross_modal_eval.get("routing_flags") or []):
            extra_notes.append("Dual-route as BOTH KN and GRB afterglow (near-axis sum protection).")

        if channel == "grb_afterglow":
            if gcn_grb_constraints and gcn_grb_constraints.get("xray_constraints"):
                for x in gcn_grb_constraints["xray_constraints"]:
                    if x.get("predicted_r_mag_range"):
                        pred = x["predicted_r_mag_range"]
                        extra_notes.append(f"Afterglow X-ray beta_OX optical range: r ~ {pred[0]}-{pred[1]}.")
                        break
            recommendation = (
                "No hard falsifier found. If single detection (DRB >= 0.5), trigger 1 rapid confirmation epoch; "
                "if >= 2 detections, trigger immediate spectroscopy."
            )
        elif channel == "gw_kilonova":
            recommendation = (
                kn_eval.get("suggested_action")
                if kn_eval
                else "No hard falsifier found. Obtain red/NIR epoch (i/z/J) and rapid spectrum to separate KN from hot IIb/cocoon."
            )
        else:
            recommendation = (
                "No hard falsifier found (subjective sub-label downgrading disabled). "
                "Inspect wide-field host environment and trigger spectroscopic follow-up if priority >= 2."
            )

        if extra_notes:
            recommendation = recommendation + " " + " ".join(extra_notes)

    return {
        "obj_id": obj_id,
        "channel": channel,
        "falsified": falsified,
        "hard_vetoes": hard_vetoes,
        "escalations": escalations,
        "original_priority": report_dict.get("priority"),
        "revised_priority": new_priority,
        "recommendation": recommendation,
    }
