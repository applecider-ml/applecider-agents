"""Tests for hardened GCN parser guards and closed-enum ProvenanceGuard."""

from __future__ import annotations

from applecider_agents.multimessenger.gcn import parse_gw_circulars
from applecider_agents.multimessenger.provenance import (
    ProvenanceGuard,
    apply_optical_pretrigger_override,
    deduplicate_candidates_by_sky_position,
    match_xrt_astrometry,
)


def test_parse_gw_circulars_does_not_retract_on_negated_clause():
    circulars = [
        {
            "circularId": 25101,
            "subject": "LIGO/Virgo S190718y: Update",
            "body": (
                "The LIGO Scientific Collaboration and the Virgo Collaboration report that "
                "there is currently no evidence for retracting this event."
            ),
        }
    ]
    out = parse_gw_circulars("S190718y", circulars)
    assert out["event_status"]["status"] == "active"


def test_parse_gw_circulars_does_not_veto_on_survey_name_or_grb_sn():
    circulars = [
        {
            "circularId": 21520,
            "subject": "LIGO/Virgo GW170817: AT 2017gfo observations",
            "body": (
                "Observations of AT 2017gfo were conducted alongside the La Silla - QUEST "
                "supernova survey archival fields."
            ),
        },
        {
            "circularId": 39100,
            "subject": "LIGO/Virgo GW170817: SN 2026fgk follow-up",
            "body": "Spectroscopy of SN 2026fgk confirms a broad-lined Type Ic-BL associated supernova.",
        },
    ]
    out = parse_gw_circulars("GW170817", circulars)
    by_id = {c["primary_id"]: c["status"] for c in out["candidates"]}
    assert by_id["AT 2017gfo"] == "viable"
    assert by_id["SN 2026fgk"] == "viable"


def test_provenance_guard_enforces_closed_enum_and_verbatim_quote():
    guard = ProvenanceGuard({"CAND_01", "CAND_02"})
    batch = [
        {
            "circ_anon_id": "CIRC_001",
            "subject_anon": "Spectroscopy of CAND_01",
            "body_anon": "CAND_01 is spectroscopically classified as an unrelated Type Ia supernova at z=0.14.",
        }
    ]
    raw = {
        "event_status_update": None,
        "candidate_updates": [
            {
                "cand_id": "CAND_01",
                "status": "vetoed_contaminant",
                "reason": "type_ia_sn",
                "circ_id": "CIRC_001",
                "quote": "classified as an unrelated Type Ia supernova at z=0.14",
            },
            {
                "cand_id": "CAND_99",
                "status": "vetoed_contaminant",
                "reason": "hallucinated_id",
                "circ_id": "CIRC_001",
                "quote": "classified as an unrelated Type Ia supernova at z=0.14",
            },
            {
                "cand_id": "CAND_02",
                "status": "confirmed_counterpart",
                "reason": "ungrounded_quote",
                "circ_id": "CIRC_001",
                "quote": "this sentence does not appear in the circular",
            },
        ],
    }
    clean, acc, rej = guard.validate_turn(raw, batch)
    assert acc == 1 and rej == 2
    assert len(clean["candidate_updates"]) == 1
    assert clean["candidate_updates"][0]["cand_id"] == "CAND_01"
    assert any("unknown_cand:CAND_99" in r for r in guard.rejection_reasons)
    assert any("quote_fail:CAND_02@CIRC_001" in r for r in guard.rejection_reasons)


def test_deduplicate_candidates_within_5_arcsec():
    cands = [
        {"id": "ZTF25abc", "ra": 150.0000, "dec": 10.0000},
        {"id": "AT 2025xyz", "ra": 150.0005, "dec": 10.0004},  # ~2.3 arcsec away
        {"id": "ZTF25far", "ra": 150.0500, "dec": 10.0500},
    ]
    phys, alias_map = deduplicate_candidates_by_sky_position(cands, sep_arcsec=5.0)
    assert len(phys) == 2
    assert alias_map["ZTF25abc"] == alias_map["AT 2025xyz"] == "CAND_01"
    assert alias_map["ZTF25far"] == "CAND_02"


def test_xrt_astrometry_and_optical_pretrigger_override():
    xrt = [{"ra": 180.0, "dec": 20.0, "err_arcsec": 2.5}]
    near = match_xrt_astrometry(180.0005, 20.0005, xrt)
    far = match_xrt_astrometry(180.02, 20.02, xrt)
    assert near["xrt_coincident"] is True and near["xrt_mismatch_veto"] is False
    assert far["xrt_coincident"] is False and far["xrt_mismatch_veto"] is True

    # Pre-trigger optical detection must override an erroneous GCN confirmation
    states = {
        "CAND_01": {"status": "confirmed_counterpart", "source": "llm_gcn"},
        "CAND_02": {"status": "active_too", "source": "init"},
    }
    snap = {
        "CAND_01": {"pre_trigger_veto": True},
        "CAND_02": {"xrt_coincident": True, "n_det_post": 2},
    }
    updated = apply_optical_pretrigger_override(states, snap)
    assert updated["CAND_01"]["status"] == "vetoed_contaminant"
    assert updated["CAND_01"]["source"] == "optical_pre_trigger"
    assert updated["CAND_02"]["status"] == "confirmed_counterpart"
