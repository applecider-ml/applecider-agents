"""Unit tests for supervisory guard-feedback repair, deterministic consensus, and selective conflict arbitration."""

from __future__ import annotations

import json

from applecider_agents.multimessenger.campaign import MultiPipelineCampaignRunner
from applecider_agents.multimessenger.supervisor import (
    ARBITER_SYSTEM_PROMPT,
    SelectiveConflictArbiter,
    combine_specialist_snapshots,
)


def _sample_episode() -> dict:
    return {
        "episode_label": "EVENT_SUP_01",
        "kind": "GRB",
        "known_candidates": ["CAND_01", "CAND_02"],
        "checkpoints": [("24h", 24.0)],
        "pipeline1_and_astrometry": {"24h": {"candidates": {}}},
        "batches": [
            {
                "t_end_hours": 12.0,
                "circulars": [
                    {
                        "circ_id": "CIRC_001",
                        "dt_hours": 12.0,
                        "subject": "Spectroscopy of CAND_01 and CAND_02",
                        "body": (
                            "Optical spectroscopy of CAND_01 reveals a fading afterglow at z = 1.42. "
                            "Meanwhile CAND_02 is classified as a foreground Type Ia supernova at z = 0.03."
                        ),
                    }
                ],
            }
        ],
    }


def test_guard_repair_recovers_paraphrased_quote_and_preserves_attempt1() -> None:
    calls: list[str] = []

    def fake_llm(sys_p: str, user_p: str) -> str:
        calls.append(user_p)
        if len(calls) == 1:
            # CAND_01 has valid verbatim quote; CAND_02 has paraphrased quote -> rejected!
            return json.dumps(
                {
                    "event_status_update": None,
                    "candidate_updates": [
                        {
                            "cand_id": "CAND_01",
                            "status": "confirmed_counterpart",
                            "reason": "spec_z",
                            "circ_id": "CIRC_001",
                            "quote": "fading afterglow at z = 1.42",
                        },
                        {
                            "cand_id": "CAND_02",
                            "status": "vetoed_contaminant",
                            "reason": "sn_ia",
                            "circ_id": "CIRC_001",
                            "quote": "paraphrased supernova not matching text",
                        },
                    ],
                }
            )
        assert "SUPERVISOR GUARD FEEDBACK" in user_p
        assert "quote_fail:CAND_02@CIRC_001" in user_p
        # Repair returns exact verbatim quote for CAND_02
        return json.dumps(
            {
                "event_status_update": None,
                "candidate_updates": [
                    {
                        "cand_id": "CAND_02",
                        "status": "vetoed_contaminant",
                        "reason": "sn_ia",
                        "circ_id": "CIRC_001",
                        "quote": "foreground Type Ia supernova at z = 0.03",
                    }
                ],
            }
        )

    runner = MultiPipelineCampaignRunner(use_llm=True, llm_fn=fake_llm, guard_repair=True)
    out = runner.run_episode(_sample_episode())
    assert len(calls) == 2
    assert out["candidates"]["CAND_01"]["status"] == "confirmed_counterpart"
    assert out["candidates"]["CAND_01"]["source"] == "llm_gcn"
    assert out["candidates"]["CAND_02"]["status"] == "vetoed_contaminant"
    assert out["candidates"]["CAND_02"]["source"] == "llm_gcn_repaired"
    assert out["operational"]["n_repair_turns"] == 1
    assert out["operational"]["n_repair_recovered"] == 1


def test_deterministic_consensus_union_and_conflict_safety() -> None:
    snap_a = {
        "event_status": "active",
        "candidates": {
            "CAND_01": {"status": "confirmed_counterpart", "circ_id": "CIRC_001", "quote": "fading afterglow at z = 1.42"},
            "CAND_02": {"status": "active_too"},
            "CAND_03": {"status": "confirmed_counterpart", "circ_id": "CIRC_002", "quote": "possible match"},
        },
    }
    snap_b = {
        "event_status": "active",
        "candidates": {
            "CAND_01": {"status": "confirmed_counterpart", "circ_id": "CIRC_001", "quote": "fading afterglow at z = 1.42"},
            "CAND_02": {"status": "vetoed_contaminant", "circ_id": "CIRC_001", "quote": "foreground Type Ia supernova at z = 0.03"},
            "CAND_03": {"status": "vetoed_contaminant", "circ_id": "CIRC_002", "quote": "known cluster source"},
        },
    }
    u = combine_specialist_snapshots(snap_a, snap_b, mode="union")
    assert u["candidates"]["CAND_01"]["status"] == "confirmed_counterpart"
    assert u["candidates"]["CAND_02"]["status"] == "vetoed_contaminant"
    # Direct confirm-vs-veto conflict MUST abstain safely
    assert u["candidates"]["CAND_03"]["status"] == "active_too"
    assert u["direct_conflicts"] == ["CAND_03"]
    assert u["asymmetric_disagreements"] == ["CAND_02"]

    inter = combine_specialist_snapshots(snap_a, snap_b, mode="intersection")
    assert inter["candidates"]["CAND_01"]["status"] == "confirmed_counterpart"
    assert inter["candidates"]["CAND_02"]["status"] == "active_too"
    assert inter["candidates"]["CAND_03"]["status"] == "active_too"


def test_selective_conflict_arbiter_fires_only_on_direct_conflict_and_enforces_guard() -> None:
    circs = [
        {
            "circ_id": "CIRC_001",
            "subject": "Follow-up",
            "body": "CAND_01 shows a fading afterglow. CAND_02 is a Type Ia supernova. CAND_03 coincides with a known persistent cluster.",
        }
    ]
    snap_a = {
        "event_status": "active",
        "candidates": {
            "CAND_01": {"status": "confirmed_counterpart"},
            "CAND_02": {"status": "active_too"},
            "CAND_03": {"status": "confirmed_counterpart", "circ_id": "CIRC_001", "quote": "coincides with a known persistent cluster"},
        },
    }
    snap_b = {
        "event_status": "active",
        "candidates": {
            "CAND_01": {"status": "confirmed_counterpart"},
            "CAND_02": {"status": "vetoed_contaminant", "circ_id": "CIRC_001", "quote": "CAND_02 is a Type Ia supernova"},
            "CAND_03": {"status": "vetoed_contaminant", "circ_id": "CIRC_001", "quote": "known persistent cluster"},
        },
    }

    seen_prompts: list[str] = []

    def good_arbiter(sys_p: str, user_p: str) -> str:
        assert sys_p == ARBITER_SYSTEM_PROMPT
        seen_prompts.append(user_p)
        return json.dumps(
            {
                "final_status": "vetoed_contaminant",
                "reason": "known_persistent_source",
                "circ_id": "CIRC_001",
                "quote": "CAND_03 coincides with a known persistent cluster",
                "adjudication_note": "Known persistent cluster rules out new transient.",
            }
        )

    arb = SelectiveConflictArbiter(good_arbiter, policy="direct_conflicts_only")
    res = arb.resolve_snapshot(
        episode_label="EVENT_SUP_02",
        known_candidates=["CAND_01", "CAND_02", "CAND_03"],
        snap_1=snap_a,
        snap_2=snap_b,
        causal_circulars=circs,
    )
    # Only CAND_03 (direct conflict) triggered an LLM call; CAND_02 resolved via zero-token union!
    assert len(seen_prompts) == 1
    assert res["arbitration"]["n_calls"] == 1
    assert res["candidates"]["CAND_02"]["status"] == "vetoed_contaminant"
    assert res["candidates"]["CAND_03"]["status"] == "vetoed_contaminant"
    assert res["candidates"]["CAND_03"]["source"] == "arbiter_verified"

    # Hallucinated arbiter quote MUST safely fall back to active_too
    def bad_arbiter(sys_p: str, user_p: str) -> str:
        return json.dumps(
            {
                "final_status": "vetoed_contaminant",
                "reason": "fake",
                "circ_id": "CIRC_001",
                "quote": "completely hallucinated text absent from circular",
            }
        )

    arb_bad = SelectiveConflictArbiter(bad_arbiter, policy="direct_conflicts_only")
    res_bad = arb_bad.resolve_snapshot(
        episode_label="EVENT_SUP_02",
        known_candidates=["CAND_01", "CAND_02", "CAND_03"],
        snap_1=snap_a,
        snap_2=snap_b,
        causal_circulars=circs,
    )
    assert res_bad["candidates"]["CAND_03"]["status"] == "active_too"
    assert res_bad["arbitration"]["n_guard_rejected"] == 1
