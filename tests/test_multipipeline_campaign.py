"""Tests for MultiPipelineCampaignRunner, zero-label CLI, and track-campaign CLI."""

from __future__ import annotations

import json

from applecider_agents.cli import main as cli_main
from applecider_agents.multimessenger.campaign import MultiPipelineCampaignRunner


def _sample_episode():
    return {
        "episode_label": "EVENT_01",
        "kind": "GRB",
        "known_candidates": ["CAND_01", "CAND_02"],
        "checkpoints": [("24h", 24.0), ("72h", 72.0)],
        "pipeline1_and_astrometry": {
            "24h": {
                "candidates": {
                    "CAND_01": {
                        "pre_trigger_veto": False,
                        "has_local_phot": True,
                        "n_det_post": 2,
                        "fade_mag_per_day": 1.4,
                    },
                    "CAND_02": {
                        "pre_trigger_veto": True,
                        "has_local_phot": True,
                        "n_det_post": 1,
                        "fade_mag_per_day": 0.0,
                    },
                }
            },
            "72h": {
                "candidates": {
                    "CAND_01": {
                        "pre_trigger_veto": False,
                        "xrt_coincident": True,
                        "n_det_post": 3,
                    },
                    "CAND_02": {
                        "pre_trigger_veto": True,
                        "has_local_phot": True,
                        "n_det_post": 1,
                    },
                }
            },
        },
        "batches": [
            {
                "batch_index": 0,
                "t_end_hours": 18.0,
                "circulars": [
                    {
                        "circ_anon_id": "CIRC_001",
                        "dt_hours": 18.0,
                        "subject_anon": "Spectroscopy of CAND_01 and CAND_02",
                        "body_anon": (
                            "We confirm CAND_01 as the optical afterglow at spectroscopic redshift z=1.42. "
                            "CAND_02 was also observed in the field."
                        ),
                    }
                ],
            }
        ],
    }


def test_multipipeline_campaign_llm_with_provenance_and_optical_override():
    # Mock LLM tries to confirm both CAND_01 (valid) and CAND_02 (has optical pre-trigger veto!)
    # plus emits one hallucinated candidate CAND_99 that ProvenanceGuard must reject.
    def fake_llm(_sys_p: str, _usr_p: str) -> str:
        return json.dumps(
            {
                "event_status_update": None,
                "candidate_updates": [
                    {
                        "cand_id": "CAND_01",
                        "status": "confirmed_counterpart",
                        "reason": "spectroscopic_redshift",
                        "circ_id": "CIRC_001",
                        "quote": "confirm CAND_01 as the optical afterglow at spectroscopic redshift z=1.42",
                    },
                    {
                        "cand_id": "CAND_02",
                        "status": "confirmed_counterpart",
                        "reason": "field_detection",
                        "circ_id": "CIRC_001",
                        "quote": "CAND_02 was also observed in the field",
                    },
                    {
                        "cand_id": "CAND_99",
                        "status": "vetoed_contaminant",
                        "reason": "hallucinated",
                        "circ_id": "CIRC_001",
                        "quote": "CAND_02 was also observed in the field",
                    },
                ],
            }
        )

    runner = MultiPipelineCampaignRunner(use_llm=True, llm_fn=fake_llm)
    out = runner.run_episode(_sample_episode())
    assert out["event_status"] == "active"
    assert out["candidates"]["CAND_01"]["status"] == "confirmed_counterpart"
    # Optical pre-trigger override MUST block the erroneous GCN confirmation on CAND_02
    assert out["candidates"]["CAND_02"]["status"] == "vetoed_contaminant"
    assert out["candidates"]["CAND_02"]["source"] == "optical_pre_trigger"
    assert out["guard"]["accepted"] == 2
    assert out["guard"]["rejected"] == 1


def test_cli_zero_label_and_track_campaign(tmp_path, capsys):
    prog = tmp_path / "rule.py"
    prog.write_text("def score(f):\n    return float(f.get('fade', 0.0))\n")
    feats = tmp_path / "feats.json"
    feats.write_text(json.dumps([{"fade": 0.1}, {"fade": 2.4}]))
    ml = tmp_path / "ml.json"
    ml.write_text(json.dumps([0.2, 0.9]))

    cli_main(["zero-label", "score", str(prog), str(feats), "--ml-scores", str(ml)])
    out = json.loads(capsys.readouterr().out)
    assert out["error"] is None
    assert out["combined_ranks"][1] > out["combined_ranks"][0]

    dets = tmp_path / "dets.json"
    dets.write_text(json.dumps([[60000.0, 1, 18.5, 0.05], [60000.5, 1, 19.5, 0.05]]))
    cli_main(["zero-label", "intranight", str(dets), "--t-cut", "60002.0"])
    in_out = json.loads(capsys.readouterr().out)
    assert in_out["intranight_max_fade_mag_per_day"] >= 1.5

    ep = tmp_path / "ep.json"
    ep.write_text(json.dumps(_sample_episode()))
    cli_main(["multimessenger", "track-campaign", str(ep)])
    c_out = json.loads(capsys.readouterr().out)
    assert c_out["candidates"]["CAND_02"]["status"] == "vetoed_contaminant"
    assert c_out["candidates"]["CAND_01"]["status"] == "confirmed_counterpart"
