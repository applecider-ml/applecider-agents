"""Tests for the zero-label phenomenological discovery layer."""

from __future__ import annotations

import numpy as np
import pytest

from applecider_agents.zero_label import (
    audit_known_pool_contamination,
    build_author_prompt,
    build_refiner_prompt,
    combine_ml_and_agent_ranks,
    compile_scoring_program,
    empirical_percentile_rank,
    extract_intranight_features,
    extract_python_code,
    rank_average_programs,
    run_scoring_program,
    summarize_known_class_distributions,
    verify_causal_invariance,
)


def test_ast_sandbox_blocks_unsafe_constructs():
    for bad_src in [
        "import os\ndef score(f): return 1.0",
        "from math import sin\ndef score(f): return sin(1.0)",
        "def score(f): return open('/etc/passwd')",
        "def score(f): return f.__class__.__mro__",
        "class X: pass\ndef score(f): return 1.0",
        "def score(f): return eval('1+1')",
        "def score(f): print(f); return 1.0",
    ]:
        with pytest.raises(ValueError):
            compile_scoring_program(bad_src)


def test_ast_sandbox_executes_valid_scoring_program_and_handles_nan():
    src = """
def score(f):
    fade = f.get("intranight_max_fade_mag_per_day") or 0.0
    p_snia = f.get("ml_p_SN_Ia") or 0.0
    return math.log1p(max(fade, 0.0)) - 2.0 * p_snia
"""
    rows = [
        {"intranight_max_fade_mag_per_day": 1.8, "ml_p_SN_Ia": 0.05},
        {"intranight_max_fade_mag_per_day": 0.02, "ml_p_SN_Ia": 0.90},
    ]
    scores, err = run_scoring_program(src, rows)
    assert err is None
    assert scores is not None and scores[0] > scores[1]

    # Non-finite output triggers error fill and fails when exceeding max_error_frac
    nan_src = "def score(f): return float('nan')"
    bad_scores, bad_err = run_scoring_program(nan_src, rows, max_error_frac=0.2)
    assert bad_scores is None and bad_err is not None


def test_rank_fusion_and_program_ensemble():
    ml = [0.1, 0.5, 0.9, 0.4]
    ag = [0.2, 0.95, 0.3, 0.1]
    ids = ["a", "b", "c", "d"]
    c = combine_ml_and_agent_ranks(ml, ag, ids=ids)
    # Object "b" ranks high in both ML (#2) and agent (#1) -> top combined score
    assert int(np.argmax(c)) == 1
    assert np.all((c >= 0.0) & (c <= 1.0))

    r1 = empirical_percentile_rank([1.0, 1.0, 2.0], ids=["x", "y", "z"])
    r2 = empirical_percentile_rank([1.0, 1.0, 2.0], ids=["x", "y", "z"])
    assert np.allclose(r1, r2)

    progs = [
        "def score(f): return float(f.get('x', 0.0))",
        "import os\ndef score(f): return 1.0",  # invalid -> skipped safely
        "def score(f): return 2.0 * float(f.get('x', 0.0))",
    ]
    ens = rank_average_programs(
        progs, [{"x": 1.0}, {"x": 5.0}, {"x": 2.0}], ids=["a", "b", "c"]
    )
    assert ens["n_valid"] == 2 and ens["n_total"] == 3 and len(ens["errors"]) == 1
    assert int(np.argmax(ens["scores"])) == 1


def test_causal_intranight_features_and_future_invariance():
    # Fast-fading red kilonova-like points within 2 d + later future points at +5 d
    dets = np.array(
        [
            [60000.00, 1.0, 18.50, 0.05],
            [60000.05, 2.0, 18.60, 0.05],
            [60000.40, 1.0, 19.30, 0.06],  # +0.8 mag in 0.4 d -> 2.0 mag/d fade
            [60001.20, 1.0, 20.50, 0.08],
            [60001.25, 2.0, 19.60, 0.07],  # rapid reddening in g-r
            [60005.00, 1.0, 16.00, 0.02],  # strictly after t_cut = 60002.0
        ]
    )
    feats = extract_intranight_features(dets, t_cut=60002.0)
    assert feats["intranight_max_fade_mag_per_day"] >= 1.5
    assert feats["raw_fade_max_snr"] > 5.0
    assert feats["g_r_change_2d_raw"] > 0.5
    assert verify_causal_invariance(dets, t_cut=60002.0) is True


def test_known_pool_auditor_and_zero_rare_leakage():
    rows = [{"x": float(i), "ml_p_CV": 0.9 if i < 2 else 0.05} for i in range(10)]
    labels = [
        "CV",
        "CV",
        "SN_Ia",
        "SN_Ia",
        "SN_CC",
        "SN_CC",
        "SLSN",
        "AGN",
        "TDE",
        "SN_Ia",
    ]
    table = summarize_known_class_distributions(rows, labels)
    assert "SN_Ia" in table and "CV" in table

    with pytest.raises(ValueError):
        summarize_known_class_distributions(rows[:2], ["SN_Ia", "kilonova"])

    audit = audit_known_pool_contamination(
        [10.0, 9.0, 1.0, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -1.0], labels, top_frac=0.2
    )
    assert audit["dominant_contaminant"] == "CV"
    assert audit["counts_by_known_class"]["CV"] == 2

    sys_p, usr_p = build_author_prompt("kilonovae", {"x": "fade rate"}, table)
    assert "zero labelled examples" in sys_p
    assert "kilonovae" in usr_p
    ref_p = build_refiner_prompt("def score(f): return 1.0", audit, "kilonovae")
    assert "dominant contaminant: CV" in ref_p
    assert (
        extract_python_code("Reasoning\n```python\ndef score(f):\n    return 1.0\n```")
        == "def score(f):\n    return 1.0"
    )
