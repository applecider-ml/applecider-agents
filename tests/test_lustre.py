"""Offline unit tests for the LUSTRE open-model light-curve evaluation & validation module."""
from __future__ import annotations

import json
import numpy as np
import pytest

from applecider_agents.core import blind, registry
from applecider_agents.lustre import (
    PhysicsResponseValidator,
    ShrinkageDisguiseDetector,
    StandardizedMaxMondrianCalibrator,
    ask_and_validate_open_model,
    prompt_leak_scan,
    serialize_blind_lightcurve,
)


def _synthetic_events() -> np.ndarray:
    arr = np.zeros((10, 15), dtype=float)
    arr[:, 0] = np.linspace(0.0, 12.0, 10)          # dt
    arr[:, 2] = np.array([0, 1] * 5, dtype=float)   # g, r
    arr[:, 3] = np.array([1.7, 1.75, 2.3, 2.32, 2.05, 2.04, 1.80, 1.79, 1.55, 1.54])  # logflux
    arr[:, 4] = 0.03                                # logflux_err
    return arr


def test_lustre_registered_in_model_registry() -> None:
    agent = registry.get("lustre")
    assert agent.name == "lustre"
    assert len(agent.tools) == 2


def test_blind_serialization_and_causal_color_recomputation() -> None:
    ev = _synthetic_events()
    ev[0, 8] = -0.55
    ev[0, 12] = 1.0  # cached post-cutoff color
    prompt, summary = serialize_blind_lightcurve(ev, context={"host_sep": 1.4, "M_pseudo": -19.2}, horizon_days=0.5)
    assert summary["n_det"] == 1
    assert summary["g_minus_r"] is None
    assert prompt_leak_scan(prompt) == []

    blind.register("obj_0001", ev, {"host_sep": 1.4, "M_pseudo": -19.2, "ra": 182.345, "dec": 14.678})
    leaks = blind.leak_scan(
        "obj_0001",
        "ZTF24abcdefg",
        ra=182.345,
        dec=14.678,
        tool_names=("get_photometry", "get_context", "light_curve_history", "lustre_inspect_lightcurve"),
        model="lustre",
    )
    assert leaks == []


def test_physics_validator_catches_boilerplate_and_mpseudo_impostor() -> None:
    ev = _synthetic_events()
    _, summary = serialize_blind_lightcurve(ev, horizon_days=100.0)
    prv = PhysicsResponseValidator()

    boiler = prv.validate("Looks like a normal supernova. Final Class: SN_Ia", summary, {})
    assert not boiler.passed
    assert any("MF_NO_POSITIVE_MEASUREMENT_EVIDENCE" in v for v in boiler.violations)

    impostor_ctx = {"M_pseudo": -21.9, "host_sep": 2.1}
    bad_slsn = (
        "Observations span 12.0 days across 10 detections in [g,r] with rise=2.7d and decline=0.21 mag/d. "
        "Because M_pseudo=-21.9, this is a superluminous supernova.\nFinal Class: SLSN"
    )
    res_bad = prv.validate(bad_slsn, summary, impostor_ctx)
    assert not res_bad.passed
    assert any("PI_MPSEUDO_IMPOSTOR_TRAP" in v for v in res_bad.violations)

    good_ia = (
        "Observations span 12.0 days across 10 detections in [g,r] (SNR=14.5, rise=2.7d, fast post-peak decline, multi-band trajectory). "
        "Despite noisy host photo-z M_pseudo=-21.9, fast thermonuclear timescale rules out SLSN.\nFinal Class: SN_Ia"
    )
    assert prv.validate(good_ia, summary, impostor_ctx).passed


def test_validator_in_the_loop_repairs_open_model_response(monkeypatch: pytest.MonkeyPatch) -> None:
    ev = _synthetic_events()
    ctx = {"M_pseudo": -21.7, "host_sep": 2.0}
    replies = iter([
        "Span 12.0 days, 10 detections, rise 2.7d, fast fade; M_pseudo=-21.7 means SLSN.\nFinal Class: SLSN",
        "Observations span 12.0 days with 10 detections in g and r (rise=2.7d, rapid decline). Photo-z M_pseudo outlier discounted.\nFinal Class: SN_Ia",
    ])
    monkeypatch.setattr(
        "applecider_agents.lustre.open_lc_eval._chat_completion",
        lambda messages, base_url, model, api_key="": next(replies),
    )
    out = ask_and_validate_open_model(ev, context=ctx, base_url="http://localhost:8000/v1", model="open-qwen")
    assert out["repair_turns"] == 1
    assert out["validation"]["passed"] is True
    assert out["predicted_class"] == "SN_Ia"


def test_standardized_max_mondrian_and_disguise_detector() -> None:
    rng = np.random.default_rng(0)
    y = np.array([0] * 80 + [1] * 30 + [2] * 12 + [3] * 10 + [4] * 12 + [5] * 12)
    strata = rng.integers(0, 3, size=len(y))
    logits = rng.normal(scale=0.7, size=(len(y), 6))
    logits[np.arange(len(y)), y] += 1.7
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)

    cal = StandardizedMaxMondrianCalibrator(alpha=0.10).fit(probs, y, strata)
    sets = cal.predict_sets(probs, strata)
    tde_cov = np.mean(sets[y == 3, 3])
    assert tde_cov >= 0.90
    assert np.mean(sets.sum(axis=1)) < 4.5

    h_tr = rng.normal(size=(len(y), 16))
    cg_tr = rng.normal(size=(len(y), 3))
    det = ShrinkageDisguiseDetector().fit(h_tr, y, cg_tr, n_classes=6)
    sc = det.score(h_tr[:5], cg_tr[:5])
    assert sc.shape == (5,) and np.all(np.isfinite(sc))
