"""Tests for optional flare lazy imports, OpenAI provider retries/JSON recovery, and blinding."""

from __future__ import annotations

import io
import json
import urllib.error
from types import SimpleNamespace

import numpy as np
import pytest

from applecider_agents.core import blind as B
from applecider_agents.core import config as C
from applecider_agents.core import data as D
from applecider_agents.core import provider as P
from applecider_agents.core.report import Report


def test_core_data_works_with_seeded_data_without_flare():
    D.seed(
        "ZTF26seeded",
        np.array([[0.0, 1.0, 19.2, 0.05] + [0.0] * 11]),
        {"host_sep": 0.9},
        metadata={"coordinates": (150.0, 2.0)},
        history={
            "found": True,
            "n_detections": 1,
            "activity_span_days": 0.0,
            "n_per_band": {"g": 1},
        },
    )
    assert len(D.events("ZTF26seeded", horizon_days=2.0)) == 1
    assert D.context("ZTF26seeded")["host_sep"] == 0.9
    assert D.coords("ZTF26seeded") == (150.0, 2.0)


def test_provider_retries_on_http_429_and_respects_retry_after(monkeypatch):
    monkeypatch.setattr(C, "BASE_URL", "http://localhost:9999/v1")
    monkeypatch.setattr(C, "REQUEST_RETRIES", 2)
    monkeypatch.setattr(C, "RETRY_BACKOFF_S", 0.01)
    sleeps: list[float] = []
    monkeypatch.setattr(P.time, "sleep", lambda s: sleeps.append(s))

    attempts = {"n": 0}

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=None):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(
                req.full_url,
                429,
                "Too Many Requests",
                hdrs={"Retry-After": "0.05"},
                fp=None,
            )
        return _Resp(json.dumps({"ok": True}).encode())

    monkeypatch.setattr(P.urllib.request, "urlopen", fake_urlopen)
    out = P._post("/chat/completions", {"model": "x"})
    assert out == {"ok": True}
    assert attempts["n"] == 2
    assert sleeps == [pytest.approx(0.05)]


def test_provider_recovers_latex_escapes_in_tool_arguments(monkeypatch):
    monkeypatch.setattr(C, "BASE_URL", "http://localhost:1/v1")
    monkeypatch.setattr(C, "MODEL", "open-weight")
    raw_args = (
        '{"obj_id": "obj_0001", "verdict": "anomaly_review", "priority": 2, '
        '"flare_label": "SLSN", "prediction_set": ["SLSN"], "credibility": 0.4, '
        '"energy_percentile": 98.0, "summary": "M = -22.3 \\pm 0.2 mag", '
        '"evidence": [{"tool": "probe", "fact": "z\\_host = 0.37"}], '
        '"suggested_action": "spectrum", "caveats": []}'
    )
    reply = {
        "model": "open-weight",
        "usage": {"prompt_tokens": 5, "completion_tokens": 5},
        "choices": [
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "function": {"name": P.SUBMIT, "arguments": raw_args},
                        }
                    ],
                }
            }
        ],
    }
    monkeypatch.setattr(P, "_post", lambda path, payload: reply)
    tool = SimpleNamespace(
        name="probe",
        description="d",
        input_schema={"type": "object"},
        call=lambda a: {},
    )
    rep, _ = P.run("sys", "user", [tool], Report)
    assert isinstance(rep, Report)
    assert r"\pm" in rep.summary


def test_blind_candidate_card_and_leak_scanner():
    raw = {
        "obj_id": "ZTF22aaylnhq",
        "tns_name": "SN 2022qmx",
        "ra": 264.33,
        "dec": 17.28,
        "transient_spec_z": 0.3544,
        "human_classification": "SN Ia",
        "host_z_spec": 0.226,
        "boom_alerts": [{"dt": 0.0, "mag": 18.5}],
    }
    card = B.blind_candidate_card("GLSN_001", raw, in_legacy_footprint=False)
    assert card["anon_id"] == "GLSN_001"
    assert card["in_legacy_footprint"] is False
    assert card["photometry_source"] == "difference_imaging_alerts"
    assert (
        "ra" not in card and "tns_name" not in card and "transient_spec_z" not in card
    )
    assert (
        B.scan_text_for_leaks(
            json.dumps(card), forbidden=("ZTF22aaylnhq", "SN 2022qmx")
        )
        == []
    )
    bad = B.scan_text_for_leaks(
        "GW170817 in NGC 4993 at MJD 57982.5 (GOTO26abc)", forbidden=()
    )
    assert any("GW170817" in x for x in bad)
    assert any("NGC 4993" in x for x in bad)
    assert any("mjd_like" in x for x in bad)
