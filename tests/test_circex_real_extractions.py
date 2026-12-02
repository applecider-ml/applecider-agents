"""`ingest_circex_records` on real `skyportal/Circex` output.

The fixture holds four public GCN circulars and the `CircularExtraction` that the Circex regex extractor
(commit 81283a9) returns for each, dumped with `model_dump(mode="json")`; null fields were removed to keep
the file small.
"""
import copy
import json
from pathlib import Path

import pytest

from applecider_agents.multimessenger import ingest_circex_records, parse_grb_circulars

FIX = json.loads((Path(__file__).parent / "fixtures" / "circex_real_extractions.json").read_text())
CIRCULARS = [f["circular"] for f in FIX]
RECORDS = [f["extraction"] for f in FIX]
BY_ID = {r["circular_id"]: r for r in RECORDS}


def test_reads_the_circular_extraction_layout():
    out = ingest_circex_records(RECORDS, CIRCULARS)
    assert out["events"] == ["GRB 190106A", "GRB 200826A"]
    loc = {l["circular_id"]: l for l in out["localizations"]}
    assert loc[23615]["ra"] == pytest.approx(29.8875) and loc[23615]["dec"] == pytest.approx(23.856667)
    assert loc[23615]["radius_stated"] is False
    assert out["redshift"]["z"] == pytest.approx(1.859) and out["redshift"]["circular_id"] == 23632
    assert out["redshift"]["redshift_type"] == "absorption"
    det = [o for o in out["optical_reports"] if o["circular_id"] == 23632]
    assert len(det) == 1 and det[0]["report_type"] == "detection" and det[0]["band"] == "r" and det[0]["mag"] == pytest.approx(19.47)
    x = out["xray_constraints"]
    # a 0.1 s image flux at prompt level: recorded, and no afterglow magnitude range is predicted from it
    assert len(x) == 1 and x[0]["flux_erg_cm2_s"] == pytest.approx(1.98e-8, rel=1e-6) and x[0]["predicted_r_mag_range"] is None


def test_error_ellipse_gives_the_semi_major_axis_in_degrees():
    out = ingest_circex_records([BY_ID[28291]], CIRCULARS)
    (loc,) = out["localizations"]
    assert loc["radius_deg"] == pytest.approx(0.225) and loc["radius_stated"] is True and loc["containment"] == pytest.approx(0.9)


def test_every_item_is_grounded_in_its_circular():
    out = ingest_circex_records(RECORDS, CIRCULARS)
    items = out["optical_reports"] + out["xray_constraints"] + out["localizations"] + [out["redshift"]]
    assert items and all(i["grounded"] is True and i["quote"] for i in items)
    assert out["stats"]["items_rejected"] == 0 and out["stats"]["items_unchecked"] == 0


def test_item_with_a_snippet_absent_from_the_circular_is_dropped():
    bad = copy.deepcopy(BY_ID[23632])
    bad["provenance"]["redshift"]["snippet"] = "z = 9.999 from a line that is not in this circular"
    out = ingest_circex_records([bad], CIRCULARS)
    assert out["redshift"] is None and out["stats"]["items_rejected"] == 1
    assert len(out["optical_reports"]) == 1


def test_without_the_circular_text_items_are_kept_and_marked_unchecked():
    out = ingest_circex_records([BY_ID[23632]])
    assert out["redshift"]["grounded"] is None and out["optical_reports"][0]["grounded"] is None


def test_record_flagged_as_retraction_is_skipped():
    out = ingest_circex_records([BY_ID[43640]], CIRCULARS)
    assert out["stats"]["records_retracted"] == 1 and not out["localizations"]


def test_merge_into_the_grb_constraints():
    cs = [c for c in CIRCULARS if c["circularId"] in (23615, 23632)]
    base = parse_grb_circulars("GRB 190106A", cs)
    both = parse_grb_circulars("GRB 190106A", cs, circex_records=[BY_ID[23615], BY_ID[23632]])
    assert len(both["optical_reports"]) >= len(base["optical_reports"])
    assert any(o.get("source") == "circex" and o["mag"] == pytest.approx(19.47) for o in both["optical_reports"])
    assert both["redshift"] and both["redshift"]["z"] == pytest.approx(1.859, abs=0.002)
    # the position that both parsers read from circular 23615 appears once
    n = sum(1 for l in both["localizations"] if l["circular_id"] == 23615 and abs(l["ra"] - 29.8875) < 1e-3)
    assert n == 1
    assert both["circex_stats"]["items_rejected"] == 0


@pytest.mark.parametrize("text,value", [
    ("T90 (15-350 keV) is 76.8 +- 2.4 sec (estimated error including systematics).", 76.8),
    ("Using cumulative rates, we measure a T90 of 6.4 (+0.1, -0.4) s.", 6.4),
    ("The T90 and T50 durations measured by the SGM data are 5.5 +/- 0.4 sec and 2.0 +/- 0.1 sec", 5.5),
    ("T90 duration in the [5-120] keV energy band of about 70 (-14, +16) s.", 70.0),
    ("a single pulse with a T90 of 8.6 +0.8/-0.8 s in the 15-5000 keV band", 8.6),
    ("with a duration (T90) of about 210 s (50-300 keV).", 210.0),
])
def test_t90_phrasings_of_the_instrument_teams(text, value):
    out = parse_grb_circulars("GRB 000000A", [{"circularId": 1, "subject": "GRB 000000A", "body": text}])
    assert out["duration"]["t90_s"] == pytest.approx(value)


def test_light_curve_duration_without_t90_is_not_a_t90():
    out = parse_grb_circulars("GRB 000000A", [{"circularId": 1, "subject": "GRB 000000A", "body": "The BAT light curve showed a complex structure with a duration of about 20 sec. T90 is not yet available."}])
    assert out["duration"] is None


@pytest.mark.parametrize("change", [{"redshift": 8.888}, {"is_limit": True}])
def test_genuine_quote_must_support_the_reported_redshift(change):
    record = copy.deepcopy(BY_ID[23632])
    record["redshift"].update(change)
    result = ingest_circex_records([record], CIRCULARS)
    assert result["redshift"] is None
    assert result["stats"]["items_rejected"] == 1
    assert len(result["optical_reports"]) == 1
