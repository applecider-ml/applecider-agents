"""Comprehensive offline tests for all AppleCiDEr multi-messenger tools and evidence-gated falsifier."""
from __future__ import annotations

import unittest

from applecider_agents.collaboration.falsifier import apply_evidence_gated_falsifier
from applecider_agents.multimessenger import (
    annulus_contains,
    check_cross_modal_contradictions,
    conditional_distance_cdf,
    evaluate_archival_evidence,
    evaluate_kn_candidate,
    filter_grb_candidates,
    ingest_circex_records,
    parse_grb_circulars,
    parse_gw_circulars,
    predict_opt_mag_from_xray,
    redshift_to_lumdist_mpc,
    resolve_wide_host,
)


class TestMultimessengerAndFalsifier(unittest.TestCase):
    def test_grb_filter_drb_and_second_detection(self):
        cands = [
            {"obj_id": "ZTF_artefact", "ra": 10.0, "dec": 0.0, "drb": 0.02, "n_detections": 1},
            {"obj_id": "ZTF_single_ok", "ra": 10.1, "dec": 0.1, "drb": 0.99, "n_detections": 1},
            {"obj_id": "ZTF_pair_ag", "ra": 10.05, "dec": 0.02, "drb": 0.98, "n_detections": 2, "fade_rate_mag_per_day": 1.4},
            {"obj_id": "ZTF_outside", "ra": 25.0, "dec": 0.0, "drb": 0.99, "n_detections": 2},
        ]
        res = filter_grb_candidates(cands, min_drb=0.5, localization={"ra": 10.0, "dec": 0.0, "radius_deg": 0.5})
        self.assertEqual(res["n_kept"], 2)
        self.assertEqual(res["kept"][0]["obj_id"], "ZTF_pair_ag")
        self.assertEqual(res["kept"][0]["tier"], "confirmed_multi_detection")
        self.assertEqual(res["kept"][1]["obj_id"], "ZTF_single_ok")

    def test_kn_vetoes_and_forced_fade(self):
        trig = 60700.0
        rec_pre = {
            "objectId": "LSST_pre",
            "candidate": {"midpointMjdTai": 60700.5, "band": "r", "psfFlux": 50000.0, "psfFluxErr": 2000.0},
            "prv_candidates": [{"midpointMjdTai": 60695.0, "band": "r", "psfFlux": 40000.0, "psfFluxErr": 2000.0}],
            "properties": {},
            "cross_matches": {},
        }
        out_pre = evaluate_kn_candidate(rec_pre, trigger_mjd=trig)
        self.assertEqual(out_pre["status"], "vetoed")
        self.assertIn("detected_before_trigger", out_pre["vetoes"])

        rec_kn = {
            "objectId": "LSST_kn",
            "candidate": {"midpointMjdTai": 60700.2, "band": "g", "psfFlux": 80000.0, "psfFluxErr": 2000.0},
            "prv_candidates": [],
            "fp_hists": [{"midpointMjdTai": 60701.2, "band": "g", "psfFlux": 5000.0, "psfFluxErr": 2000.0}],
            "properties": {"star": False, "rock": False},
            "cross_matches": {},
        }
        out_kn = evaluate_kn_candidate(rec_kn, trigger_mjd=trig)
        self.assertEqual(out_kn["status"], "fast_fading_candidate")
        self.assertGreater(out_kn["forced_fade"]["max_forced_fade_mag_per_day"], 1.5)
        self.assertIn("red/NIR", out_kn["suggested_action"])

    def test_gcn_gw_and_grb_parsers_and_beta_ox_gate(self):
        gw_circs = [
            {"circularId": 50001, "subject": "S990101aa ZTF candidates", "body": "AT2029abc / ZTF29aaaaaaa found in skymap."},
            {"circularId": 50002, "subject": "S990101aa spectroscopy", "body": "AT 2029abc is a Type Ia supernova, ruling it out."},
        ]
        gw = parse_gw_circulars("S990101aa", gw_circs)
        self.assertEqual(len(gw["candidates"]), 1)
        self.assertEqual(gw["candidates"][0]["status"], "ruled_out_spectroscopy")
        self.assertIn("ZTF29aaaaaaa", gw["candidates"][0]["aliases"])

        grb_circs = [
            {
                "circularId": 60001,
                "subject": "GRB 991231X Fermi/IPN/XRT",
                "body": (
                    "Duration T90 = 0.6 s. IPN annulus centered at RA(2000)=100.00 deg, Dec(2000)=0.00 deg "
                    "with radius 10.00 deg +/- 0.20 deg. Swift-XRT flux 1.0 x 10^-11 erg cm^-2 s^-1. "
                    "BOOTES upper limit R > 19.5."
                ),
            }
        ]
        grb = parse_grb_circulars("GRB 991231X", grb_circs)
        self.assertEqual(grb["duration"]["duration_class"], "short")
        self.assertTrue(annulus_contains(110.0, 0.0, 100.0, 0.0, 10.0, 0.2))
        self.assertIsNotNone(predict_opt_mag_from_xray(1e-11, t_obs_h=2.0))
        # Early prompt tail must be gated out
        self.assertIsNone(predict_opt_mag_from_xray(1e-11, t_obs_h=0.05))
        self.assertIsNone(predict_opt_mag_from_xray(5e-9, t_obs_h=2.0))
        self.assertEqual(len(grb["xray_constraints"]), 1)
        self.assertEqual(len(grb["optical_reports"]), 1)

    def test_skymap_3d_conditional_distance_math(self):
        d = redshift_to_lumdist_mpc(0.227)
        self.assertIsNotNone(d)
        self.assertTrue(1050 < d < 1200)
        # Background SN at 1130 Mpc vs 200 +/- 50 Mpc GW skymap must have tiny two-sided p
        bad = conditional_distance_cdf(1130.0, 200.0, 50.0)
        self.assertLess(bad["two_sided_p"], 0.001)
        self.assertGreater(bad["z_score"], 5.0)
        # In-volume counterpart at 210 Mpc must be consistent
        good = conditional_distance_cdf(210.0, 200.0, 50.0)
        self.assertGreater(good["two_sided_p"], 0.2)

    def test_wide_host_resolver_boom_ned(self):
        # Ca-rich transient 20 kpc from a 40 Mpc elliptical (sep ~ 103 arcsec)
        rec = {
            "cross_matches": {
                "NED": [
                    {"ObjectName": "NGC_TEST_E", "DistMpc": 40.0, "distance_arcsec": 103.0, "Diam": 2.0, "Mstar": 10.8, "Type": "E"},
                    {"ObjectName": "MW_DWARF_SAT", "DistMpc": 0.1, "distance_arcsec": 5.0, "Diam": 10.0},
                ]
            }
        }
        res = resolve_wide_host(180.0, 10.0, peak_mag=17.5, boom_record=rec)
        self.assertIsNotNone(res["best_host"])
        self.assertEqual(res["best_host"]["name"], "NGC_TEST_E")
        self.assertIn("ca_rich_outskirts_regime", res["physical_regimes"])

    def test_archival_mdwarf_cv_and_wise_progenitor(self):
        # Faint red M-dwarf flare on empty sky (S250206dm failure mode)
        rec_md = {
            "objectId": "LSST_flare",
            "candidate": {"midpointMjdTai": 60710.0},
            "cross_matches": {
                "LS_DR10": [{"distance_arcsec": 0.4, "type": "PSF", "mag_r": 22.1, "mag_i": 20.9, "mag_z": 20.1}],
            },
        }
        av_md = evaluate_archival_evidence(rec_md, trigger_mjd=60709.5)
        self.assertIn("faint_red_mdwarf_stellar_counterpart", av_md["vetoes"])

        # Dusty mid-IR ILRT progenitor (not multi-year AGN)
        rec_ilrt = {
            "objectId": "ZTF_ilrt",
            "candidate": {"jd": 2460700.5},
            "cross_matches": {"AllWISE": [{"distance_arcsec": 0.6, "w1mpro": 15.2, "w2mpro": 14.3}]},
        }
        av_ilrt = evaluate_archival_evidence(rec_ilrt)
        self.assertEqual(av_ilrt["vetoes"], [])
        self.assertTrue(any("dusty_ilrt" in h for h in av_ilrt["progenitor_hints"]))

    def test_cross_modal_contradictions_and_dual_routing(self):
        # Spectrum says SN II, but host M_peak = -13.8 (ILRT/LRN gap!)
        cm = check_cross_modal_contradictions(flare_class="SN_CC", astranet_class="II", m_peak=-13.8, fade_rate_mag_per_day=0.05)
        self.assertTrue(cm["has_contradiction"])
        self.assertEqual(cm["contradictions"][0]["kind"], "underluminous_for_class")
        self.assertTrue(cm["escalate_priority"])

        # Near-axis GW KN + afterglow sum (blue + fast fading) triggers dual routing
        cm_gw = check_cross_modal_contradictions(fade_rate_mag_per_day=0.9, color_g_minus_r=0.05, gw_trigger_active=True)
        self.assertIn("dual_route_kn_and_afterglow_sum", cm_gw["routing_flags"])
        self.assertTrue(cm_gw["escalate_priority"])

    def test_evidence_gated_falsifier_vetoes_and_escalations(self):
        rep = {"obj_id": "ZTF29aaaaaaa", "verdict": "ordinary", "priority": 1}
        # Cross-modal contradiction escalates priority (never subjective downgrade)
        cm = check_cross_modal_contradictions(flare_class="SN_Ia", astranet_class="II", m_peak=-14.0)
        res_esc = apply_evidence_gated_falsifier(rep, channel="rare_anomaly", cross_modal_eval=cm)
        self.assertFalse(res_esc["falsified"])
        self.assertEqual(res_esc["revised_priority"], 2)
        self.assertTrue(len(res_esc["escalations"]) >= 2)

        # 3D skymap distance mismatch falsifies GW candidate
        res_3d = apply_evidence_gated_falsifier(
            rep,
            channel="gw_kilonova",
            skymap_3d_eval={"vetoes": ["distance_inconsistent_3d_skymap"], "host_dist_mpc": 1130.0},
        )
        self.assertTrue(res_3d["falsified"])
        self.assertEqual(res_3d["revised_priority"], 0)

    def test_ingest_circex_records_schema(self):
        flat_circex = {
            "circularId": 39101,
            "redshift": 0.65,
            "photometry": [
                {"filter": "r", "mag": 19.42, "mag_error": 0.05, "instrument": "NOT", "obs_mjd": 60701.2},
            ],
        }
        nested_gcn_schema = {
            "circular_id": 39102,
            "data": {
                "targets": [{"event_name": "at2025abc", "ra": 180.25, "dec": -12.5, "radius_arcsec": 1.8}],
                "photometry": [
                    {"filter": "ztfg", "mag": 20.1, "mag_error": 0.08, "instrument": "ZTF"},
                    {"filter": "ztfr", "limiting_mag": 21.3, "instrument": "ZTF"},
                ],
            },
        }
        res = ingest_circex_records([flat_circex, nested_gcn_schema])
        self.assertEqual(res["records_ingested"], 2)
        self.assertEqual(len(res["optical_reports"]), 3)
        self.assertEqual(res["optical_reports"][0]["report_type"], "detection")
        self.assertEqual(res["optical_reports"][2]["report_type"], "upper_limit")
        self.assertEqual(res["redshift"]["z"], 0.65)
        self.assertEqual(res["candidates"], ["AT 2025abc"])
        self.assertAlmostEqual(res["localizations"][0]["radius_deg"], 1.8 / 3600.0, places=7)

    def test_parse_grb_circulars_with_circex_records(self):
        raw_circs = [
            {
                "circularId": 40001,
                "subject": "GRB 250202A: Swift-XRT afterglow",
                "body": "Swift-BAT T90 is 12.4 s. XRT flux is 2.0e-11 erg cm^-2 s^-1 in 0.3-10 keV.",
            }
        ]
        circex_recs = [
            {
                "circularId": 40002,
                "photometry": [
                    {"filter": "r", "mag": 18.85, "instrument": "LT"},
                    {"filter": "i", "limiting_mag": 20.6, "instrument": "LT"},
                ],
            }
        ]
        res = parse_grb_circulars("GRB 250202A", raw_circs, circex_records=circex_recs)
        self.assertEqual(res["duration"]["t90_s"], 12.4)
        self.assertEqual(len(res["xray_constraints"]), 1)
        self.assertEqual(len(res["optical_reports"]), 2)
        self.assertEqual(res["circex_ingested"], 1)


if __name__ == "__main__":
    unittest.main()
