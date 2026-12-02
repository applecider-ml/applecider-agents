"""Regression tests built from real cases: public GCN circular sentences and the BOOM cross-match layout."""
from __future__ import annotations

import math
import unittest

from applecider_agents.collaboration.falsifier import apply_evidence_gated_falsifier
from applecider_agents.multimessenger import (
    evaluate_archival_evidence,
    evaluate_kn_candidate,
    extract_localizations,
    filter_grb_candidates,
    parse_grb_circulars,
    parse_gw_circulars,
    resolve_wide_host,
)

LVK = {
    "circularId": 39175,
    "subject": "LIGO/Virgo/KAGRA S250206dm: Identification of a GW compact binary merger candidate",
    "body": "The LIGO Scientific Collaboration, the Virgo Collaboration, and the KAGRA Collaboration report: "
            "We identified the compact binary merger candidate S250206dm. The 90% credible region is 547 deg2. "
            "The luminosity distance is 373 +/- 104 Mpc.",
}
ASTEROID_CHECK = {  # GCN 39286
    "circularId": 39286,
    "subject": "LIGO/Virgo/KAGRA S250206dm: continued in SOAR galaxy targeted observations and identification of one possible transient",
    "body": "We report one possible transient, AT2025ber, 22 arcsec from its putative host.\n\n"
            "From MPChecker, we do not find any known asteroid associated with AT2025ber. However, given the brightness "
            "of this event, and the fact that it was found in a single image, we caution the possibility that this is "
            "an uncatalogued asteroid.",
}
SPEC_CLASS = {  # GCN 39229
    "circularId": 39229,
    "subject": "LIGO/Virgo/KAGRA S250206dm: Spectroscopic Classification of AT2025bay and AT2025baz with Keck I/LRIS",
    "body": "ZTF25aaffyzc / AT2025bay shows broad features matching a Type Ia supernova before maximum at z = 0.19.\n"
            "ZTF25aaffzpx / AT2025baz matches a Cataclysmic Variable in the Milky Way and shows Balmer emission lines at z = 0.0.",
}
KN_COMPARISON = {  # GCN 30433, a GRB circular that cites the kilonova of GW170817 as a yardstick
    "circularId": 30433,
    "subject": "GRB 210704A: Gemini-North Infrared Source Detection",
    "body": "For comparison, we note that the expected approximate brightness for a kilonova of the same luminosity as "
            "GW170817/AT2017gfo at z~0.08 (Levan et al., GCN 30381) is K_AB ~ 22.5 mag at this epoch, and the source "
            "may lie in a background galaxy.",
}
KN_DISCOVERY = {
    "circularId": 21529,
    "subject": "LIGO/Virgo G298048: Potential optical counterpart discovered by Swope telescope",
    "body": "We report a transient, SSS17a / AT2017gfo, in NGC 4993 at a distance of 40 Mpc.",
}


class TestGwCircularRuleOuts(unittest.TestCase):
    def test_negated_asteroid_check_keeps_candidate_viable(self):
        gw = parse_gw_circulars("S250206dm", [LVK, ASTEROID_CHECK])
        ber = next(c for c in gw["candidates"] if c["primary_id"] == "AT 2025ber")
        self.assertEqual(ber["status"], "viable")

    def test_spectroscopic_classifications_still_rule_out(self):
        gw = parse_gw_circulars("S250206dm", [LVK, SPEC_CLASS])
        st = {c["primary_id"]: c for c in gw["candidates"]}
        self.assertEqual(st["AT 2025bay"]["status"], "ruled_out_spectroscopy")
        self.assertEqual(st["AT 2025baz"]["status"], "ruled_out_spectroscopy")
        self.assertIn("ZTF25aaffzpx", st["AT 2025baz"]["aliases"])
        self.assertTrue(st["AT 2025baz"]["quote_grounded"])

    def test_kilonova_cited_as_comparison_is_not_ruled_out(self):
        gw = parse_gw_circulars("GW170817", [KN_DISCOVERY, KN_COMPARISON], event_aliases=["G298048"])
        kn = next(c for c in gw["candidates"] if c["primary_id"] == "AT 2017gfo")
        self.assertEqual(kn["status"], "viable")
        rep = {"obj_id": "AT 2017gfo", "verdict": "anomaly_review", "priority": 3}
        res = apply_evidence_gated_falsifier(rep, channel="gw_kilonova", gcn_gw_dossier=gw)
        self.assertFalse(res["falsified"])
        self.assertEqual(res["revised_priority"], 3)

    def test_event_status_comes_from_collaboration_circulars_only(self):
        chatter = {
            "circularId": 39300,
            "subject": "LIGO/Virgo/KAGRA S250206dm: SOAR follow-up",
            "body": "We used SOAR images. Two sources of low significance were found near AT2025ber.",
        }
        gw = parse_gw_circulars("S250206dm", [LVK, chatter])
        self.assertEqual(gw["event_status"]["status"], "active")
        self.assertEqual(gw["event_status"]["distance_mpc"], 373.0)
        self.assertEqual(gw["event_status"]["area_90_deg2"], 547.0)


class TestBoomSchema(unittest.TestCase):
    def test_ned_diameter_is_arcsec_and_mstar_is_linear(self):
        # a 47 arcsec galaxy at 150 Mpc, transient 10 arcsec from its centre: inside the disc, d_DLR ~ 0.44
        rec = {"cross_matches": {"NED": [{"_id": "WISEA J0117", "DistMpc": 150.0, "distance_arcsec": 10.3, "Diam": 47.0, "Mstar": 2.7e11}]}}
        best = resolve_wide_host(19.43, -2.10, peak_mag=18.5, boom_record=rec)["best_host"]
        self.assertAlmostEqual(best["r25_arcsec"], 23.5, places=1)
        self.assertAlmostEqual(best["d_dlr"], 0.438, places=2)
        self.assertAlmostEqual(best["logmass"], math.log10(2.7e11), places=2)
        # the same galaxy 60 arcsec away is outside 1.5 R25
        rec["cross_matches"]["NED"][0]["distance_arcsec"] = 60.0
        self.assertFalse(resolve_wide_host(19.43, -2.10, peak_mag=18.5, boom_record=rec)["best_host"]["in_1p5_r25"])

    def test_ca_rich_regime_needs_outskirts(self):
        ned = {"_id": "NGC_X", "DistMpc": 115.0, "Diam": 60.0, "Mstar": 3e10}
        inner = resolve_wide_host(10.0, 0.0, peak_mag=19.0, boom_record={"cross_matches": {"NED": [{**ned, "distance_arcsec": 12.0}]}})
        outer = resolve_wide_host(10.0, 0.0, peak_mag=19.0, boom_record={"cross_matches": {"NED": [{**ned, "distance_arcsec": 40.0}]}})
        self.assertNotIn("ca_rich_outskirts_regime", inner["physical_regimes"])  # 6.7 kpc but d_DLR 0.4: in the disc
        self.assertIn("ca_rich_outskirts_regime", outer["physical_regimes"])     # 22 kpc, d_DLR 1.3

    def test_mdwarf_veto_reads_boom_keys_and_spares_host_cores(self):
        red_psf = {"distance_arcsec": 0.4, "objtype": "PSF", "flux_r": 0.5, "flux_i": 1.6, "flux_z": 3.2}
        empty_sky = {"objectId": "X", "candidate": {}, "cross_matches": {"LSDR10": [red_psf]}}
        self.assertIn("faint_red_mdwarf_stellar_counterpart", evaluate_archival_evidence(empty_sky)["vetoes"])
        in_galaxy = {"objectId": "Y", "candidate": {}, "cross_matches": {"LSDR10": [red_psf], "NED": [{"distance_arcsec": 4.0, "DistMpc": 200.0}]}}
        out = evaluate_archival_evidence(in_galaxy)
        self.assertEqual(out["vetoes"], [])
        self.assertTrue(any("red_point_source" in h for h in out["progenitor_hints"]))

    def test_ps1_sentinel_magnitudes_are_ignored(self):
        rec = {"objectId": "Z", "candidate": {"sgscore1": 0.95, "distpsnr1": 0.3},
               "cross_matches": {"PS1_DR2": [{"distance_arcsec": 0.3, "rMeanPSFMag": 21.0, "iMeanPSFMag": -999.0, "zMeanPSFMag": -999.0}]}}
        self.assertEqual(evaluate_archival_evidence(rec)["vetoes"], [])

    def test_vsx_entry_of_the_transient_itself_is_no_veto(self):
        base = {"objectId": "N", "candidate": {}, "properties": {}}
        nova = {**base, "cross_matches": {"VSX": [{"name": "N Sco 2024", "types": ["NA"], "distance_arcsec": 0.1}]}}
        sn = {**base, "cross_matches": {"VSX": [{"name": "SN 2023dzc", "types": ["SN Ia"], "distance_arcsec": 0.05}]}}
        unsure = {**base, "cross_matches": {"VSX": [{"name": "Gaia20dpy", "types": ["UG", "SN"], "distance_arcsec": 0.2}]}}
        dwarf_nova = {**base, "cross_matches": {"VSX": [{"name": "V1 Tst", "types": ["UGSU"], "distance_arcsec": 0.2}]}}
        for rec in (nova, sn, unsure):
            self.assertEqual(evaluate_kn_candidate(rec)["vetoes"], [])
        self.assertIn("vsx_known_variable", evaluate_kn_candidate(dwarf_nova)["vetoes"])


class TestGrbPositions(unittest.TestCase):
    CIRCS = [
        {"circularId": 1, "subject": "GRB 991231X: Swift detection",
         "body": "The BAT on-board calculated location is RA, Dec 150.123, +20.456 with an uncertainty of 3 arcmin (radius, 90% containment)."},
        {"circularId": 2, "subject": "GRB 991231X: enhanced Swift-XRT position",
         "body": "Using XRT data we find RA, Dec = 150.13047, +20.45131 with an uncertainty of 2.1 arcsec (radius, 90% confidence). "
                 "The unabsorbed 0.3-10 keV flux is (2.4+/-0.5)e-11 ergs/s/cm^2."},
        {"circularId": 3, "subject": "GRB 991231X: optical", "body": "We detect a source at RA = 10:00:31.31, Dec = +20:27:04.7."},
    ]

    def test_positions_radii_and_flux(self):
        locs = extract_localizations(self.CIRCS)
        self.assertEqual(len(locs), 3)
        xrt = next(l for l in locs if l["circular_id"] == 2)
        self.assertAlmostEqual(xrt["radius_deg"] * 3600, 2.1, places=3)
        self.assertEqual(xrt["containment"], 0.9)
        opt = next(l for l in locs if l["circular_id"] == 3)
        self.assertFalse(opt["radius_stated"])
        self.assertAlmostEqual(opt["ra"], 150.130458, places=4)
        grb = parse_grb_circulars("GRB 991231X", self.CIRCS)
        self.assertEqual(len(grb["localizations"]), 3)
        self.assertAlmostEqual(grb["xray_constraints"][0]["flux_erg_cm2_s"], 2.4e-11)

    def test_one_sigma_radius_is_widened_before_it_cuts(self):
        cand = [{"obj_id": "A", "ra": 10.0, "dec": 4.5, "drb": 0.99, "n_detections": 2}]
        gbm = {"ra": 10.0, "dec": 0.0, "radius_deg": 3.1}
        self.assertEqual(filter_grb_candidates(cand, localization=gbm)["n_kept"], 0)
        res = filter_grb_candidates(cand, localization={**gbm, "containment": 0.68})
        self.assertEqual(res["n_kept"], 1)  # 3.1 deg at 68% -> 6.2 deg at 99%
        self.assertAlmostEqual(res["localization_cut_deg"], 3.1 * math.sqrt(math.log(0.01) / math.log(0.32)), places=4)


if __name__ == "__main__":
    unittest.main()
