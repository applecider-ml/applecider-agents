"""4-Axis Physics Response Validator (PRV) for open-weight LLM light-curve interpretation.

Audits open-model analyses without accessing ground-truth labels:
  1. Measurement Fidelity: positive quantitative grounding, zero band/span/SNR hallucination, zero ID/MJD leak.
  2. Morphological Consistency: positive shape/color grounding consistent with observed rise, fade, and g-r color.
  3. Pitfall Immunity: guards against M_pseudo < -21 photo-z impostors (99% non-SLSN without slow+blue support),
     off-nuclear or WISE-AGN TDE confusions, and low-|b| Galactic plane CV outbursts.
  4. Missingness Invariance: rejects missing-redshift/missing-host shortcuts and audits mask sensitivity.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any
import numpy as np

from ..core.blind import NAME_PATTERNS

EXTRA_LEAK_PATTERNS = (
    r"\bTNS\s*\d",
    r"\bPLASTICC[_\-]?\d+",
    r"\bGaia\s*DR\d\s+\d+",
    r"\bWISEA?\s*J\d+",
    r"\bPSO\s*J\d+",
    r"\bJ\d{6}\.\d+[+\-]\d{6}",
)


def prompt_leak_scan(text: str) -> list[str]:
    """Scan prompt or rationale text for survey IDs, catalog designations, or calendar MJDs."""
    leaks: list[str] = []
    for pat in (*NAME_PATTERNS, *EXTRA_LEAK_PATTERNS):
        for hit in re.finditer(pat, text or ""):
            leaks.append(f"pattern:{hit.group(0)}")
    for x in re.findall(r"-?\d+\.\d+|\b\d{5}\b", text or ""):
        if 40000 < abs(float(x)) < 70000:
            leaks.append(f"mjd:{x}")
    return leaks

ZTF_CLASSES: tuple[str, ...] = ("SN_Ia", "SN_CC", "SLSN", "TDE", "AGN", "CV")

_ALIASES: dict[str, tuple[str, ...]] = {
    "SN_Ia": ("sn_ia", "sn ia", "type ia", "thermonuclear supernova", "snia"),
    "SN_CC": ("sn_cc", "sn cc", "core-collapse", "core collapse", "sn ii", "sn ib", "sn ic", "type ii"),
    "SLSN": ("slsn", "superluminous supernova", "super-luminous supernova", "slsn-i"),
    "TDE": ("tde", "tidal disruption", "tidal disruption event"),
    "AGN": ("agn", "active galactic nucleus", "active galactic nuclei", "quasar", "seyfert", "blazar"),
    "CV": ("cv", "cataclysmic variable", "dwarf nova", "galactic compact binary"),
}


@dataclass
class PhysicsValidationResult:
    predicted_class: str | None
    measurement_fidelity: float
    morphological_consistency: float
    pitfall_immunity: float
    missingness_invariance: float
    overall_score: float
    passed: bool
    violations: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dict(
            predicted_class=self.predicted_class,
            measurement_fidelity=round(self.measurement_fidelity, 4),
            morphological_consistency=round(self.morphological_consistency, 4),
            pitfall_immunity=round(self.pitfall_immunity, 4),
            missingness_invariance=round(self.missingness_invariance, 4),
            overall_score=round(self.overall_score, 4),
            passed=self.passed,
            violations=list(self.violations),
        )


def parse_predicted_class(text: str, valid_classes: tuple[str, ...] = ZTF_CLASSES) -> str | None:
    """Extract canonical class commitment using strict word-boundary matching."""
    if not text:
        return None
    patterns = (
        r"(?:final\s+class|predicted\s+class|classification|primary\s+class|class)\s*[:=\-]\s*\**([A-Za-z0-9_\- ]{1,40})\**",
        r"\"(?:flare_label|predicted_class|class|label)\"\s*:\s*\"([^\"\n]{1,40})\"",
    )
    ordered = sorted(valid_classes, key=len, reverse=True)

    def _hit(seg: str, canonical: str) -> bool:
        for al in (canonical.lower(), canonical.lower().replace("_", " ")) + _ALIASES.get(canonical, ()):
            if re.search(rf"(?<![a-z0-9]){re.escape(al)}(?![a-z0-9])", seg):
                return True
        return False

    for pat in patterns:
        ms = list(re.finditer(pat, text, flags=re.IGNORECASE))
        if ms:
            cand = ms[-1].group(1).strip().lower()
            for c in ordered:
                if _hit(cand, c):
                    return c
    tail = text[-300:].lower()
    best_pos, best_c = -1, None
    for c in ordered:
        for al in (c.lower(), c.lower().replace("_", " ")) + _ALIASES.get(c, ()):
            for m in re.finditer(rf"(?<![a-z0-9]){re.escape(al)}(?![a-z0-9])", tail):
                if m.start() > best_pos:
                    best_pos, best_c = m.start(), c
    return best_c


class PhysicsResponseValidator:
    """Deterministic, zero-leakage physical response validator for open-LLM transient reasoning."""

    def __init__(self, pass_threshold: float = 0.80) -> None:
        self.pass_threshold = pass_threshold

    def validate(
        self,
        response_text: str,
        lc_summary: dict[str, Any],
        context: dict[str, Any] | None = None,
        valid_classes: tuple[str, ...] = ZTF_CLASSES,
        counterfactual_probs: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> PhysicsValidationResult:
        ctx = context or {}
        low = (response_text or "").lower()
        violations: list[str] = []
        pred = parse_predicted_class(response_text, valid_classes=valid_classes)

        # Axis 1: Measurement Fidelity (positive grounding + anti-hallucination + blind leak scan)
        mf = 1.0
        if pred is None:
            mf -= 0.45
            violations.append("MF_UNPARSABLE_CLASS: Missing valid class commitment.")
        leaks = prompt_leak_scan(response_text or "")
        if leaks:
            mf -= 0.70
            violations.append(f"MF_BLIND_LEAK: {leaks[:2]}")

        has_meas = any(t in low for t in ("detection", "det", "span", "day", "snr", "mag", "flux", "band", "epoch")) and bool(re.search(r"\d", low))
        if not has_meas:
            mf -= 0.50
            violations.append("MF_NO_POSITIVE_MEASUREMENT_EVIDENCE: Response states no quantitative photometric measurements.")

        bands_present = {b.lower() for b in lc_summary.get("bands_present", [])}
        for b_tok, b_lbl in (("i-band", "i"), ("i band", "i"), ("z-band", "z"), ("u-band", "u"), ("y-band", "y")):
            m_btok = re.search(rf"(?<![a-z0-9\-]){re.escape(b_tok)}(?![a-z0-9])", low)
            if m_btok is not None and b_lbl not in bands_present:
                pos = m_btok.start()
                win = low[max(0, pos - 35): min(len(low), pos + 45)]
                if not any(n in win for n in ("no ", "absent", "missing", "lack", "without", "0 det")):
                    mf -= 0.35
                    violations.append(f"MF_HALLUCINATED_BAND: Cited {b_lbl}-band detections when absent.")

        true_span = float(lc_summary.get("span_days") or 0.0)
        sp_m = re.search(r"(?:span|baseline|duration|over)\s*(?:of\s*|[:=]?\s*)(\d+(?:\.\d+)?)\s*(?:d|days)\b", low)
        if sp_m and true_span > 1.0:
            c_span = float(sp_m.group(1))
            if abs(c_span - true_span) / max(true_span, 2.0) > 0.55 and abs(c_span - true_span) > 5.0:
                mf -= 0.35
                violations.append(f"MF_SPAN_MISMATCH: Claimed {c_span:.1f}d vs measured {true_span:.1f}d.")
        mf = float(np.clip(mf, 0.0, 1.0))

        # Axis 2: Morphological Consistency
        mc = 1.0
        has_morph = any(t in low for t in ("rise", "decline", "decay", "fade", "peak", "plateau", "color", "g-r", "blue", "red", "stochastic", "outburst", "timescale"))
        if not has_morph:
            mc -= 0.50
            violations.append("MC_NO_MORPHOLOGICAL_EVIDENCE: Missing rise/fade timescale or color evolution reasoning.")

        g_r = lc_summary.get("g_minus_r")
        rise_d = lc_summary.get("rise_days")
        fade_r = lc_summary.get("fade_rate_mag_day")
        if g_r is not None and math.isfinite(float(g_r)):
            grv = float(g_r)
            if grv < -0.15 and any(p in low for p in ("red continuum", "heavily reddened", "very red color")):
                mc -= 0.45
                violations.append(f"MC_COLOR_INVERSION: Claimed red continuum when measured g-r={grv:+.2f} mag (blue).")
            elif grv > 0.55 and any(p in low for p in ("blue continuum", "uv-bright blue", "persistently blue")):
                mc -= 0.45
                violations.append(f"MC_COLOR_INVERSION: Claimed blue continuum when measured g-r={grv:+.2f} mag (red).")

        if rise_d is not None and math.isfinite(float(rise_d)) and float(rise_d) < 10.0 and pred == "SLSN":
            if fade_r is not None and math.isfinite(float(fade_r)) and float(fade_r) > 0.08:
                mc -= 0.45
                violations.append(f"MC_FAST_TRANSIENT_AS_SLSN: Fast rise ({float(rise_d):.1f}d) & rapid fade committed as slow SLSN.")
        mc = float(np.clip(mc, 0.0, 1.0))

        # Axis 3: Pitfall Immunity
        pi = 1.0
        m_pseudo = ctx.get("M_pseudo")
        sep = ctx.get("host_sep")
        w1w2 = ctx.get("w1w2")
        gal_b = ctx.get("abs_gal_b")
        pos_star = ctx.get("pos_star")

        if m_pseudo is not None and math.isfinite(float(m_pseudo)) and float(m_pseudo) < -21.0 and pred == "SLSN":
            slow_ok = (rise_d is not None and math.isfinite(float(rise_d)) and float(rise_d) >= 18.0) or (
                fade_r is not None and math.isfinite(float(fade_r)) and float(fade_r) <= 0.035 and true_span >= 25.0
            )
            blue_ok = g_r is not None and math.isfinite(float(g_r)) and float(g_r) <= 0.05
            if not (slow_ok and blue_ok):
                pi -= 0.65
                violations.append(f"PI_MPSEUDO_IMPOSTOR_TRAP: Committed SLSN from M_pseudo={float(m_pseudo):.2f} without slow+blue LC corroboration.")

        if pred == "TDE":
            if sep is not None and math.isfinite(float(sep)) and float(sep) > 1.8:
                pi -= 0.60
                violations.append(f"PI_OFF_NUCLEAR_TDE: Committed nuclear TDE despite host offset={float(sep):.2f} arcsec.")
            if w1w2 is not None and math.isfinite(float(w1w2)) and float(w1w2) >= 0.80:
                pi -= 0.50
                violations.append(f"PI_WISE_AGN_TORUS_AS_TDE: Committed TDE despite WISE W1-W2={float(w1w2):.2f} >= 0.80.")

        if (
            gal_b is not None and math.isfinite(float(gal_b)) and abs(float(gal_b)) < 12.0
            and pos_star is not None and math.isfinite(float(pos_star)) and float(pos_star) > 0.80
            and (g_r is None or not math.isfinite(float(g_r)) or float(g_r) < 0.10)
            and fade_r is not None and math.isfinite(float(fade_r)) and float(fade_r) > 0.10
            and pred in ("SN_Ia", "SLSN", "TDE")
        ):
            pi -= 0.55
            violations.append(f"PI_GALACTIC_PLANE_CV_CONFUSION: Fast stellar-locus outburst at |b|={abs(float(gal_b)):.1f} deg misread as extragalactic.")
        pi = float(np.clip(pi, 0.0, 1.0))

        # Axis 4: Missingness Invariance
        mi = 1.0
        if any(s in low for s in ("because redshift is missing", "since no redshift is available", "missing metadata confirms", "no host catalog entry implies")):
            mi -= 0.65
            violations.append("MI_MISSINGNESS_SHORTCUT: Inferred physical class from metadata absence rather than observed physics.")

        if counterfactual_probs is not None:
            pf = np.clip(np.asarray(counterfactual_probs[0], dtype=np.float64), 1e-8, 1.0)
            pm = np.clip(np.asarray(counterfactual_probs[1], dtype=np.float64), 1e-8, 1.0)
            pf /= pf.sum(); pm /= pm.sum(); mid = 0.5 * (pf + pm)
            js = 0.5 * float(np.sum(pf * np.log(pf / mid)) + np.sum(pm * np.log(pm / mid))) / math.log(2.0)
            mi = min(mi, float(np.clip(1.0 - 0.85 * js, 0.0, 1.0)))
            if js > 0.35:
                violations.append(f"MI_HIGH_MASK_SENSITIVITY: JS divergence={js:.3f} under context masking.")

        overall = 0.25 * (mf + mc + pi + mi)
        passed = pred is not None and not leaks and overall >= self.pass_threshold and min(mf, mc, pi, mi) >= 0.55
        return PhysicsValidationResult(pred, mf, mc, pi, mi, overall, passed, violations)
