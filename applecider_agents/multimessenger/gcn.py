"""GCN Circular readers and strict verbatim evidence guards for GW events (1a) and GRBs (1b).

Deterministic parsers run with zero LLM cost; optional LLM extraction uses an OpenAI-compatible
or Anthropic endpoint when explicitly enabled, and passes through the exact same verbatim guard.
"""
from __future__ import annotations

import math
import re
from typing import Any

CAND_PATTERNS = [
    re.compile(r"\b(?:AT|SN)\s*20\d{2}[a-z]{2,5}\b", re.I),
    re.compile(r"\bZTF\d{2}[a-z]{5,8}\b"),
    re.compile(r"\bDG\d{2}[a-z]{3,6}\b"),
    re.compile(r"\bGOTO\d{2}[a-z]{2,6}\b", re.I),
    re.compile(r"\bATLAS\d{2}[a-z]{2,6}\b", re.I),
    re.compile(r"\bPS\d{2}[a-z]{2,6}\b"),
    re.compile(r"\bEP\d{6}[a-z]\b"),
    re.compile(r"\bGaia\d{2}[a-z]{3,5}\b"),
    re.compile(r"\bWINTER\d{2}[a-z]{4,7}\b", re.I),
]

VALID_GW_STATUSES = {
    "viable",
    "ruled_out_spectroscopy",
    "ruled_out_photometry_or_premerger",
    "ruled_out_host_distance_or_galactic",
    "ruled_out_artifact_or_moving",
    "ruled_out_other",
    "unknown",
}
VALID_EVENT_STATUSES = {"active", "retracted", "downgraded_low_significance", "unknown"}

RETRACT_RE = re.compile(r"\bretract(?:ed|ion)\b|\bno longer considered\b|\bnot of astrophysical origin\b", re.I)
DOWNGRADE_RE = re.compile(r"\blow significance\b|\bterrestrial\b.*\b(?:9[0-9]|100)%|\bP_?terr(?:estrial)?\s*[=>]\s*0\.[5-9]", re.I)
DIST_RE = re.compile(r"(?:luminosity\s+)?distance\s*(?:of|=|is|:)?\s*(\d+(?:\.\d+)?)\s*(?:\+/-|\±|\+-)\s*(\d+(?:\.\d+)?)\s*Mpc", re.I)
AREA_RE = re.compile(r"90%\s*(?:credible\s*)?(?:region|area|localization)[^0-9]{0,25}(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:deg|sq)", re.I)

SPEC_RULEOUT_RE = re.compile(
    r"\b(?:SN\s*I[ab]|SN\s*Ic(?!-BL)|SN\s*II[PbnL]?|Type\s+I[ab]|Type\s+Ic(?!-BL)|Type\s+II|CV|cataclysmic\s+variable|"
    r"dwarf\s+nova|AGN|QSO|quasar|M-?dwarf|galactic\s+star|variable\s+star|TDE|nova)\b",
    re.I,
)
SURVEY_NAME_GUARD_RE = re.compile(
    r"\b(?:supernova\s+survey|automated\s+survey\s+for\s+supernov\w*|ASAS-?SN|La\s+Silla\s*[-–]\s*QUEST)\b",
    re.I,
)
GRB_SN_ASSOC_RE = re.compile(
    r"\b(?:associated\s+supernova|broad[-\s]*lined\s+Type\s+Ic|Ic-BL|emerging\s+supernova|GRB-?SN)\b",
    re.I,
)
PREMERGER_RE = re.compile(
    r"\b(?:pre-?merger|prior\s+to\s+(?:the\s+)?(?:merger|trigger|GW)|detected\s+before|"
    r"pre-?existing|slow(?:ly)?\s+evolv|flat\s+evolution)\b",
    re.I,
)
HOST_DIST_RE = re.compile(
    r"\b(?:inconsistent\s+with\s+(?:the\s+)?(?:GW|LVC|LVK)\s+distance|redshift\s+inconsistent|"
    r"too\s+distant|background\s+galaxy|galactic\s+source|likely\s+galactic)\b",
    re.I,
)
ARTIFACT_RE = re.compile(r"\b(?:asteroid|minor\s+planet|moving\s+object|bogus|artifact|artefact)\b", re.I)
GENERAL_RULEOUT_RE = re.compile(r"\b(?:ruled\s+out|unrelated|not\s+(?:associated|the\s+counterpart))\b", re.I)

T90_RE = re.compile(
    r"\bT[_\s]?90\b"
    # words up to the value: energy bands in brackets or as "50-300 keV" and a "T50" are stepped over
    r"(?:(?!\bT[_\s]?50\b)[^.0-9(\[]|\([^)]{0,40}\)|\[[^\]]{0,30}\]|\b\d+(?:\.\d+)?\s*-\s*\d+(?:\.\d+)?\s*keV|\bT[_\s]?50\b){0,90}?"
    r"([~<>]?\s*\d+(?:\.\d+)?)"
    r"(?:\s*(?:\+/-|\±|\+-)\s*\d+(?:\.\d+)?|\s*\([^)]{0,25}\)|\s*[+\-]\s*\d+(?:\.\d+)?\s*/\s*[+\-]\s*\d+(?:\.\d+)?)?"
    r"\s*(s|sec|seconds?)\b",
    re.I,
)
IPN_CENTER_RE = re.compile(r"annulus\s+centered\s+at\s+RA\(2000\)\s*=?\s*(\d{1,3}\.\d+)\s*(?:deg)?\s*,?\s*Dec\(2000\)\s*=?\s*([+-]?\d{1,2}\.\d+)", re.I)
IPN_RAD_RE = re.compile(r"radius\s*(?:of|=)?\s*(\d{1,3}\.\d+)\s*(?:deg|degrees?)\s*(?:\+/-|\±|\+-)\s*(\d+(?:\.\d+)?)\s*(deg|degrees?|arcmin|')", re.I)
XRAY_FLUX_RE = re.compile(
    r"\(?(\d+(?:\.\d+)?)(?:\s*(?:\+/-|\±)\s*\d+(?:\.\d+)?\s*\)?)?\s*(?:(?:x|\*|×)\s*10\^?\{?|[eE])\s*(-1[0-5]|-0?[7-9])\}?\s*"
    r"ergs?\s*(?:cm\^?-2\s*s\^?-1|s\^?-1\s*cm\^?-2|/\s*cm\^?2\s*/\s*s|/\s*s\s*/\s*cm\^?2)",
    re.I,
)
OPT_UL_RE = re.compile(
    r"(?:upper\s+limit[^.\n]{0,25}?|no\s+(?:optical|new|afterglow)\s+(?:counterpart|source|candidate)[^.\n]{0,60}?)"
    r"(?:([ugrizVRBIw]|clear|white|open)\s*[>~≈=]+\s*(\d{2}\.\d{1,2})|(\d{2}\.\d{1,2})\s*(?:mag)?\s*(?:\(([ugrizVRBIw]|clear|white)\))?)",
    re.I,
)
OPT_DET_RE = re.compile(r"(?:optical\s+(?:counterpart|afterglow|candidate)|detected|unfiltered|magnitude)[^.\n]{0,50}?\b([ugrizVRBIw]|clear|white)\s*[=~≈]\s*(\d{2}\.\d{1,2})\b", re.I)
Z_RE = re.compile(r"\bredshift\s*(?:of|=|is|z\s*=)?\s*([<>]?\s*\d+\.\d{2,4})\b", re.I)


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip()


def canon_id(name: str) -> str:
    s = norm_ws(name)
    m = re.fullmatch(r"(AT|SN)\s*(20\d{2}[a-zA-Z]{2,5})", s, re.I)
    return f"{m.group(1).upper()} {m.group(2).lower()}" if m else s


def sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r = math.radians
    c = math.sin(r(dec1)) * math.sin(r(dec2)) + math.cos(r(dec1)) * math.cos(r(dec2)) * math.cos(r(ra1 - ra2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def annulus_contains(ra: float, dec: float, ra_c: float, dec_c: float, radius_deg: float, half_width_deg: float) -> bool:
    if any(v is None or not math.isfinite(v) for v in (ra, dec, ra_c, dec_c, radius_deg, half_width_deg)):
        return False
    if not (0.0 <= radius_deg <= 180.0 and 0.0 < half_width_deg <= 90.0):
        return False
    return abs(sep_deg(ra, dec, ra_c, dec_c) - radius_deg) <= half_width_deg


def predict_opt_mag_from_xray(
    flux_erg_cm2_s: float,
    t_obs_h: float | None = None,
    min_afterglow_h: float = 0.5,
    beta_low: float = 0.5,
    beta_high: float = 1.1,
) -> tuple[float, float] | None:
    """Estimate expected r-band AB magnitude range (bright, faint) from 0.3-10 keV X-ray afterglow flux via beta_OX.
    Returns None for early prompt-tail epochs (t_obs_h < 0.5 h) or prompt-level fluxes (> 1e-9 erg cm^-2 s^-1)."""
    if flux_erg_cm2_s is None or flux_erg_cm2_s <= 0 or not math.isfinite(flux_erg_cm2_s):
        return None
    if t_obs_h is not None and float(t_obs_h) < min_afterglow_h:
        return None
    if flux_erg_cm2_s > 1e-9:
        return None
    nu_x, nu_o = 2.418e17, 4.8e14
    f_nu_x = flux_erg_cm2_s / (nu_x * math.log(10.0 / 0.3))
    ratio = nu_x / nu_o
    m_bright = -2.5 * math.log10(f_nu_x * (ratio ** beta_high)) - 48.60
    m_faint = -2.5 * math.log10(f_nu_x * (ratio ** beta_low)) - 48.60
    return (round(m_bright, 2), round(m_faint, 2))


def _quote_slice(text: str, start: int, end: int) -> str:
    lo = max(0, text.rfind("\n", 0, start) + 1)
    hi = text.find("\n", end)
    if hi == -1:
        hi = len(text)
    seg = norm_ws(text[lo:hi])
    return seg[:200] if len(seg) > 200 else seg


def _extract_ids(text: str) -> list[str]:
    out, seen = [], set()
    for pat in CAND_PATTERNS:
        for m in pat.finditer(text):
            c = canon_id(m.group(0))
            if c.lower() not in seen:
                seen.add(c.lower())
                out.append(c)
    return out


def _id_in_text(name: str, text_norm: str) -> bool:
    low = text_norm.lower()
    variants = [name]
    m = re.fullmatch(r"(AT|SN)\s*(20\d{2}[a-zA-Z]{2,5})", name, re.I)
    if m:
        p, suf = m.group(1).upper(), m.group(2).lower()
        other = "SN" if p == "AT" else "AT"
        variants = [f"{p} {suf}", f"{p}{suf}", f"{other} {suf}", f"{other}{suf}"]
    return any(re.search(r"(?<![a-z0-9])" + re.escape(v.lower()) + r"(?![a-z0-9])", low) for v in variants)


def _quote_in_text(quote: str, text_norm: str) -> bool:
    q = norm_ws(quote)
    return len(q) >= 6 and q.lower() in text_norm.lower()


NEG_RE = re.compile(
    r"\b(?:no|not|none|never|without|neither|nor|cannot|can\s?not|unlikely|unclear|whether|if|"
    r"do(?:es)?\s+not|did\s+not|is\s+not|are\s+not|was\s+not|exclud\w*|disfavou?r\w*|search(?:ed)?\s+for|check(?:ed)?\s+for)\b|n't\b",
    re.I,
)
HEDGE_RE = re.compile(r"\b(?:possib\w*|caution\w*|may|might|could|perhaps|potential\w*|candidate|suspect\w*)\b", re.I)
COMPARE_RE = re.compile(
    r"(?:\bas|\blike|\bsimilar\s+to|\bthan|\bresembl\w+|\bcompar\w+\s+(?:to|with)|\bcf\.?|\be\.g\.,?|\banalog\w*\s+(?:of|to)|"
    r"(?:GW|GRB)\s?\d{6}[A-Za-z]?\s*/)\s*(?:that\s+of\s+|the\s+)?$",
    re.I,
)


def _sentences(text: str) -> list[str]:
    """Split a circular into sentences; line breaks inside a paragraph are joined, blank lines and list lines split."""
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text or ""):
        flat = norm_ws(para)
        if flat:
            out.extend(x for x in re.split(r"(?<=[.;!?])\s+(?=[A-Z0-9(\[])", flat) if x)
    return out


def _negated(sentence: str, start: int, window: int = 70) -> bool:
    """True when a negation or uncertainty cue precedes position `start` in the same sentence."""
    return bool(NEG_RE.search(sentence[max(0, start - window):start]))


def _id_spans(name: str, text: str) -> list[tuple[int, int]]:
    core = re.escape(name).replace(r"\ ", r"\s*")
    return [(m.start(), m.end()) for m in re.finditer(r"(?<![A-Za-z0-9])" + core + r"(?![A-Za-z0-9])", text, re.I)]


def _only_comparison(name: str, text: str) -> bool:
    """True when every mention of `name` is a comparison or reference (e.g. 'as GW170817/AT2017gfo')."""
    spans = _id_spans(name, text)
    return bool(spans) and all(COMPARE_RE.search(text[max(0, a - 45):a]) for a, _ in spans)


def _event_in_text(names: list[str], text: str) -> bool:
    low = re.sub(r"\s+", "", text.lower())
    return any(n and re.sub(r"\s+", "", n.lower()) in low for n in names)


def verify_gw_dossier(dossier: dict[str, Any], circulars: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict verbatim evidence guard for GW counterpart tracking dossiers."""
    by_id = {int(c["circularId"]): norm_ws((c.get("subject") or "") + "\n" + (c.get("body") or "")) for c in circulars}
    full = "\n".join(by_id.values())
    stats = {"raw_candidates": 0, "kept_candidates": 0, "rejected_ungrounded_id": 0, "rejected_bad_quote": 0}

    ev = dict(dossier.get("event_status") or {})
    st = ev.get("status", "unknown")
    st = st if st in VALID_EVENT_STATUSES else "unknown"
    ecid = ev.get("circular_id")
    eq = norm_ws(str(ev.get("evidence_quote") or ""))
    ev_grounded = isinstance(ecid, int) and ecid in by_id and (_quote_in_text(eq, by_id[ecid]) or st == "active")
    ev_out = {
        "status": st if ev_grounded else ("active" if st == "active" else "unknown"),
        "circular_id": ecid if (isinstance(ecid, int) and ecid in by_id) else None,
        "evidence_quote": eq if ev_grounded else "",
        "distance_mpc": ev.get("distance_mpc"),
        "area_90_deg2": ev.get("area_90_deg2"),
        "grounded": ev_grounded,
    }

    kept = []
    for c in dossier.get("candidates") or []:
        if not isinstance(c, dict):
            continue
        stats["raw_candidates"] += 1
        pid = canon_id(str(c.get("primary_id") or ""))
        if not pid or not _id_in_text(pid, full):
            stats["rejected_ungrounded_id"] += 1
            continue
        cids = sorted({int(x) for x in (c.get("circular_ids") or []) if str(x).isdigit() and int(x) in by_id})
        scid = c.get("status_circular_id")
        scid = int(scid) if (scid is not None and str(scid).isdigit() and int(scid) in by_id) else None
        aliases = [canon_id(str(a)) for a in (c.get("aliases") or []) if canon_id(str(a)).lower() != pid.lower() and _id_in_text(canon_id(str(a)), full)]
        cst = str(c.get("status") or "unknown")
        if cst not in VALID_GW_STATUSES:
            cst = "unknown"
        q = norm_ws(str(c.get("evidence_quote") or ""))
        q_ok = (scid is not None and _quote_in_text(q, by_id[scid])) or any(_quote_in_text(q, by_id[i]) for i in cids)
        if cst.startswith("ruled_out") and not q_ok:
            stats["rejected_bad_quote"] += 1
            cst = "unknown"
        kept.append({
            "primary_id": pid,
            "aliases": list(dict.fromkeys(aliases)),
            "status": cst,
            "classification": norm_ws(str(c.get("classification") or "")),
            "reason": norm_ws(str(c.get("reason") or "")),
            "status_circular_id": scid,
            "circular_ids": cids,
            "evidence_quote": q if q_ok else "",
            "quote_grounded": q_ok,
        })
        stats["kept_candidates"] += 1

    return {"event": dossier.get("event"), "event_status": ev_out, "candidates": kept, "verification_stats": stats}


def parse_gw_circulars(event_id: str, circulars: list[dict[str, Any]], event_aliases: list[str] | None = None) -> dict[str, Any]:
    """Deterministic GW circular tracker with alias merging and strict verbatim verification.

    A candidate is marked ruled out only when (i) the circular's subject names this event (or one of
    `event_aliases`, e.g. the preliminary GraceDB name), (ii) the rule-out cue sits in the same sentence
    as the candidate name, or the circular discusses that single candidate and names it in its subject
    or first sentence, (iii) no negation or uncertainty cue precedes the cue in that sentence
    ("we do not find any known asteroid", "cannot be ruled out"), and (iv) the candidate is not merely
    cited as a comparison ("the same luminosity as GW170817/AT2017gfo"). Everything else stays viable.
    """
    names = [event_id] + list(event_aliases or [])
    ev_status, ev_cid, ev_quote, dist_mpc, area_90 = "active", None, "", None, None
    parent: dict[str, str] = {}
    id_info: dict[str, dict[str, Any]] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rb.startswith(("AT ", "SN ")) and not ra.startswith(("AT ", "SN ")):
            ra, rb = rb, ra
        parent[rb] = ra

    cues = (
        (ARTIFACT_RE, "ruled_out_artifact_or_moving"),
        (PREMERGER_RE, "ruled_out_photometry_or_premerger"),
        (HOST_DIST_RE, "ruled_out_host_distance_or_galactic"),
        (SPEC_RULEOUT_RE, "ruled_out_spectroscopy"),
        (GENERAL_RULEOUT_RE, "ruled_out_other"),
    )

    def first_cue(sentence: str) -> tuple[str, re.Match[str]] | None:
        confirmed = bool(re.search(r"\bconfirm", sentence, re.I))
        for pat, st_name in cues:
            for m in pat.finditer(sentence):
                if _negated(sentence, m.start()):
                    continue
                # a hedged statement ("we caution the possibility that this is an asteroid") is no rule-out
                if HEDGE_RE.search(sentence[max(0, m.start() - 70):m.start()]) and not confirmed:
                    continue
                if st_name == "ruled_out_spectroscopy":
                    ctx_win = sentence[max(0, m.start() - 50):min(len(sentence), m.end() + 50)]
                    if SURVEY_NAME_GUARD_RE.search(ctx_win) or GRB_SN_ASSOC_RE.search(sentence):
                        continue
                return st_name, m
        return None

    for c in circulars:
        cid = int(c["circularId"])
        subj, body = c.get("subject") or "", c.get("body") or ""
        txt = subj + "\n" + body
        about_event = _event_in_text(names, subj)
        ev_cid = ev_cid or cid

        if about_event:
            m_ret = RETRACT_RE.search(txt)
            # only circulars written by the collaboration set the event status, distance and area
            from_lvk = bool(re.search(r"LIGO\s+Scientific\s+Collaboration|LVK\s+Collaboration|Virgo\s+Collaboration", body[:600], re.I))
            if m_ret and from_lvk and not _negated(txt, m_ret.start()):
                ev_status, ev_cid, ev_quote = "retracted", cid, _quote_slice(txt, m_ret.start(), m_ret.end())
            elif ev_status != "retracted" and from_lvk:
                m_dg = DOWNGRADE_RE.search(txt)
                if m_dg and not _negated(txt, m_dg.start()):
                    ev_status, ev_cid, ev_quote = "downgraded_low_significance", cid, _quote_slice(txt, m_dg.start(), m_dg.end())
            if from_lvk:
                if (md := DIST_RE.search(txt)):
                    dist_mpc = float(md.group(1))
                if (ma := AREA_RE.search(txt)):
                    area_90 = float(ma.group(1).replace(",", ""))

        for line in txt.splitlines():
            lids = _extract_ids(line)
            if len(lids) == 2 and re.match(r"[A-Za-z]+", lids[0]).group(0).upper() != re.match(r"[A-Za-z]+", lids[1]).group(0).upper():
                union(lids[0], lids[1])

        ids = _extract_ids(txt)
        sents = _sentences(body)
        head = norm_ws(subj + " " + (sents[0] if sents else ""))
        groups_here = {find(nm) for nm in ids}
        for nm in ids:
            find(nm)
            rec = id_info.setdefault(nm, {"circular_ids": [], "status": "viable", "classification": "", "reason": "", "status_circular_id": cid, "evidence_quote": ""})
            if cid not in rec["circular_ids"]:
                rec["circular_ids"].append(cid)
            if not about_event or _only_comparison(nm, txt):
                continue
            hit = None
            for sen in [norm_ws(subj)] + sents:
                if _id_spans(nm, sen):
                    hit = first_cue(sen)
                    if hit:
                        hit = (hit[0], hit[1], sen)
                        break
            if hit is None and len(groups_here) == 1 and _id_spans(nm, head):
                # single-candidate circular that names the candidate up front: the verdict may sit in a later sentence
                for sen in sents:
                    h = first_cue(sen)
                    if h:
                        hit = (h[0], h[1], sen)
                        break
            if hit:
                st_name, m, sen = hit
                rec.update(
                    status=st_name,
                    classification=m.group(0) if st_name == "ruled_out_spectroscopy" else rec["classification"],
                    reason=m.group(0),
                    status_circular_id=cid,
                    evidence_quote=sen[:200],
                )

    groups: dict[str, list[str]] = {}
    for nm in id_info:
        groups.setdefault(find(nm), []).append(nm)

    candidates = []
    for members in groups.values():
        ms = sorted(members, key=lambda x: (0 if x.startswith("SN ") else (1 if x.startswith("AT ") else 2), x))
        primary, aliases = ms[0], ms[1:]
        all_cids = sorted({i for m in ms for i in id_info[m]["circular_ids"]})
        ruled = [id_info[m] for m in ms if id_info[m]["status"].startswith("ruled_out")]
        best = max(ruled, key=lambda r: r["status_circular_id"] or 0) if ruled else id_info[primary]
        candidates.append({
            "primary_id": primary,
            "aliases": aliases,
            "status": best["status"],
            "classification": best["classification"],
            "reason": best["reason"],
            "status_circular_id": best["status_circular_id"],
            "circular_ids": all_cids,
            "evidence_quote": best["evidence_quote"],
        })

    raw = {
        "event": event_id,
        "event_status": {"status": ev_status, "circular_id": ev_cid, "evidence_quote": ev_quote, "distance_mpc": dist_mpc, "area_90_deg2": area_90},
        "candidates": candidates,
    }
    return verify_gw_dossier(raw, circulars)


# --- sky positions quoted in circulars (X-ray, UV, optical, refined gamma-ray localizations) ---
_SEX_RA = r"(\d{1,2}\s*[h:]\s*\d{1,2}\s*[m:]\s*\d{1,2}(?:\.\d+)?\s*s?)"
_SEX_DE = r"([+\-\u2212]?\s*\d{1,2}\s*(?:d|\u00b0|:)\s*\d{1,2}\s*(?:'|m|:|\u2032)\s*\d{1,2}(?:\.\d+)?\s*(?:\"|''|s|\u2033)?)"
POS_SEX_RE = re.compile(_SEX_RA + r"(?:[\s,;()=a-zA-Z.]|J2000|B1950){0,40}?" + _SEX_DE)
POS_DEC_RE = re.compile(r"(?:RA|R\.A\.)[^0-9+\-]{0,30}?(\d{1,3}\.\d+)\s*(?:deg|d|\u00b0)?[\s,;()=]*(?:Dec|DEC|Decl\.?)?[^0-9+\-\u2212]{0,30}?([+\-\u2212]?\d{1,2}\.\d+)", re.I)
POS_RAD_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(arcsec(?:onds)?|arcmin(?:utes)?|deg(?:rees)?|\"|''|'|\u2032|\u2033|\u00b0)", re.I)
POS_CUE_RE = re.compile(r"uncertaint|error|radius|accuracy|containment|confidence", re.I)
POS_INSTR_RE = re.compile(r"\b(XRT|UVOT|BAT|GBM|LAT|WXT|FXT|ECLAIRs|MXT|VT|IPN|MAXI|GECAM|Konus|optical|radio|VLA|ALMA)\b", re.I)


def ra_text_to_deg(t: str) -> float | None:
    t = t.strip().replace("\u2212", "-")
    m = re.match(r"^\+?(\d{1,2})\s*[h:\s]\s*(\d{1,2})\s*[m:\s]\s*(\d{1,2}(?:\.\d+)?)\s*s?$", t)
    if m:
        h, mi, sec = map(float, m.groups())
        if h < 24 and mi < 60 and sec < 60:
            return 15.0 * (h + mi / 60 + sec / 3600)
    m = re.match(r"^\+?(\d{1,3}(?:\.\d+)?)\s*(?:d|deg|degrees|\u00b0)?$", t)
    if m and 0 <= float(m.group(1)) < 360:
        return float(m.group(1))
    return None


def dec_text_to_deg(t: str) -> float | None:
    t = t.strip().replace("\u2212", "-").replace("\u2013", "-")
    m = re.match(r"^([+-]?)\s*(\d{1,2})\s*(?:d|\u00b0|:|\s)\s*(\d{1,2})\s*(?:'|m|:|\u2032|\s)\s*(\d{1,2}(?:\.\d+)?)\s*(?:\"|''|s|\u2033)?$", t)
    if m:
        sg = -1 if m.group(1) == "-" else 1
        d, mi, sec = float(m.group(2)), float(m.group(3)), float(m.group(4))
        if d <= 90 and mi < 60 and sec < 60:
            return sg * (d + mi / 60 + sec / 3600)
    m = re.match(r"^([+-]?\d{1,2}(?:\.\d+)?)\s*(?:d|deg|degrees|\u00b0)?$", t)
    if m and -90 <= float(m.group(1)) <= 90:
        return float(m.group(1))
    return None


def _radius_to_deg(value: float, unit: str) -> float | None:
    u = unit.lower().strip()
    if u in ('"', "''", "\u2033") or u.startswith("arcsec"):
        return value / 3600
    if u in ("'", "\u2032") or u.startswith("arcmin"):
        return value / 60
    if u == "\u00b0" or u.startswith("deg"):
        return value
    return None


def _radius_after(text: str, end: int) -> tuple[float | None, float | None]:
    """First error radius quoted within 400 characters after a position, preferring a 90% value. Returns (deg, containment)."""
    win = text[end:end + 400]
    cands = []
    for m in POS_RAD_RE.finditer(win):
        ctx = win[max(0, m.start() - 120):m.end() + 40]
        if not POS_CUE_RE.search(ctx):
            continue
        r = _radius_to_deg(float(m.group(1)), m.group(2))
        if r is None or r <= 0:
            continue
        if re.search(r"90\s?%", ctx):
            cont = 0.9
        elif re.search(r"68\s?%|1[\s-]?sigma", ctx, re.I):
            cont = 0.68
        else:
            cont = None
        cands.append((cont == 0.9, r, cont))
    if not cands:
        return None, None
    best = ([c for c in cands if c[0]] or cands)[0]
    return best[1], best[2]


def extract_localizations(circulars: list[dict[str, Any]], default_radius_arcsec: float = 5.0) -> list[dict[str, Any]]:
    """Every RA/Dec pair quoted in the circulars, with its error radius, instrument hint and a verbatim quote.

    Sorted by radius (smallest first). The list is not interpreted: a position may be superseded by a
    later one, or belong to a host galaxy, a comparison star or an unrelated candidate, so a caller that
    cuts on a localization should read the quote. `radius_stated` is False when the circular quotes no
    error and `default_radius_arcsec` was assumed.
    """
    out: list[dict[str, Any]] = []
    for c in circulars:
        cid = int(c["circularId"])
        txt = (c.get("subject") or "") + "\n" + (c.get("body") or "")
        seen: set[tuple[float, float]] = set()
        for pat in (POS_SEX_RE, POS_DEC_RE):
            for m in pat.finditer(txt):
                ra, dec = ra_text_to_deg(m.group(1)), dec_text_to_deg(m.group(2))
                if ra is None or dec is None or (round(ra, 4), round(dec, 4)) in seen:
                    continue
                seen.add((round(ra, 4), round(dec, 4)))
                rad, cont = _radius_after(txt, m.end())
                instr = POS_INSTR_RE.findall(txt[max(0, m.start() - 250):m.start()])
                out.append({
                    "ra": round(ra, 6),
                    "dec": round(dec, 6),
                    "radius_deg": rad if rad is not None else default_radius_arcsec / 3600,
                    "radius_stated": rad is not None,
                    "containment": cont,
                    "instrument": instr[-1] if instr else "",
                    "circular_id": cid,
                    "quote": _quote_slice(txt, m.start(), m.end()),
                })
    out.sort(key=lambda l: (l["radius_deg"], -l["circular_id"]))
    return out


def verify_grb_constraints(ext: dict[str, Any], circulars: list[dict[str, Any]]) -> dict[str, Any]:
    """Strict verbatim evidence guard for GRB physical constraints + deterministic beta_OX optical range."""
    by_id = {int(c["circularId"]): norm_ws((c.get("subject") or "") + "\n" + (c.get("body") or "")) for c in circulars}
    stats = {"raw_items": 0, "kept_items": 0, "rejected_items": 0}

    def ok_item(item: Any) -> tuple[bool, int | None, str]:
        stats["raw_items"] += 1
        if not isinstance(item, dict):
            stats["rejected_items"] += 1
            return False, None, ""
        try:
            cid = int(item.get("circular_id"))
        except (TypeError, ValueError):
            stats["rejected_items"] += 1
            return False, None, ""
        q = norm_ws(str(item.get("quote") or ""))
        if cid not in by_id or not _quote_in_text(q, by_id[cid]):
            stats["rejected_items"] += 1
            return False, None, ""
        stats["kept_items"] += 1
        return True, cid, q

    dur_out = None
    if isinstance(ext.get("duration"), dict) and ext["duration"].get("t90_s") is not None:
        ok, cid, q = ok_item(ext["duration"])
        if ok:
            t90 = float(ext["duration"]["t90_s"])
            if t90 > 0 and math.isfinite(t90):
                dur_out = {"t90_s": t90, "duration_class": "short" if t90 < 2.0 else "long", "circular_id": cid, "quote": q}

    annuli = []
    for a in ext.get("ipn_annuli") or []:
        ok, cid, q = ok_item(a)
        if ok:
            try:
                rc, dc, rad, hw = float(a["ra_center_deg"]), float(a["dec_center_deg"]), float(a["radius_deg"]), float(a["half_width_deg"])
                if 0 <= rc <= 360 and -90 <= dc <= 90 and 0 <= rad <= 180 and 0 < hw <= 90:
                    annuli.append({"ra_center_deg": rc, "dec_center_deg": dc, "radius_deg": rad, "half_width_deg": hw, "circular_id": cid, "quote": q})
            except (TypeError, ValueError, KeyError):
                pass

    xrays = []
    for x in ext.get("xray_constraints") or []:
        ok, cid, q = ok_item(x)
        if ok:
            flux = x.get("flux_erg_cm2_s")
            try:
                flux_f = float(flux) if flux is not None else None
            except (TypeError, ValueError):
                flux_f = None
            pred = predict_opt_mag_from_xray(flux_f) if (flux_f and 0 < flux_f < 1e-4) else None
            xrays.append({"instrument": norm_ws(str(x.get("instrument") or "")), "detected": bool(x.get("detected", True)), "flux_erg_cm2_s": flux_f, "predicted_r_mag_range": list(pred) if pred else None, "circular_id": cid, "quote": q})

    opts = []
    for o in ext.get("optical_reports") or []:
        ok, cid, q = ok_item(o)
        if ok and o.get("report_type") in ("detection", "upper_limit"):
            try:
                mag = float(o["mag"])
                if 8.0 <= mag <= 28.0:
                    opts.append({"report_type": o["report_type"], "band": norm_ws(str(o.get("band") or "")), "mag": mag, "circular_id": cid, "quote": q})
            except (TypeError, ValueError, KeyError):
                pass

    z_out = None
    if isinstance(ext.get("redshift"), dict) and ext["redshift"].get("z") is not None:
        ok, cid, q = ok_item(ext["redshift"])
        if ok:
            zf = float(ext["redshift"]["z"])
            if 0 < zf < 15:
                z_out = {"z": zf, "is_limit": bool(ext["redshift"].get("is_limit", False)), "circular_id": cid, "quote": q}

    locs = []
    for l in ext.get("localizations") or []:
        ok, cid, q = ok_item({"circular_id": l.get("circular_id"), "quote": l.get("quote")} if isinstance(l, dict) else l)
        if ok:
            try:
                ra, dec, rad = float(l["ra"]), float(l["dec"]), float(l["radius_deg"])
            except (TypeError, ValueError, KeyError):
                continue
            if 0 <= ra < 360 and -90 <= dec <= 90 and 0 < rad <= 180:
                locs.append({**l, "ra": ra, "dec": dec, "radius_deg": rad, "circular_id": cid, "quote": q})

    return {"grb": ext.get("grb"), "duration": dur_out, "ipn_annuli": annuli, "xray_constraints": xrays, "optical_reports": opts, "redshift": z_out, "localizations": locs, "verification_stats": stats}


def _finite_float(val: Any) -> float | None:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _circex_span(prov: Any, *paths: str) -> dict[str, Any] | None:
    """The provenance span of a field: the object-level key first, then any leaf-level key below it."""
    if not isinstance(prov, dict):
        return None
    for p in paths:
        if isinstance(prov.get(p), dict):
            return prov[p]
    for p in paths:
        for k, v in prov.items():
            if isinstance(v, dict) and str(k).startswith(p + "."):
                return v
    return None


def _first_str(val: Any) -> str:
    if isinstance(val, (list, tuple)):
        val = next((v for v in val if v), "")
    return norm_ws(str(val)) if val else ""


_QUOTED_Z = re.compile(
    r"\b(?:redshift(?:\s+(?:of|is))?(?:\s+z)?|z)\s*"
    r"(<=|>=|[=~≈<>≤≥])?\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)(?!\w|\.\d)",
    re.I,
)


def _supports_redshift(quote: str, value: float, is_limit: bool) -> bool:
    """True when the quote states this redshift value with the same kind (measurement or limit).

    A quote may carry further numbers after a `z` (a second redshift, a z-band magnitude);
    the reported value has to be one of them.
    """
    measurements = {
        (float(number), operator in {"<", ">", "<=", ">=", "≤", "≥"})
        for operator, number in _QUOTED_Z.findall(quote)
    }
    return (value, is_limit) in measurements


def ingest_circex_records(records: list[dict[str, Any]], circulars: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Normalize `skyportal/Circex` `CircularExtraction` dicts (`model_dump(mode="json")`) into the GRB constraint layout.

    Read from each record: `circular_id`, `event.event_name`, `localization` (`ra`, `dec`, `ra_dec_error` in
    degrees, `containment_probability`), `photometry` rows (`mag` / `limiting_mag` as optical reports,
    `energy_flux` up to 12 keV as X-ray constraints), `redshift.redshift` and `retraction`. A record flagged
    as a retraction is skipped. Flat records with `targets`, top-level `ra`/`dec` or a scalar `redshift` are
    accepted as well.

    Every item carries `grounded`: True when the Circex provenance snippet of that field is found verbatim in
    the circular with the same id (requires `circulars`), False when it is not, None when there is no snippet
    or the circular was not supplied. Items with `grounded` False are dropped and counted.
    """
    by_id: dict[int, str] = {}
    for c in circulars or []:
        try:
            by_id[int(c["circularId"])] = norm_ws((c.get("subject") or "") + "\n" + (c.get("body") or ""))
        except (KeyError, TypeError, ValueError):
            continue
    optical_reports: list[dict[str, Any]] = []
    xray_constraints: list[dict[str, Any]] = []
    localizations: list[dict[str, Any]] = []
    candidates: list[str] = []
    events: list[str] = []
    redshift: dict[str, Any] | None = None
    seen_opt: set[tuple[Any, str, str, float]] = set()
    seen_loc: set[tuple[Any, float, float]] = set()
    stats = {"records_ingested": 0, "records_retracted": 0, "items_grounded": 0, "items_unchecked": 0, "items_rejected": 0}

    def grounding(cid: int | None, span: dict[str, Any] | None, *, redshift_check=None) -> tuple[bool | None, str]:
        snippet = norm_ws(str((span or {}).get("snippet") or ""))
        if not snippet or cid not in by_id:
            stats["items_unchecked"] += 1
            return None, snippet
        if snippet in by_id[cid] and (redshift_check is None or _supports_redshift(snippet, *redshift_check)):
            stats["items_grounded"] += 1
            return True, snippet
        stats["items_rejected"] += 1
        return False, snippet

    def add_name(name: Any, into: list[str]) -> None:
        for n in (name if isinstance(name, (list, tuple)) else [name]):
            cn = canon_id(str(n)) if n else ""
            cn = re.sub(r"^GRB\s*(\d{6}[A-Z]{0,2})$", r"GRB \1", cn)
            if cn and cn not in into:
                into.append(cn)

    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        data = rec.get("data") if isinstance(rec.get("data"), dict) else rec
        if data.get("retraction") is True:
            stats["records_retracted"] += 1
            continue
        stats["records_ingested"] += 1
        cid_raw = next(
            (v for v in (rec.get("circularId"), rec.get("circular_id"), data.get("circularId"), data.get("circular_id")) if v is not None),
            None,
        )
        try:
            cid = int(cid_raw) if cid_raw is not None else None
        except (TypeError, ValueError):
            cid = None
        prov = data.get("provenance") if isinstance(data.get("provenance"), dict) else rec.get("provenance")
        reporter = data.get("reporter") if isinstance(data.get("reporter"), dict) else {}
        base_instr = _first_str(data.get("instrument") or rec.get("instrument") or data.get("telescope") or rec.get("telescope")
                                or reporter.get("instrument") or reporter.get("mission"))
        if isinstance(data.get("event"), dict):
            add_name(data["event"].get("event_name"), events)

        for i, row in enumerate(data.get("photometry") or rec.get("photometry") or []):
            if not isinstance(row, dict):
                continue
            instr = _first_str(row.get("instrument_canonical") or row.get("instrument") or row.get("telescope_canonical") or row.get("telescope")) or base_instr
            common: dict[str, Any] = {"circular_id": cid, "source": "circex"}
            if instr:
                common["instrument"] = instr
            if _finite_float(row.get("obs_mjd")) is not None:
                common["obs_mjd"] = _finite_float(row.get("obs_mjd"))
            obs_time = row.get("obs_time") if row.get("obs_time") is not None else row.get("observation_start")
            if obs_time is not None:
                common["obs_time"] = obs_time
            if row.get("object_name"):
                add_name(row["object_name"], candidates)
                common["object_name"] = canon_id(str(row["object_name"]))

            eflux = _finite_float(row.get("energy_flux"))
            elim = _finite_float(row.get("limiting_energy_flux"))
            eband = row.get("energy_band_kev") if isinstance(row.get("energy_band_kev"), (list, tuple)) else None
            if (eflux is not None or elim is not None) and eband and (_finite_float(eband[-1]) or 1e9) <= 12.0:
                flux = eflux if eflux is not None else elim
                if not 0.0 < flux < 1e-4:
                    continue
                ok, snippet = grounding(cid, _circex_span(prov, f"photometry[{i}]"))
                if ok is False:
                    continue
                pred = predict_opt_mag_from_xray(flux) if eflux is not None else None
                xray_constraints.append({**common, "detected": eflux is not None, "flux_erg_cm2_s": flux, "energy_band_kev": [float(e) for e in eband],
                                         "predicted_r_mag_range": list(pred) if pred else None, "grounded": ok, "quote": snippet})
                continue

            band = norm_ws(str(row.get("filter") or row.get("band") or row.get("bandpass") or ""))
            mag = _finite_float(row.get("mag"))
            lim = _finite_float(row.get("limiting_mag") if row.get("limiting_mag") is not None else row.get("upper_limit"))
            if mag is not None and 8.0 <= mag <= 28.0 and row.get("is_detection") is not False:
                rtype, val = "detection", mag
            elif lim is not None and 8.0 <= lim <= 28.0:
                rtype, val = "upper_limit", lim
            else:
                continue
            key = (cid, rtype, band.lower(), round(val, 2))
            if key in seen_opt:
                continue
            ok, snippet = grounding(cid, _circex_span(prov, f"photometry[{i}]"))
            if ok is False:
                continue
            seen_opt.add(key)
            entry: dict[str, Any] = {"report_type": rtype, "band": band, "mag": val, **common, "grounded": ok, "quote": snippet}
            mag_err = _finite_float(row.get("mag_error") if row.get("mag_error") is not None else row.get("magerr"))
            if rtype == "detection" and mag_err is not None and mag_err >= 0:
                entry["mag_error"] = mag_err
            for k in ("bandpass", "mag_system"):
                if row.get(k):
                    entry[k] = row[k]
            optical_reports.append(entry)

        targets: list[Any] = []
        if isinstance(data.get("localization"), dict):
            targets.append({**data["localization"], "_span": _circex_span(prov, "localization")})
        targets += list(data.get("targets") or rec.get("targets") or [])
        if any(k in data for k in ("ra", "dec")):
            targets.append(data)
        elif any(k in rec for k in ("ra", "dec")):
            targets.append(rec)
        for tgt in targets:
            if not isinstance(tgt, dict):
                continue
            add_name(tgt.get("event_name") or tgt.get("target_name") or tgt.get("name"), candidates)
            ra, dec = _finite_float(tgt.get("ra")), _finite_float(tgt.get("dec"))
            if ra is None or dec is None or not (0.0 <= ra < 360.0 and -90.0 <= dec <= 90.0):
                continue
            lkey = (cid, round(ra, 4), round(dec, 4))
            if lkey in seen_loc:
                continue
            err = tgt.get("ra_dec_error")
            rad = _finite_float(err[0] if isinstance(err, (list, tuple)) and err else err)
            if rad is None:
                rad = _finite_float(tgt.get("radius_deg"))
            if rad is None and tgt.get("radius_arcsec") is not None:
                ras = _finite_float(tgt.get("radius_arcsec"))
                rad = ras / 3600.0 if ras is not None else None
            stated = rad is not None and 0.0 < rad <= 180.0
            ok, snippet = grounding(cid, tgt.get("_span"))
            if ok is False:
                continue
            seen_loc.add(lkey)
            cont = _finite_float(tgt.get("containment_probability"))
            localizations.append({
                "ra": round(ra, 6),
                "dec": round(dec, 6),
                "radius_deg": rad if stated else 5.0 / 3600.0,
                "radius_stated": stated,
                "containment": cont if cont is not None else (0.9 if stated and "ra_dec_error" in tgt else None),
                "instrument": _first_str(tgt.get("instrument")) or base_instr,
                "circular_id": cid,
                "source": "circex",
                "grounded": ok,
                "quote": snippet,
            })

        if redshift is None:
            rz = data.get("redshift") if data.get("redshift") is not None else rec.get("redshift")
            if isinstance(rz, dict):
                zf = _finite_float(next((rz[k] for k in ("redshift", "z", "value") if rz.get(k) is not None), None))
                is_lim = bool(rz.get("is_limit", False))
            else:
                zf, is_lim = _finite_float(rz), False
            if zf is not None and 0.0 < zf < 15.0:
                ok, snippet = grounding(cid, _circex_span(prov, "redshift"), redshift_check=(zf, is_lim))
                if ok is not False:
                    redshift = {"z": zf, "is_limit": is_lim, "circular_id": cid, "source": "circex", "grounded": ok, "quote": snippet}
                    if isinstance(rz, dict):
                        for k in ("redshift_error", "redshift_measure", "redshift_type"):
                            if rz.get(k) is not None:
                                redshift[k] = rz[k]

    localizations.sort(key=lambda l: (l["radius_deg"], -(l["circular_id"] or 0)))
    return {
        "optical_reports": optical_reports,
        "xray_constraints": xray_constraints,
        "localizations": localizations,
        "redshift": redshift,
        "events": events,
        "candidates": candidates,
        "records_ingested": stats["records_ingested"],
        "stats": stats,
    }


def parse_grb_circulars(
    grb_id: str,
    circulars: list[dict[str, Any]],
    circex_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministic GRB constraint extractor (T90, IPN annuli, X-ray flux -> beta_OX, optical limits/detections, z, quoted sky positions).

    Optionally merges `skyportal/Circex` extractions (optical photometry, X-ray fluxes, localization, redshift); see `ingest_circex_records`.
    """
    dur, annuli, xrays, opts, redshift = None, [], [], [], None
    for c in circulars:
        cid = int(c["circularId"])
        txt = (c.get("subject") or "") + "\n" + (c.get("body") or "")
        if (m := T90_RE.search(txt)):
            dur = {"t90_s": float(re.sub(r"[~<>\s]", "", m.group(1))), "circular_id": cid, "quote": _quote_slice(txt, m.start(), m.end())}
        if (mc := IPN_CENTER_RE.search(txt)):
            if (mr := IPN_RAD_RE.search(txt[mc.start() : mc.start() + 500])):
                hw = float(mr.group(2)) / (60.0 if ("arcmin" in mr.group(3).lower() or mr.group(3) == "'") else 1.0)
                annuli.append({"ra_center_deg": float(mc.group(1)), "dec_center_deg": float(mc.group(2)), "radius_deg": float(mr.group(1)), "half_width_deg": hw, "circular_id": cid, "quote": _quote_slice(txt, mc.start(), mc.start() + mr.end())})
        if re.search(r"\b(?:XRT|FXT|WXT|X-ray|Einstein\s+Probe|Swift)\b", txt, re.I):
            for mx in XRAY_FLUX_RE.finditer(txt):
                ctx = txt[max(0, mx.start() - 100) : mx.end() + 40]
                if re.search(r"fluence|10-1000|15-150|15-350", ctx, re.I):
                    continue
                xrays.append({"instrument": "X-ray", "detected": not bool(re.search(r"upper\s+limit|<", ctx, re.I)), "flux_erg_cm2_s": float(mx.group(1)) * (10.0 ** int(mx.group(2))), "circular_id": cid, "quote": _quote_slice(txt, mx.start(), mx.end())})
                break
        if (mu := OPT_UL_RE.search(txt)):
            mag_s = mu.group(2) or mu.group(3)
            if mag_s:
                opts.append({"report_type": "upper_limit", "band": mu.group(1) or mu.group(4) or "", "mag": float(mag_s), "circular_id": cid, "quote": _quote_slice(txt, mu.start(), mu.end())})
        if (md := OPT_DET_RE.search(txt)):
            opts.append({"report_type": "detection", "band": md.group(1), "mag": float(md.group(2)), "circular_id": cid, "quote": _quote_slice(txt, md.start(), md.end())})
        if redshift is None and (mz := Z_RE.search(txt)):
            raw_z = mz.group(1).strip()
            redshift = {"z": float(raw_z.lstrip("<> ")), "is_limit": raw_z.startswith(("<", ">")), "circular_id": cid, "quote": _quote_slice(txt, mz.start(), mz.end())}

    out = verify_grb_constraints({"grb": grb_id, "duration": dur, "ipn_annuli": annuli, "xray_constraints": xrays, "optical_reports": opts, "redshift": redshift, "localizations": extract_localizations(circulars)}, circulars)
    if circex_records:
        cx = ingest_circex_records(circex_records, circulars)
        seen_opt = {(o.get("circular_id"), o["report_type"], o.get("band", "").lower(), round(float(o["mag"]), 2)) for o in out["optical_reports"]}
        for o in cx["optical_reports"]:
            okey = (o.get("circular_id"), o["report_type"], o.get("band", "").lower(), round(float(o["mag"]), 2))
            if okey not in seen_opt:
                seen_opt.add(okey)
                out["optical_reports"].append(o)
        seen_x = {(x.get("circular_id"), x.get("flux_erg_cm2_s")) for x in out["xray_constraints"]}
        for x in cx["xray_constraints"]:
            if (x.get("circular_id"), x.get("flux_erg_cm2_s")) not in seen_x:
                seen_x.add((x.get("circular_id"), x.get("flux_erg_cm2_s")))
                out["xray_constraints"].append(x)
        # same circular and same position within 2 arcsec is one localization; the regex entry (with its quoted radius) is kept
        for l in cx["localizations"]:
            if not any(l.get("circular_id") == k.get("circular_id") and sep_deg(l["ra"], l["dec"], k["ra"], k["dec"]) < 2.0 / 3600.0 for k in out["localizations"]):
                out["localizations"].append(l)
        out["localizations"].sort(key=lambda l: (l["radius_deg"], -(l.get("circular_id") or 0)))
        if out["redshift"] is None and cx["redshift"] is not None:
            out["redshift"] = cx["redshift"]
        out["circex_stats"] = cx["stats"]
        out["circex_ingested"] = cx["records_ingested"]
    return out
