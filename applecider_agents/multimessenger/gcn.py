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
    r"\b(?:SN\s*I[abc]?|SN\s*II[PbnL]?|Type\s+I[abc]|Type\s+II|CV|cataclysmic\s+variable|"
    r"dwarf\s+nova|AGN|QSO|quasar|M-?dwarf|galactic\s+star|variable\s+star|TDE|nova)\b",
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

T90_RE = re.compile(r"\bT[_\s]?90\b[^0-9]{0,30}?([~<>]?\s*\d+(?:\.\d+)?)\s*(?:(?:\+/-|\±|\+-)\s*\d+(?:\.\d+)?\s*)?(s|sec|seconds?)\b", re.I)
IPN_CENTER_RE = re.compile(r"annulus\s+centered\s+at\s+RA\(2000\)\s*=?\s*(\d{1,3}\.\d+)\s*(?:deg)?\s*,?\s*Dec\(2000\)\s*=?\s*([+-]?\d{1,2}\.\d+)", re.I)
IPN_RAD_RE = re.compile(r"radius\s*(?:of|=)?\s*(\d{1,3}\.\d+)\s*(?:deg|degrees?)\s*(?:\+/-|\±|\+-)\s*(\d+(?:\.\d+)?)\s*(deg|degrees?|arcmin|')", re.I)
XRAY_FLUX_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:x|\*|×)\s*10\^?\{?(-1[0-5]|-[7-9])\}?\s*erg\s*cm\^?-2\s*s\^?-1", re.I)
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


def parse_gw_circulars(event_id: str, circulars: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic GW circular tracker with alias merging and strict verbatim verification."""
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

    for c in circulars:
        cid = int(c["circularId"])
        subj, body = c.get("subject") or "", c.get("body") or ""
        txt = subj + "\n" + body
        ev_cid = ev_cid or cid

        m_ret = RETRACT_RE.search(txt)
        if m_ret and ("retract" in subj.lower() or "ligo" in txt.lower() or "lvk" in txt.lower()):
            ev_status, ev_cid, ev_quote = "retracted", cid, _quote_slice(txt, m_ret.start(), m_ret.end())
        elif ev_status != "retracted":
            m_dg = DOWNGRADE_RE.search(txt)
            if m_dg:
                ev_status, ev_cid, ev_quote = "downgraded_low_significance", cid, _quote_slice(txt, m_dg.start(), m_dg.end())

        if (md := DIST_RE.search(txt)):
            dist_mpc = float(md.group(1))
        if (ma := AREA_RE.search(txt)):
            area_90 = float(ma.group(1).replace(",", ""))

        for line in txt.splitlines():
            lids = _extract_ids(line)
            if len(lids) == 2 and re.match(r"[A-Za-z]+", lids[0]).group(0).upper() != re.match(r"[A-Za-z]+", lids[1]).group(0).upper():
                union(lids[0], lids[1])

        ids = _extract_ids(txt)
        lines = txt.splitlines()
        for nm in ids:
            find(nm)
            rec = id_info.setdefault(nm, {"circular_ids": [], "status": "viable", "classification": "", "reason": "", "status_circular_id": cid, "evidence_quote": ""})
            if cid not in rec["circular_ids"]:
                rec["circular_ids"].append(cid)
            blocks = [txt] if len(ids) == 1 else ["\n".join(lines[i : min(len(lines), i + 2)]) for i, ln in enumerate(lines) if nm.lower().replace(" ", "") in ln.lower().replace(" ", "")]
            for blk in blocks:
                for pat, st_name in (
                    (ARTIFACT_RE, "ruled_out_artifact_or_moving"),
                    (PREMERGER_RE, "ruled_out_photometry_or_premerger"),
                    (HOST_DIST_RE, "ruled_out_host_distance_or_galactic"),
                    (SPEC_RULEOUT_RE, "ruled_out_spectroscopy"),
                    (GENERAL_RULEOUT_RE, "ruled_out_other"),
                ):
                    m = pat.search(blk)
                    if m:
                        if st_name == "ruled_out_spectroscopy" and re.search(r"\bnot\s+(?:a\s+)?" + re.escape(m.group(0)), blk, re.I):
                            continue
                        rec.update(
                            status=st_name,
                            classification=m.group(0) if st_name == "ruled_out_spectroscopy" else rec["classification"],
                            reason=m.group(0),
                            status_circular_id=cid,
                            evidence_quote=_quote_slice(blk, m.start(), m.end()),
                        )
                        break
                else:
                    continue
                break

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

    return {"grb": ext.get("grb"), "duration": dur_out, "ipn_annuli": annuli, "xray_constraints": xrays, "optical_reports": opts, "redshift": z_out, "verification_stats": stats}


def parse_grb_circulars(grb_id: str, circulars: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic GRB physical constraint extractor (T90, IPN annuli, X-ray flux -> beta_OX, optical limits/detections, z)."""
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

    return verify_grb_constraints({"grb": grb_id, "duration": dur, "ipn_annuli": annuli, "xray_constraints": xrays, "optical_reports": opts, "redshift": redshift}, circulars)
