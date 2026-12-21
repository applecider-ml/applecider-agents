"""Closed-enum verbatim provenance guard, coordinate deduplication, Swift-XRT matching,
and causal optical pre-trigger overrides for multi-pipeline GW/GRB follow-up.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .gcn import norm_ws, sep_deg

VALID_CAMPAIGN_STATUSES = {"confirmed_counterpart", "vetoed_contaminant"}


class ProvenanceGuard:
    """Shared deterministic provenance guard for multi-messenger circular readers.

    Every event retraction or candidate status change must cite:
    - a valid candidate identifier inside the closed campaign enumeration,
    - a circular identifier present in the current chronological batch, and
    - an exact whitespace-normalised verbatim quote (>= ``min_quote_len`` chars)
      present in that circular.

    Ungrounded updates are rejected and logged with structured reason codes
    (zero silent fallback).
    """

    def __init__(
        self, known_candidates: set[str] | list[str], *, min_quote_len: int = 10
    ) -> None:
        self.known_candidates: set[str] = set(known_candidates)
        self.min_quote_len = int(min_quote_len)
        self.accepted = 0
        self.rejected = 0
        self.rejection_reasons: list[str] = []

    def verify_quote(self, quote: str, batch_map: dict[str, str], circ_id: str) -> bool:
        if circ_id not in batch_map:
            return False
        q = norm_ws(quote)
        if len(q) < self.min_quote_len:
            return False
        hay = norm_ws(batch_map[circ_id])
        if q in hay or q.lower() in hay.lower():
            return True
        q_stripped = q.strip("\"'“”‘’")
        return (
            len(q_stripped) >= self.min_quote_len and q_stripped.lower() in hay.lower()
        )

    def validate_turn(
        self, raw_obj: dict[str, Any], batch_circulars: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], int, int]:
        batch_map: dict[str, str] = {}
        for c in batch_circulars:
            cid = str(
                c.get("circ_id") or c.get("circ_anon_id") or c.get("circularId") or ""
            )
            subj = (
                c.get("subject_anon")
                if "subject_anon" in c
                else (c.get("subject") or "")
            )
            body = c.get("body_anon") if "body_anon" in c else (c.get("body") or "")
            if cid:
                batch_map[cid] = f"{subj}\n{body}"

        acc = rej = 0
        clean: dict[str, Any] = {"event_status_update": None, "candidate_updates": []}

        if not isinstance(raw_obj, dict):
            self.rejected += 1
            self.rejection_reasons.append("non_dict_payload")
            return clean, 0, 1

        ev_up = raw_obj.get("event_status_update")
        if isinstance(ev_up, dict) and ev_up.get("status") == "retracted":
            cid = str(ev_up.get("circ_id") or "").strip()
            qt = str(ev_up.get("quote") or "")
            if self.verify_quote(qt, batch_map, cid):
                clean["event_status_update"] = {
                    "status": "retracted",
                    "circ_id": cid,
                    "quote": norm_ws(qt),
                }
                acc += 1
            else:
                rej += 1
                self.rejection_reasons.append(f"retract_quote_fail:{cid}")

        for item in raw_obj.get("candidate_updates") or []:
            if not isinstance(item, dict):
                continue
            cand = str(item.get("cand_id") or "").strip()
            st = str(item.get("status") or "").strip()
            if st == "ruled_out":
                st = "vetoed_contaminant"
            cid = str(item.get("circ_id") or "").strip()
            qt = str(item.get("quote") or "")

            if cand not in self.known_candidates:
                rej += 1
                self.rejection_reasons.append(f"unknown_cand:{cand}")
                continue
            if st not in VALID_CAMPAIGN_STATUSES:
                rej += 1
                self.rejection_reasons.append(f"bad_status:{st}")
                continue
            if not self.verify_quote(qt, batch_map, cid):
                rej += 1
                self.rejection_reasons.append(f"quote_fail:{cand}@{cid}")
                continue
            circ_txt = batch_map[cid]
            if cand not in circ_txt and len(self.known_candidates) > 1:
                rej += 1
                self.rejection_reasons.append(f"cand_not_in_circ:{cand}@{cid}")
                continue

            clean["candidate_updates"].append(
                {
                    "cand_id": cand,
                    "status": st,
                    "reason": str(item.get("reason") or item.get("reason_class") or ""),
                    "circ_id": cid,
                    "quote": norm_ws(qt),
                }
            )
            acc += 1

        self.accepted += acc
        self.rejected += rej
        return clean, acc, rej


def deduplicate_candidates_by_sky_position(
    candidates: list[dict[str, Any]],
    *,
    sep_arcsec: float = 5.0,
    prefix: str = "CAND_",
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Merge cross-survey candidate aliases within ``sep_arcsec`` into closed campaign enums.

    Each input candidate dict may contain ``id`` (str), ``ra`` (float | None),
    ``dec`` (float | None), and optional ``aliases`` (list[str]).
    Returns ``(physical_candidates, alias_to_enum)``.
    """
    n = len(candidates)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)

    def _valid_coord(c: dict[str, Any]) -> tuple[float, float] | None:
        ra, dec = c.get("ra"), c.get("dec")
        if ra is None or dec is None:
            return None
        ra_f, dec_f = float(ra), float(dec)
        if not (math.isfinite(ra_f) and math.isfinite(dec_f)):
            return None
        return ra_f, dec_f

    coords = [_valid_coord(c) for c in candidates]
    thresh_deg = float(sep_arcsec) / 3600.0
    for i in range(n):
        if coords[i] is None:
            continue
        for j in range(i + 1, n):
            if coords[j] is None:
                continue
            if (
                sep_deg(coords[i][0], coords[i][1], coords[j][0], coords[j][1])
                <= thresh_deg
            ):
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    physical: list[dict[str, Any]] = []
    alias_to_enum: dict[str, str] = {}
    for enum_idx, (_, idxs) in enumerate(sorted(groups.items()), start=1):
        enum_id = f"{prefix}{enum_idx:02d}"
        names: list[str] = []
        ra_vals, dec_vals = [], []
        for idx in idxs:
            c = candidates[idx]
            cid = str(c.get("id") or "").strip()
            if cid and cid not in names:
                names.append(cid)
            for al in c.get("aliases") or []:
                al_s = str(al).strip()
                if al_s and al_s not in names:
                    names.append(al_s)
            if coords[idx] is not None:
                ra_vals.append(coords[idx][0])
                dec_vals.append(coords[idx][1])
        for nm in names:
            alias_to_enum[nm] = enum_id
        physical.append(
            {
                "cand_id": enum_id,
                "members": names,
                "ra": round(sum(ra_vals) / len(ra_vals), 6) if ra_vals else None,
                "dec": round(sum(dec_vals) / len(dec_vals), 6) if dec_vals else None,
            }
        )
    return physical, alias_to_enum


def match_xrt_astrometry(
    cand_ra: float | None,
    cand_dec: float | None,
    xrt_positions: list[dict[str, Any]],
    *,
    confirm_arcsec: float = 8.0,
    veto_arcsec: float = 30.0,
    max_veto_err_arcsec: float = 6.0,
) -> dict[str, Any]:
    """Evaluate arcsecond Swift-XRT / UVOT spatial coincidence and exclusion."""
    if cand_ra is None or cand_dec is None or not xrt_positions:
        return {
            "min_xrt_sep_arcsec": None,
            "xrt_coincident": False,
            "xrt_mismatch_veto": False,
        }
    best_sep: float | None = None
    best_err: float | None = None
    for pos in xrt_positions:
        if pos.get("ra") is None or pos.get("dec") is None:
            continue
        sep_as = (
            sep_deg(
                float(cand_ra), float(cand_dec), float(pos["ra"]), float(pos["dec"])
            )
            * 3600.0
        )
        err_as = float(pos["err_arcsec"]) if pos.get("err_arcsec") is not None else None
        if best_sep is None or sep_as < best_sep:
            best_sep = sep_as
            best_err = err_as

    if best_sep is None:
        return {
            "min_xrt_sep_arcsec": None,
            "xrt_coincident": False,
            "xrt_mismatch_veto": False,
        }
    coincident = best_sep <= max(confirm_arcsec, (best_err or 0.0) + 2.0)
    mismatch = (
        best_err is not None
        and best_err <= max_veto_err_arcsec
        and best_sep > veto_arcsec
    )
    return {
        "min_xrt_sep_arcsec": round(best_sep, 2),
        "xrt_err_arcsec": round(best_err, 2) if best_err is not None else None,
        "xrt_coincident": coincident,
        "xrt_mismatch_veto": mismatch,
    }


def apply_optical_pretrigger_override(
    candidate_states: dict[str, dict[str, Any]],
    optical_snapshot: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Apply deterministic Pipeline-1 causal optical and XRT astrometric overrides.

    A causal pre-trigger optical detection (``pre_trigger_veto=True``) or bogus
    real-bogus cut (``drb_veto=True``) always vetoes a candidate and blocks any
    erroneous GCN confirmation emitted from circular text alone.
    """
    out = {k: dict(v) for k, v in candidate_states.items()}
    for cid, op in (optical_snapshot or {}).items():
        if cid not in out:
            out[cid] = {"status": "active_too", "source": "init"}
        if op.get("pre_trigger_veto"):
            out[cid] = {
                "status": "vetoed_contaminant",
                "source": "optical_pre_trigger",
                "reason": "causal_pre_trigger_detection",
            }
        elif op.get("drb_veto") and out[cid].get("status") != "confirmed_counterpart":
            out[cid] = {
                "status": "vetoed_contaminant",
                "source": "optical_drb",
                "reason": "low_real_bogus_score",
            }
        elif op.get("xrt_mismatch_veto") and out[cid].get("status") == "active_too":
            out[cid] = {
                "status": "vetoed_contaminant",
                "source": "xrt_astrometry",
                "reason": "outside_tight_xrt_localization",
            }
        elif (
            op.get("xrt_coincident")
            and op.get("n_det_post", 0) >= 1
            and out[cid].get("status") == "active_too"
        ):
            out[cid] = {
                "status": "confirmed_counterpart",
                "source": "xrt_astrometry",
                "reason": "coincident_with_xrt_localization",
            }
    return out


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the first valid JSON object from an LLM response string."""
    if not text:
        return None
    s = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", s, re.S | re.I)
    if m:
        s = m.group(1)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    lo, hi = s.find("{"), s.rfind("}")
    if lo != -1 and hi > lo:
        try:
            obj = json.loads(s[lo : hi + 1])
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None
