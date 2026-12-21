"""Supervisory execution and selective conflict arbitration for multi-pipeline triage.

Provides three composable management primitives verified by ``ProvenanceGuard``:
1. ``build_guard_repair_feedback``: deterministic feedback prompt for bounded
   single-turn guard-rejection recovery inside ``MultiPipelineCampaignRunner``.
2. ``combine_specialist_snapshots``: zero-token deterministic consensus
   (``union`` or ``intersection``) over two specialist campaign snapshots,
   safely abstaining on direct confirm-vs-veto conflicts.
3. ``SelectiveConflictArbiter``: invokes an LLM arbiter only on genuine
   conflicts (by default direct confirm-vs-veto clashes, or optionally all
   disagreements) with hash-randomized ``Specialist A`` / ``Specialist B``
   blinding and strict verbatim ``ProvenanceGuard`` verification.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from typing import Any

from .provenance import (
    ProvenanceGuard,
    extract_json_object,
    norm_ws,
)

ARBITER_SYSTEM_PROMPT = """You are a senior multi-messenger astrophysical Target-of-Opportunity (ToO) Supervisor Agent adjudicating a conflict between two independent blinded triage specialists (`Specialist A` and `Specialist B`).

RULES AND PROVENANCE:
- Return ONLY a single valid JSON object matching the schema below (no prose outside JSON).
- You receive causal optical/astrometric telemetry, the two specialists' conflicting positions (with cited quotes if any), and the raw causal circulars available up to this checkpoint.
- Valid `final_status` values:
  * "confirmed_counterpart": definitive counterpart confirmation (spectroscopic afterglow/kilonova redshift, confirmed fading counterpart inside arcsecond X-ray/UVOT/IPN localization, or confirmed associated broad-lined Type Ic-BL GRB-SN).
  * "vetoed_contaminant": definitively ruled out as a non-counterpart (unrelated Type Ia/II SN, CV, AGN, star; pre-trigger archival detection; outside refined localization; or multi-epoch constancy).
  * "active_too": evidence is ambiguous, hedged, based solely on shallow upper limits, or insufficient to confirm or veto.
- STRICT SAFETY RULES:
  * Never veto solely on shallow optical upper limits or survey-name mentions ("supernova survey").
  * Never confirm solely on an unassociated catalog galaxy or an unconfirmed discovery alone.
  * When choosing "confirmed_counterpart" or "vetoed_contaminant", cite `circ_id` from the provided circulars and an EXACT >=10-character verbatim `quote` copied directly from that circular.
  * When choosing "active_too", set `circ_id` and `quote` to null.

JSON SCHEMA:
{
  "final_status": "confirmed_counterpart" | "vetoed_contaminant" | "active_too",
  "reason": "brief_snake_case_tag",
  "circ_id": "CIRC_001" | null,
  "quote": "exact >=10-char verbatim substring from CIRC_001" | null,
  "adjudication_note": "1 concise sentence explaining the resolution"
}
"""


def hash_slot_order(key: str) -> int:
    """Return deterministic 0/1 slot assignment to remove Specialist A/B order bias."""
    return hashlib.sha256(key.encode("utf-8")).digest()[0] % 2


def build_guard_repair_feedback(
    rejection_reasons: list[str],
    known_candidates: list[str],
    batch_circ_ids: list[str],
) -> str:
    """Build deterministic repair instructions for a single bounded guard-feedback retry."""
    cand_str = ", ".join(known_candidates) if known_candidates else "(none)"
    circ_str = ", ".join(batch_circ_ids) if batch_circ_ids else "(none)"
    return (
        "SUPERVISOR GUARD FEEDBACK: One or more updates in your previous JSON were rejected "
        f"by the deterministic ProvenanceGuard with exact reason(s): {rejection_reasons}.\n"
        "Return ONLY a corrected JSON object matching the exact schema for the rejected update(s).\n"
        "Requirements:\n"
        f"- Allowed Candidate Enum: {cand_str}\n"
        f"- Allowed circ_id values in this batch: {circ_str}\n"
        '- Allowed candidate statuses ONLY: "confirmed_counterpart" or "vetoed_contaminant".\n'
        '- Every "quote" MUST be an EXACT >=10-character verbatim substring copied '
        "character-for-character from the cited circular above (do not paraphrase).\n"
        "- In multi-candidate campaigns, the cited circular must mention that candidate ID.\n"
        "- If a transition is not explicitly supported verbatim in this batch, omit it."
    )


def _is_direct_conflict(st_a: str, st_b: str) -> bool:
    pair = {st_a, st_b}
    return pair == {"confirmed_counterpart", "vetoed_contaminant"}


def combine_specialist_snapshots(
    snap_a: dict[str, Any],
    snap_b: dict[str, Any],
    *,
    mode: str = "union",
) -> dict[str, Any]:
    """Deterministically fuse two specialist campaign snapshots with zero LLM tokens.

    Parameters
    ----------
    snap_a, snap_b:
        Campaign checkpoint snapshots with keys ``event_status`` and ``candidates``.
    mode:
        ``"union"`` promotes a decisive status when the other specialist abstains
        (``active_too``), while safely abstaining on direct confirm-vs-veto clashes;
        ``"intersection"`` requires exact agreement for any decisive state.
    """
    if mode not in ("union", "intersection"):
        raise ValueError(f"Unsupported consensus mode: {mode!r}")

    ev_a = str(snap_a.get("event_status") or "active")
    ev_b = str(snap_b.get("event_status") or "active")
    if ev_a == ev_b:
        ev_status = ev_a
    elif mode == "union":
        ev_status = "retracted" if "retracted" in (ev_a, ev_b) else "active"
    else:
        ev_status = "active"

    c_a = snap_a.get("candidates") or {}
    c_b = snap_b.get("candidates") or {}
    out_cands: dict[str, dict[str, Any]] = {}
    direct_conflicts: list[str] = []
    asymmetric_disagreements: list[str] = []

    for cid in sorted(set(c_a) | set(c_b)):
        da = c_a.get(cid) or {"status": "active_too"}
        db = c_b.get(cid) or {"status": "active_too"}
        sa = str(da.get("status") or "active_too")
        sb = str(db.get("status") or "active_too")

        if sa == sb:
            out_cands[cid] = dict(da)
            continue

        if _is_direct_conflict(sa, sb):
            direct_conflicts.append(cid)
            out_cands[cid] = {
                "status": "active_too",
                "source": f"det_{mode}_conflict_abstain",
            }
            continue

        asymmetric_disagreements.append(cid)
        if mode == "intersection":
            out_cands[cid] = {
                "status": "active_too",
                "source": "det_intersection_abstain",
            }
        elif sa == "active_too":
            out_cands[cid] = dict(db)
        else:
            out_cands[cid] = dict(da)

    return {
        "event_status": ev_status,
        "candidates": out_cands,
        "direct_conflicts": direct_conflicts,
        "asymmetric_disagreements": asymmetric_disagreements,
    }


def _select_circulars_for_candidate(
    causal_circulars: list[dict[str, Any]],
    cand_id: str,
    cited_ids: list[str],
    max_circs: int = 8,
) -> list[dict[str, Any]]:
    cited_set = {c for c in cited_ids if c}

    def _cid(c: dict[str, Any]) -> str:
        return str(c.get("circ_id") or c.get("circ_anon_id") or c.get("circularId") or "")

    def _txt(c: dict[str, Any]) -> str:
        subj = c.get("subject_anon") if "subject_anon" in c else (c.get("subject") or "")
        body = c.get("body_anon") if "body_anon" in c else (c.get("body") or "")
        return f"{subj}\n{body}"

    must = [c for c in causal_circulars if _cid(c) in cited_set]
    mention = [
        c
        for c in causal_circulars
        if _cid(c) not in cited_set and cand_id in _txt(c)
    ]
    rem = max(0, max_circs - len(must))
    picked = {_cid(c) for c in must + mention[-rem:]}
    if not picked:
        picked = {_cid(c) for c in causal_circulars[-4:]}
    return [c for c in causal_circulars if _cid(c) in picked]


class SelectiveConflictArbiter:
    """Selective blinded disagreement arbiter audited by ``ProvenanceGuard``.

    By default (``policy="direct_conflicts_only"``), resolves asymmetric
    abstain-vs-decisive splits via zero-token ``combine_specialist_snapshots(..., mode="union")``
    and invokes the LLM arbiter only on direct confirm-vs-veto clashes. Set
    ``policy="all_disagreements"`` to arbitrate every status disagreement.
    """

    def __init__(
        self,
        llm_fn: Callable[[str, str], str],
        *,
        policy: str = "direct_conflicts_only",
        min_quote_len: int = 10,
    ) -> None:
        if policy not in ("direct_conflicts_only", "all_disagreements"):
            raise ValueError(f"Unsupported arbitration policy: {policy!r}")
        self.llm_fn = llm_fn
        self.policy = policy
        self.min_quote_len = int(min_quote_len)

    def _validate_decision(
        self,
        parsed: dict[str, Any] | None,
        cand_id: str,
        known_set: set[str],
        causal_circulars: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], bool, str]:
        if not isinstance(parsed, dict):
            return {"status": "active_too", "source": "arbiter_fallback_parse"}, False, "parse_fail"
        st = str(parsed.get("final_status") or "").strip()
        if st == "ruled_out":
            st = "vetoed_contaminant"
        if st == "active_too":
            return (
                {
                    "status": "active_too",
                    "source": "arbiter_abstain",
                    "reason": str(parsed.get("reason") or ""),
                    "adjudication_note": str(parsed.get("adjudication_note") or "")[:300],
                },
                True,
                "ok_abstain",
            )
        if st not in ("confirmed_counterpart", "vetoed_contaminant"):
            return (
                {"status": "active_too", "source": "arbiter_fallback_status"},
                False,
                f"bad_status:{st}",
            )

        guard = ProvenanceGuard(known_set, min_quote_len=self.min_quote_len)
        probe = {
            "event_status_update": None,
            "candidate_updates": [
                {
                    "cand_id": cand_id,
                    "status": st,
                    "reason": str(parsed.get("reason") or ""),
                    "circ_id": str(parsed.get("circ_id") or "").strip(),
                    "quote": str(parsed.get("quote") or ""),
                }
            ],
        }
        clean, acc, _ = guard.validate_turn(probe, causal_circulars)
        if acc == 1 and clean["candidate_updates"]:
            u = clean["candidate_updates"][0]
            return (
                {
                    "status": u["status"],
                    "source": "arbiter_verified",
                    "reason": u["reason"],
                    "circ_id": u["circ_id"],
                    "quote": norm_ws(u["quote"]),
                    "adjudication_note": str(parsed.get("adjudication_note") or "")[:300],
                },
                True,
                "ok_decisive",
            )
        reason = guard.rejection_reasons[0] if guard.rejection_reasons else "guard_fail"
        return {"status": "active_too", "source": "arbiter_fallback_guard"}, False, reason

    def resolve_snapshot(
        self,
        *,
        episode_label: str,
        known_candidates: list[str],
        snap_1: dict[str, Any],
        snap_2: dict[str, Any],
        causal_circulars: list[dict[str, Any]],
        optical_snapshot: dict[str, dict[str, Any]] | None = None,
        checkpoint: str = "336h",
    ) -> dict[str, Any]:
        """Resolve disagreements between two specialist snapshots under strict provenance."""
        base = combine_specialist_snapshots(snap_1, snap_2, mode="union")
        targets = list(base["direct_conflicts"])
        if self.policy == "all_disagreements":
            targets.extend(base["asymmetric_disagreements"])

        known_set = set(known_candidates)
        c1 = snap_1.get("candidates") or {}
        c2 = snap_2.get("candidates") or {}
        out_cands = {k: dict(v) for k, v in base["candidates"].items()}

        n_calls = n_guard_ok = n_guard_rej = 0
        logs: list[dict[str, Any]] = []

        for cid in sorted(targets):
            d1 = c1.get(cid) or {"status": "active_too"}
            d2 = c2.get(cid) or {"status": "active_too"}
            flip = hash_slot_order(f"{episode_label}:{cid}:{checkpoint}")
            pos_a, pos_b = (d1, d2) if flip == 0 else (d2, d1)
            rel_circs = _select_circulars_for_candidate(
                causal_circulars,
                cid,
                [str(pos_a.get("circ_id") or ""), str(pos_b.get("circ_id") or "")],
            )
            circ_blocks = []
            for c in rel_circs:
                c_id = c.get("circ_id") or c.get("circ_anon_id") or c.get("circularId")
                subj = c.get("subject_anon") if "subject_anon" in c else (c.get("subject") or "")
                body = c.get("body_anon") if "body_anon" in c else (c.get("body") or "")
                circ_blocks.append(f"=== {c_id} ===\nSUBJECT: {subj}\n{body[:4500]}")

            def _fmt(label: str, pos: dict[str, Any]) -> str:
                parts = [f"{label}: status={pos.get('status', 'active_too')}"]
                if pos.get("reason"):
                    parts.append(f"reason={pos['reason']}")
                if pos.get("circ_id"):
                    parts.append(f"circ_id={pos['circ_id']}")
                if pos.get("quote"):
                    parts.append(f'quote="{pos["quote"]}"')
                return " | ".join(parts)

            p1_c = (optical_snapshot or {}).get(cid) or {}
            user_prompt = "\n\n".join(
                [
                    f"Campaign: {episode_label} | Checkpoint: {checkpoint} | Target Candidate: {cid}",
                    f"Allowed Candidate Enum: {', '.join(known_candidates)}",
                    f"Causal Optical/XRT Telemetry: {json.dumps(p1_c, sort_keys=True) if p1_c else 'none'}",
                    "CONFLICTING SPECIALIST ASSESSMENTS (blinded order):\n"
                    + _fmt("Specialist A", pos_a)
                    + "\n"
                    + _fmt("Specialist B", pos_b),
                    "RAW CAUSAL CIRCULARS:\n\n" + "\n\n".join(circ_blocks),
                ]
            )
            n_calls += 1
            try:
                raw = self.llm_fn(ARBITER_SYSTEM_PROMPT, user_prompt)
                parsed = extract_json_object(raw)
                res_cand, ok, tag = self._validate_decision(parsed, cid, known_set, causal_circulars)
            except Exception:
                res_cand, ok, tag = {"status": "active_too", "source": "arbiter_api_fail"}, False, "api_fail"

            if tag == "ok_decisive":
                n_guard_ok += 1
            elif not ok:
                n_guard_rej += 1

            out_cands[cid] = res_cand
            logs.append(
                {
                    "cand_id": cid,
                    "flip_ab": flip,
                    "final_status": res_cand["status"],
                    "guard_tag": tag,
                }
            )

        return {
            "event_status": base["event_status"],
            "candidates": out_cands,
            "arbitration": {
                "policy": self.policy,
                "n_calls": n_calls,
                "n_guard_ok": n_guard_ok,
                "n_guard_rejected": n_guard_rej,
                "direct_conflicts": base["direct_conflicts"],
                "asymmetric_disagreements": base["asymmetric_disagreements"],
                "logs": logs,
            },
        }
