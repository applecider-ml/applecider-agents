"""Multi-pipeline GW/GRB follow-up campaign runner fusing causal optical/XRT state with circulars."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..core import config as C
from ..core import provider as P
from .provenance import (
    ProvenanceGuard,
    apply_optical_pretrigger_override,
    extract_json_object,
)
from .supervisor import build_guard_repair_feedback

CAMPAIGN_SYSTEM_PROMPT = """You are an astrophysical Target-of-Opportunity (ToO) triage agent fusing:
1. Causal optical survey photometry and Swift-XRT/UVOT arcsecond astrometry, and
2. Chronological multi-messenger GCN circulars.

CLOSED-ENUM SCHEMA AND PROVENANCE RULES:
- Return ONLY a single valid JSON object matching the schema below (no prose outside JSON).
- Reference ONLY candidate IDs from `Allowed Candidate Enum`. Never invent new IDs.
- Every update MUST cite `circ_id` from the CURRENT batch and an EXACT verbatim `quote` (>= 10 characters copied directly from that circular).
- Allowed candidate statuses:
  * "confirmed_counterpart": confirmed GW/GRB counterpart (e.g. spectroscopic afterglow/kilonova redshift, confirmed fading optical counterpart inside arcsecond XRT/UVOT/IPN localization, or an associated broad-lined Type Ic-BL GRB-SN).
  * "vetoed_contaminant": definitively ruled out non-counterpart (unrelated Type Ia/II SN, CV, AGN, star; pre-trigger archival detection; outside refined IPN/Fermi/XRT localization; or multi-epoch constancy).
- SAFETY RULES:
  * NEVER veto a candidate solely on an optical upper limit / non-detection.
  * NEVER veto a candidate because a circular mentions a survey name ("supernova survey") or an emerging GRB-associated supernova.
  * Emit event retraction ONLY if the trigger itself is officially retracted (never on "no evidence for retracting").

JSON SCHEMA:
{
  "event_status_update": null,
  "candidate_updates": [
    {
      "cand_id": "CAND_01",
      "status": "confirmed_counterpart",
      "reason": "spectroscopic_afterglow_redshift",
      "circ_id": "CIRC_001",
      "quote": "exact >=10-char verbatim substring from CIRC_001"
    }
  ]
}
"""


def format_campaign_state(
    known_candidates: list[str],
    candidate_states: dict[str, dict[str, Any]],
    event_status: str,
    optical_snapshot: dict[str, dict[str, Any]],
) -> str:
    """Render current campaign belief state and causal Pipeline-1 optical/XRT snapshot."""
    lines = [
        f"Current Event Status: {event_status}",
        f"Allowed Candidate Enum: {', '.join(known_candidates) if known_candidates else '(none)'}",
    ]
    for cid in known_candidates:
        st = (candidate_states.get(cid) or {}).get("status", "active_too")
        op = (optical_snapshot or {}).get(cid) or {}
        tags: list[str] = []
        if op.get("pre_trigger_veto"):
            tags.append("OPT_PRE_TRIGGER_VETO=True")
        if op.get("drb_veto"):
            tags.append("OPT_DRB_VETO=True")
        if op.get("has_local_phot"):
            tags.append(
                f"n_det_post={op.get('n_det_post', 0)}, fade={float(op.get('fade_mag_per_day', 0.0)):+.2f} mag/d"
            )
        if op.get("min_xrt_sep_arcsec") is not None:
            tags.append(
                f'min_XRT_sep={op["min_xrt_sep_arcsec"]}" '
                f"(coincident={op.get('xrt_coincident')}, mismatch_veto={op.get('xrt_mismatch_veto')})"
            )
        tag_str = " | ".join(tags) if tags else "no local optical/XRT update yet"
        lines.append(f"  - {cid}: status={st} [{tag_str}]")
    return "\n".join(lines)


def _default_llm_call(system_prompt: str, user_prompt: str) -> str:
    if not C.BASE_URL:
        raise RuntimeError(
            "APPLECIDER_AGENTS_BASE_URL must be set for LLM campaign tracking"
        )
    max_tok = getattr(C, "MAX_TOKENS", None) or 4096
    payload = {
        "model": C.MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": C.TEMPERATURE,
        "max_tokens": max_tok,
    }
    out = P._post("/chat/completions", payload)
    return str(out["choices"][0]["message"].get("content") or "")


class MultiPipelineCampaignRunner:
    """Chronological multi-pipeline campaign tracker with deterministic provenance & optical safety.

    When ``use_llm=False`` (default), runs strictly deterministic optical + XRT
    astrometric tracking with zero network or model calls. When ``use_llm=True``,
    queries an OpenAI-compatible endpoint (or custom ``llm_fn``) batch by batch,
    verifies every circular claim through ``ProvenanceGuard``, and enforces
    causal optical pre-trigger overrides at every checkpoint.
    """

    def __init__(
        self,
        *,
        use_llm: bool = False,
        llm_fn: Callable[[str, str], str] | None = None,
        min_quote_len: int = 10,
        guard_repair: bool = False,
    ) -> None:
        self.use_llm = bool(use_llm)
        self.llm_fn = llm_fn or _default_llm_call
        self.min_quote_len = int(min_quote_len)
        self.guard_repair = bool(guard_repair)

    def run_episode(self, episode: dict[str, Any]) -> dict[str, Any]:
        known_list = list(episode.get("known_candidates") or [])
        guard = ProvenanceGuard(set(known_list), min_quote_len=self.min_quote_len)
        ev_status = "active"
        cands: dict[str, dict[str, Any]] = {
            cid: {"status": "active_too", "source": "init"} for cid in known_list
        }

        checkpoints = list(episode.get("checkpoints") or [("168h", 168.0)])
        p1_by_cp = episode.get("pipeline1_and_astrometry") or {}
        batches = list(episode.get("batches") or [])

        cp_snaps: dict[str, Any] = {}
        n_turns = n_repair_turns = n_repair_recovered = n_parse_fail = n_api_fail = 0
        b_idx = 0

        for cp_key, cp_h in checkpoints:
            p1_snap = (
                (p1_by_cp.get(cp_key) or {}).get("candidates")
                or p1_by_cp.get(cp_key)
                or {}
            )
            while (
                b_idx < len(batches)
                and float(batches[b_idx].get("t_end_hours", 0.0)) <= float(cp_h) + 1e-9
            ):
                batch = batches[b_idx]
                b_idx += 1
                if not self.use_llm:
                    continue
                n_turns += 1
                circs = batch.get("circulars") or []
                circ_blocks = []
                for c in circs:
                    cid = (
                        c.get("circ_id") or c.get("circ_anon_id") or c.get("circularId")
                    )
                    dt_h = float(c.get("dt_hours", 0.0))
                    subj = (
                        c.get("subject_anon")
                        if "subject_anon" in c
                        else (c.get("subject") or "")
                    )
                    body = (
                        c.get("body_anon")
                        if "body_anon" in c
                        else (c.get("body") or "")
                    )
                    circ_blocks.append(
                        f"=== {cid} (T0 + {dt_h:.2f}h) ===\nSUBJECT: {subj}\n{body[:5200]}"
                    )

                user_prompt = "\n\n".join(
                    [
                        f"Campaign: {episode.get('episode_label', 'EVENT')} ({episode.get('kind', 'GW/GRB')})",
                        format_campaign_state(known_list, cands, ev_status, p1_snap),
                        "NEW CIRCULARS IN THIS BATCH:\n\n" + "\n\n".join(circ_blocks),
                    ]
                )
                try:
                    raw_text = self.llm_fn(CAMPAIGN_SYSTEM_PROMPT, user_prompt)
                except Exception:
                    n_api_fail += 1
                    continue
                parsed = extract_json_object(raw_text)
                if parsed is None:
                    n_parse_fail += 1
                    continue
                prev_rej_len = len(guard.rejection_reasons)
                clean, _, rej1 = guard.validate_turn(parsed, circs)
                accepted_cands_t1: set[str] = set()
                accepted_retr_t1 = False
                if (
                    clean["event_status_update"]
                    and clean["event_status_update"]["status"] == "retracted"
                ):
                    ev_status = "retracted"
                    accepted_retr_t1 = True
                for u in clean["candidate_updates"]:
                    accepted_cands_t1.add(u["cand_id"])
                    cands[u["cand_id"]] = {
                        "status": u["status"],
                        "source": "llm_gcn",
                        "reason": u["reason"],
                        "circ_id": u["circ_id"],
                        "quote": u["quote"],
                    }

                if self.guard_repair and rej1 > 0:
                    n_repair_turns += 1
                    new_rejs = guard.rejection_reasons[prev_rej_len:]
                    batch_cids = [
                        str(c.get("circ_id") or c.get("circ_anon_id") or c.get("circularId") or "")
                        for c in circs
                    ]
                    repair_prompt = (
                        user_prompt
                        + "\n\nPREVIOUS RESPONSE:\n"
                        + raw_text[:4000]
                        + "\n\n"
                        + build_guard_repair_feedback(new_rejs, known_list, batch_cids)
                    )
                    try:
                        raw_rep = self.llm_fn(CAMPAIGN_SYSTEM_PROMPT, repair_prompt)
                    except Exception:
                        n_api_fail += 1
                    else:
                        parsed_rep = extract_json_object(raw_rep)
                        if parsed_rep is None:
                            n_parse_fail += 1
                        else:
                            rep_guard = ProvenanceGuard(
                                set(known_list), min_quote_len=self.min_quote_len
                            )
                            clean_rep, _, _ = rep_guard.validate_turn(parsed_rep, circs)
                            if (
                                not accepted_retr_t1
                                and clean_rep["event_status_update"]
                                and clean_rep["event_status_update"]["status"] == "retracted"
                            ):
                                ev_status = "retracted"
                                n_repair_recovered += 1
                                guard.accepted += 1
                            for u in clean_rep["candidate_updates"]:
                                if u["cand_id"] not in accepted_cands_t1:
                                    cands[u["cand_id"]] = {
                                        "status": u["status"],
                                        "source": "llm_gcn_repaired",
                                        "reason": u["reason"],
                                        "circ_id": u["circ_id"],
                                        "quote": u["quote"],
                                    }
                                    n_repair_recovered += 1
                                    guard.accepted += 1

            cands = apply_optical_pretrigger_override(cands, p1_snap)
            cp_snaps[cp_key] = {
                "event_status": ev_status,
                "candidates": {k: dict(v) for k, v in cands.items()},
            }

        return {
            "episode_label": episode.get("episode_label", "EVENT"),
            "event_status": ev_status,
            "candidates": cands,
            "checkpoints": cp_snaps,
            "guard": {
                "accepted": guard.accepted,
                "rejected": guard.rejected,
                "rejection_reasons": guard.rejection_reasons[:30],
            },
            "operational": {
                "use_llm": self.use_llm,
                "guard_repair": self.guard_repair,
                "n_turns": n_turns,
                "n_repair_turns": n_repair_turns,
                "n_repair_recovered": n_repair_recovered,
                "n_api_fail": n_api_fail,
                "n_parse_fail": n_parse_fail,
            },
        }
