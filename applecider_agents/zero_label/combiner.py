"""Empirical percentile-rank fusion combining numerical ML models and AST-sandboxed agent rules."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any

import numpy as np

from .sandbox import run_scoring_program


def empirical_percentile_rank(
    scores: Sequence[float],
    ids: Sequence[str] | None = None,
) -> np.ndarray:
    """Map raw scores to empirical percentile ranks in ``[0, 1]`` (higher = top-ranked).

    When ``ids`` is provided, equal scores are broken deterministically via a
    SHA-256 hash of each identifier so ties cannot inherit input ordering bias.
    """
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    arr = np.where(np.isfinite(arr), arr, -1e18)
    if ids is not None:
        if len(ids) != n:
            raise ValueError("ids length must match scores length")
        ties = [
            int(hashlib.sha256(str(oid).encode()).hexdigest()[:12], 16) for oid in ids
        ]
        order = sorted(range(n), key=lambda i: (arr[i], ties[i]))
        ranks = np.empty(n, dtype=np.float64)
        for rank_idx, orig_idx in enumerate(order):
            ranks[orig_idx] = rank_idx / (n - 1)
        return ranks

    # Midrank percentile when no IDs are supplied
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) / (n - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def combine_ml_and_agent_ranks(
    ml_scores: Sequence[float],
    agent_scores: Sequence[float],
    *,
    weight_ml: float = 0.5,
    ids: Sequence[str] | None = None,
) -> np.ndarray:
    """Combine ML and phenomenological agent scores via equal-weight percentile-rank averaging.

    Implements ``C = w * rank(T_LFO) + (1 - w) * rank(A)`` (default ``w = 0.5``).
    """
    if len(ml_scores) != len(agent_scores):
        raise ValueError("ml_scores and agent_scores must have equal length")
    w = float(weight_ml)
    if not (0.0 <= w <= 1.0):
        raise ValueError("weight_ml must lie in [0, 1]")
    r_ml = empirical_percentile_rank(ml_scores, ids=ids)
    r_ag = empirical_percentile_rank(agent_scores, ids=ids)
    return w * r_ml + (1.0 - w) * r_ag


def rank_average_programs(
    program_sources: Sequence[str],
    feature_rows: Sequence[dict[str, Any]],
    *,
    ids: Sequence[str] | None = None,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Run an ensemble of AST-sandboxed programs and average their within-set percentile ranks."""
    valid_ranks: list[np.ndarray] = []
    errors: list[dict[str, Any]] = []
    for idx, src in enumerate(program_sources):
        scores, err = run_scoring_program(src, feature_rows, timeout_s=timeout_s)
        if scores is None:
            errors.append({"program_index": idx, "error": err})
            continue
        valid_ranks.append(empirical_percentile_rank(scores, ids=ids))

    if not valid_ranks:
        return {
            "n_valid": 0,
            "n_total": len(program_sources),
            "scores": None,
            "errors": errors,
        }
    mean_rank = np.mean(np.vstack(valid_ranks), axis=0)
    return {
        "n_valid": len(valid_ranks),
        "n_total": len(program_sources),
        "scores": mean_rank.tolist(),
        "errors": errors,
    }
