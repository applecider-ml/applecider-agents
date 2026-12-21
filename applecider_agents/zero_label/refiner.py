"""Zero-label closed-loop Author-Auditor-Refiner helpers using known-class background only."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

KNOWN_CLASSES: tuple[str, ...] = ("SN_Ia", "SN_CC", "SLSN", "AGN", "TDE", "CV")


def summarize_known_class_distributions(
    feature_rows: Sequence[dict[str, Any]],
    class_labels: Sequence[str],
    *,
    known_classes: Sequence[str] = KNOWN_CLASSES,
) -> str:
    """Summarise p10/median/p90 feature distributions strictly on known background classes.

    Raises ``ValueError`` if any label outside ``known_classes`` is passed so
    rare-class examples can never leak into zero-label synthesis prompts.
    """
    allowed = set(known_classes)
    bad = sorted(set(class_labels) - allowed)
    if bad:
        raise ValueError(
            f"zero-label summary accepts only known background classes; unexpected labels: {bad}"
        )
    if len(feature_rows) != len(class_labels):
        raise ValueError("feature_rows and class_labels must have equal length")

    keys = sorted({k for row in feature_rows for k in row})
    labels_arr = np.asarray(class_labels, dtype=object)
    lines = [
        "feature | "
        + " | ".join(f"{c} (n={int((labels_arr == c).sum())})" for c in known_classes),
        "numbers: p10 / median / p90 [coverage]; booleans: fraction true [coverage]",
    ]
    for key in keys:
        cells: list[str] = []
        for cls in known_classes:
            idxs = np.where(labels_arr == cls)[0]
            if len(idxs) == 0:
                cells.append("-")
                continue
            vals = [
                feature_rows[i][key]
                for i in idxs
                if key in feature_rows[i] and feature_rows[i][key] is not None
            ]
            if not vals:
                cells.append("-")
            elif isinstance(vals[0], bool):
                cells.append(
                    f"{sum(vals) / len(vals):.2f} [{len(vals) / len(idxs):.1f}]"
                )
            elif isinstance(vals[0], str):
                mode = max(set(vals), key=vals.count)
                cells.append(f"{mode} [{len(vals) / len(idxs):.1f}]")
            else:
                p10, p50, p90 = np.percentile([float(v) for v in vals], [10, 50, 90])
                cells.append(
                    f"{p10:.3g} / {p50:.3g} / {p90:.3g} [{len(vals) / len(idxs):.1f}]"
                )
        lines.append(f"{key} | " + " | ".join(cells))
    return "\n".join(lines)


def audit_known_pool_contamination(
    scores: Sequence[float],
    class_labels: Sequence[str],
    *,
    top_frac: float = 0.02,
    known_classes: Sequence[str] = KNOWN_CLASSES,
) -> dict[str, Any]:
    """Audit top-``top_frac`` background contamination strictly across known classes.

    Returns counts and fractions per known class in the top tail without ever
    inspecting rare-class targets or simulated injections.
    """
    allowed = set(known_classes)
    bad = sorted(set(class_labels) - allowed)
    if bad:
        raise ValueError(
            f"contamination audit must run strictly on known classes; found {bad}"
        )
    n = len(scores)
    if n == 0 or n != len(class_labels):
        raise ValueError("scores and class_labels must be non-empty and equal length")

    arr = np.asarray(scores, dtype=np.float64)
    arr = np.where(np.isfinite(arr), arr, -1e18)
    k = max(1, int(round(float(top_frac) * n)))
    top_idx = np.argsort(-arr, kind="mergesort")[:k]
    top_labels = [class_labels[i] for i in top_idx]
    breakdown = {c: top_labels.count(c) for c in known_classes}
    fractions = {c: round(breakdown[c] / k, 4) for c in known_classes}
    dominant = max(breakdown, key=breakdown.get)
    return {
        "n_known_pool": n,
        "top_k": k,
        "top_frac": float(top_frac),
        "counts_by_known_class": breakdown,
        "fractions_by_known_class": fractions,
        "dominant_contaminant": dominant,
    }


def build_author_prompt(
    family_name: str,
    feature_descriptions: dict[str, str],
    known_summary_table: str,
    *,
    epoch_days: float = 2.0,
) -> tuple[str, str]:
    """Construct ``(system_prompt, user_prompt)`` for zero-label phenomenological synthesis."""
    system = (
        f"You are an astrophysicist writing a watch-list scoring function for an optical "
        f"transient survey at t = {epoch_days:g} days after first detection. "
        f"There are zero labelled examples of {family_name}. "
        f"Rank candidates so {family_name} appear in the top 2% while suppressing the six "
        f"common background classes (SN_Ia, SN_CC, SLSN, AGN, TDE, CV). "
        f"Write exactly one plain-Python function `def score(f):` using only built-ins and `math` "
        f"(no imports, no classes, no print, handle missing keys with `f.get(...)`), returning a finite float."
    )
    feat_lines = "\n".join(
        f"- {k}: {v}" for k, v in sorted(feature_descriptions.items())
    )
    user = (
        f"## Target class (zero training labels)\n{family_name}\n\n"
        f"## Available causal features (t <= {epoch_days:g} d)\n{feat_lines}\n\n"
        f"## Known-class background distributions\n{known_summary_table}\n\n"
        f"Return brief physical reasoning followed by one ```python block defining `score(f)`."
    )
    return system, user


def build_refiner_prompt(
    previous_code: str,
    contamination_audit: dict[str, Any],
    family_name: str,
) -> str:
    """Build the Critic/Refiner turn prompt from known-pool contamination feedback only."""
    counts = contamination_audit.get("counts_by_known_class") or {}
    dom = contamination_audit.get("dominant_contaminant")
    k = contamination_audit.get("top_k")
    return (
        f"Your previous `score(f)` for {family_name} was audited strictly on the known-class "
        f"background pool (zero rare labels inspected). In the top {k} background candidates, "
        f"contamination by known class was: {counts} (dominant contaminant: {dom}).\n\n"
        f"Revise `score(f)` using physical signatures and calibrated known-class probabilities "
        f"(if available) to suppress {dom} contamination without excluding true {family_name}. "
        f"Return one complete ```python block defining `score(f)`.\n\n"
        f"Previous function:\n```python\n{previous_code}\n```"
    )
