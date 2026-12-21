"""Zero-label phenomenological discovery layer for AppleCiDEr Agents.

Pairs numerical broker representations and known-class probabilities with
AST-sandboxed phenomenological scoring functions written for named rare
astrophysical classes under strict temporal causality.
"""

from .combiner import (
    combine_ml_and_agent_ranks,
    empirical_percentile_rank,
    rank_average_programs,
)
from .intranight import (
    INTRANIGHT_FEATURE_KEYS,
    extract_intranight_features,
    verify_causal_invariance,
)
from .refiner import (
    KNOWN_CLASSES,
    audit_known_pool_contamination,
    build_author_prompt,
    build_refiner_prompt,
    summarize_known_class_distributions,
)
from .sandbox import (
    compile_scoring_program,
    extract_python_code,
    run_scoring_program,
)

__all__ = [
    "INTRANIGHT_FEATURE_KEYS",
    "KNOWN_CLASSES",
    "audit_known_pool_contamination",
    "build_author_prompt",
    "build_refiner_prompt",
    "combine_ml_and_agent_ranks",
    "compile_scoring_program",
    "empirical_percentile_rank",
    "extract_intranight_features",
    "extract_python_code",
    "rank_average_programs",
    "run_scoring_program",
    "summarize_known_class_distributions",
    "verify_causal_invariance",
]
