"""LUSTRE model agent: open-model light-curve serialization, 4-axis physics validator, and calibrated triage."""
from ..core.registry import ModelAgent
from .tools import TOOLS, lustre_analyze_inline_photometry
from .triage import LustreReport, READING_GUIDE, SYSTEM, mock_triage
from .validator import PhysicsResponseValidator, PhysicsValidationResult, parse_predicted_class
from .calibration import ShrinkageDisguiseDetector, StandardizedMaxMondrianCalibrator
from .open_lc_eval import ask_and_validate_open_model, prompt_leak_scan, serialize_blind_lightcurve, summarize_causal_prefix

AGENT = ModelAgent(
    name="lustre",
    description=(
        "open-model photometric transient evaluator and pitfall-verified triage agent: "
        "leak-free causal light-curve serialization, 4-axis Physics Response Validator (PRV), "
        "Standardized Max-Mondrian conformal sets, and latent-logit disguise scoring."
    ),
    tools=TOOLS,
    triage=mock_triage,
    system_prompt=SYSTEM,
    reading_guide=READING_GUIDE,
    report_cls=LustreReport,
    mcp_extra=[lustre_analyze_inline_photometry],
).register()

__all__ = [
    "AGENT",
    "LustreReport",
    "PhysicsResponseValidator",
    "PhysicsValidationResult",
    "StandardizedMaxMondrianCalibrator",
    "ShrinkageDisguiseDetector",
    "ask_and_validate_open_model",
    "parse_predicted_class",
    "serialize_blind_lightcurve",
    "summarize_causal_prefix",
]
