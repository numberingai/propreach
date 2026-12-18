"""Decompose post-training behavioral change into propensity and reach."""

from .checks import (
    CalibrationResult,
    EqualRenderingResult,
    RoundTripResult,
    calibration_check,
    equal_rendering_check,
    round_trip_check,
    spearman_correlation,
)
from .events import (
    Event,
    FirstOccurrence,
    JudgeEvent,
    RegexEvent,
    StringEvent,
    TokenSetEvent,
    Where,
)
from .generate import generate_responses
from .io import ResponseRecord, read_responses_jsonl, write_responses_jsonl
from .policy import PolicyConfig, apply_decoding_transform, truncated_support
from .scoring import ScoredResponse, aggregate_by_prompt, run_split, score_responses
from .split import (
    DEFAULT_N_DRAWS,
    DEFAULT_SEED,
    DEFAULT_STREAM,
    Estimate,
    SplitResult,
    classify_carrier,
    compute_split,
    draw_multiplicity_matrix,
)

__all__ = [
    "CalibrationResult",
    "DEFAULT_N_DRAWS",
    "DEFAULT_SEED",
    "DEFAULT_STREAM",
    "EqualRenderingResult",
    "Estimate",
    "Event",
    "FirstOccurrence",
    "JudgeEvent",
    "PolicyConfig",
    "RegexEvent",
    "ResponseRecord",
    "RoundTripResult",
    "ScoredResponse",
    "SplitResult",
    "StringEvent",
    "TokenSetEvent",
    "Where",
    "aggregate_by_prompt",
    "apply_decoding_transform",
    "calibration_check",
    "classify_carrier",
    "compute_split",
    "draw_multiplicity_matrix",
    "equal_rendering_check",
    "generate_responses",
    "read_responses_jsonl",
    "round_trip_check",
    "run_split",
    "score_responses",
    "spearman_correlation",
    "truncated_support",
    "write_responses_jsonl",
]
