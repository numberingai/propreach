"""Appendix C diagnostic checks: calibration, equal rendering and round trip."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .events import decode_tokens
from .io import ResponseRecord


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Compute 1-based average ranks with tie handling in pure NumPy."""
    n = values.size
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_correlation(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
) -> float:
    """Compute Spearman rank correlation in pure NumPy.

    Args:
        x: First 1D numeric sequence.
        y: Second 1D numeric sequence of the same length.

    Returns:
        Spearman rank correlation in ``[-1, 1]``, or ``nan`` if fewer than 2
        items are given or either input is constant.
    """
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.ndim != 1 or ay.ndim != 1 or ax.size != ay.size:
        raise ValueError("x and y must be 1D sequences of the same length.")
    if ax.size < 2:
        return float("nan")
    rx = _average_ranks(ax)
    ry = _average_ranks(ay)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(rx, ry) / denom)


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of the Appendix C.2 calibration check.

    Attributes:
        teacher_forced_total: Sum of teacher-forced expected counts.
        sampled_total: Sum of realized sampled counts on the same responses.
        pooled_ratio: ``teacher_forced_total / sampled_total`` (dimensionless).
        ratio_passed: True if ``|pooled_ratio - 1| <= ratio_tolerance``.
        spearman: Optional Spearman rank correlation across token ids for a word list.
        spearman_passed: True if ``spearman >= min_spearman``, or ``None`` when
            per-token counts were not supplied.
        passed: True if every applicable criterion passed.
    """

    teacher_forced_total: float
    sampled_total: float
    pooled_ratio: float
    ratio_passed: bool
    spearman: float | None
    spearman_passed: bool | None
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "teacher_forced_total": self.teacher_forced_total,
            "sampled_total": self.sampled_total,
            "pooled_ratio": self.pooled_ratio,
            "ratio_passed": self.ratio_passed,
            "spearman": self.spearman,
            "spearman_passed": self.spearman_passed,
            "passed": self.passed,
        }


def calibration_check(
    teacher_forced: Sequence[float] | np.ndarray,
    sampled: Sequence[float] | np.ndarray,
    *,
    per_token_tf: Sequence[float] | np.ndarray | None = None,
    per_token_sampled: Sequence[float] | np.ndarray | None = None,
    ratio_tolerance: float = 0.1,
    min_spearman: float = 0.95,
) -> CalibrationResult:
    """Check that a model's teacher-forced count matches its sampled count.

    Implements Appendix C.2: the pooled ratio of teacher-forced count to sampled
    count must lie within ``ratio_tolerance`` (default 0.1, i.e., ``[0.9, 1.1]``)
    of 1.0, and when per-token counts for a word list are supplied, their
    Spearman rank correlation must be at least ``min_spearman`` (default 0.95).

    Args:
        teacher_forced: Per-response (or per-prompt) teacher-forced expected counts.
        sampled: Realized sampled counts on the same responses.
        per_token_tf: Optional per-token-id teacher-forced totals for a word list.
        per_token_sampled: Optional per-token-id sampled totals for the same list.
        ratio_tolerance: Maximum allowed deviation of ``pooled_ratio`` from 1.0.
        min_spearman: Minimum required Spearman correlation when per-token
            totals are provided.

    Returns:
        ``CalibrationResult`` summarizing the pooled ratio, optional Spearman
        correlation and pass/fail status.
    """
    tf_arr = np.asarray(teacher_forced, dtype=np.float64)
    sp_arr = np.asarray(sampled, dtype=np.float64)
    tf_total = float(tf_arr.sum())
    sp_total = float(sp_arr.sum())
    if sp_total == 0.0:
        pooled_ratio = 1.0 if tf_total == 0.0 else float("nan")
    else:
        pooled_ratio = tf_total / sp_total
    ratio_passed = bool(math.isfinite(pooled_ratio) and abs(pooled_ratio - 1.0) <= ratio_tolerance)

    spearman_val: float | None = None
    spearman_passed: bool | None = None
    if per_token_tf is not None or per_token_sampled is not None:
        if per_token_tf is None or per_token_sampled is None:
            raise ValueError("Provide both per_token_tf and per_token_sampled together.")
        spearman_val = spearman_correlation(per_token_tf, per_token_sampled)
        spearman_passed = bool(math.isfinite(spearman_val) and spearman_val >= min_spearman)

    passed = ratio_passed and (True if spearman_passed is None else spearman_passed)
    return CalibrationResult(
        teacher_forced_total=tf_total,
        sampled_total=sp_total,
        pooled_ratio=pooled_ratio,
        ratio_passed=ratio_passed,
        spearman=spearman_val,
        spearman_passed=spearman_passed,
        passed=passed,
    )


@dataclass(frozen=True)
class EqualRenderingResult:
    """Outcome of the Appendix C.1 equal-rendering check.

    Attributes:
        passed: True if rendered prompts match byte for byte under the mode's rule.
        bare: Whether the bare-rendering rule was applied.
        n_prompts: Number of distinct prompt ids checked.
        mismatched_prompt_ids: Sorted list of prompt ids that failed matching.
        details: Human-readable descriptions of any discrepancies.
    """

    passed: bool
    bare: bool
    n_prompts: int
    mismatched_prompt_ids: list[str]
    details: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "bare": self.bare,
            "n_prompts": self.n_prompts,
            "mismatched_prompt_ids": list(self.mismatched_prompt_ids),
            "details": list(self.details),
        }


def _extract_prompt_bytes(
    source: Sequence[ResponseRecord] | Mapping[str, str],
    label: str,
    details: list[str],
    bad_pids: set[str],
) -> dict[str, bytes]:
    if isinstance(source, Mapping):
        return {str(pid): str(text).encode("utf-8") for pid, text in source.items()}
    mapping: dict[str, bytes] = {}
    for rec in source:
        pid = str(rec.prompt_id)
        raw = rec.rendered_prompt.encode("utf-8")
        prev = mapping.get(pid)
        if prev is not None and prev != raw:
            bad_pids.add(pid)
            details.append(f"{label}: prompt {pid!r} has inconsistent rendered_prompt bytes")
        else:
            mapping[pid] = raw
    return mapping


def equal_rendering_check(
    b_on_b: Sequence[ResponseRecord] | Mapping[str, str],
    b_on_t: Sequence[ResponseRecord] | Mapping[str, str],
    t_on_b: Sequence[ResponseRecord] | Mapping[str, str],
    t_on_t: Sequence[ResponseRecord] | Mapping[str, str],
    *,
    bare: bool = False,
) -> EqualRenderingResult:
    """Check that rendered prompts match byte for byte across the four counts.

    Implements Appendix C.1: under a shared rendering (``bare=False``), the
    rendered prompts behind ``c_B(B)``, ``c_B(T)``, ``c_T(B)`` and ``c_T(T)``
    must match byte for byte for every prompt. Under the bare rendering
    (``bare=True``), the predecessor's two counts (``b_on_b`` and ``b_on_t``)
    must share the predecessor's rendered prompts byte for byte, and the
    successor's two counts (``t_on_b`` and ``t_on_t``) must share the
    successor's rendered prompts byte for byte.

    Args:
        b_on_b: Records or ``{prompt_id: rendered_prompt}`` for ``c_B(B)``.
        b_on_t: Records or ``{prompt_id: rendered_prompt}`` for ``c_B(T)``.
        t_on_b: Records or ``{prompt_id: rendered_prompt}`` for ``c_T(B)``.
        t_on_t: Records or ``{prompt_id: rendered_prompt}`` for ``c_T(T)``.
        bare: If True, apply the bare-rendering rule (per-model equality).

    Returns:
        ``EqualRenderingResult`` indicating pass/fail and any mismatched prompt ids.
    """
    details: list[str] = []
    bad_pids: set[str] = set()
    maps = {
        "b_on_b": _extract_prompt_bytes(b_on_b, "b_on_b", details, bad_pids),
        "b_on_t": _extract_prompt_bytes(b_on_t, "b_on_t", details, bad_pids),
        "t_on_b": _extract_prompt_bytes(t_on_b, "t_on_b", details, bad_pids),
        "t_on_t": _extract_prompt_bytes(t_on_t, "t_on_t", details, bad_pids),
    }

    all_pids = sorted(set().union(*(m.keys() for m in maps.values())))
    for pid in all_pids:
        missing = [name for name, m in maps.items() if pid not in m]
        if missing:
            bad_pids.add(pid)
            details.append(f"prompt {pid!r} missing from {', '.join(missing)}")
            continue
        if bare:
            if maps["b_on_b"][pid] != maps["b_on_t"][pid]:
                bad_pids.add(pid)
                details.append(
                    f"prompt {pid!r}: predecessor rendered prompts differ between b_on_b and b_on_t"
                )
            if maps["t_on_b"][pid] != maps["t_on_t"][pid]:
                bad_pids.add(pid)
                details.append(
                    f"prompt {pid!r}: successor rendered prompts differ between t_on_b and t_on_t"
                )
        else:
            ref = maps["b_on_b"][pid]
            for name in ("b_on_t", "t_on_b", "t_on_t"):
                if maps[name][pid] != ref:
                    bad_pids.add(pid)
                    details.append(
                        f"prompt {pid!r}: rendered prompt in {name} differs from b_on_b"
                    )

    return EqualRenderingResult(
        passed=len(bad_pids) == 0,
        bare=bare,
        n_prompts=len(all_pids),
        mismatched_prompt_ids=sorted(bad_pids),
        details=details,
    )


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    if not text:
        return []
    try:
        out = tokenizer(text, add_special_tokens=False)
        ids = out["input_ids"] if isinstance(out, Mapping) else out
        return [int(i) for i in ids]
    except TypeError:
        return [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]


def _collect_stop_ids(
    explicit: Sequence[int] | None,
    record_stop_ids: Sequence[int] | None,
    tokenizer: Any,
) -> set[int]:
    stops: set[int] = set()
    if explicit is not None:
        stops.update(int(i) for i in explicit)
    if record_stop_ids is not None:
        stops.update(int(i) for i in record_stop_ids)
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        stops.add(int(eos))
    elif isinstance(eos, Sequence) and not isinstance(eos, (str, bytes)):
        stops.update(int(i) for i in eos)
    return stops


@dataclass(frozen=True)
class RoundTripResult:
    """Outcome of the Appendix C.1 decode/re-encode round-trip check.

    Attributes:
        n_total: Total number of responses inspected.
        n_exact_match: Responses whose re-encoded ids equal the stored ids.
        n_mismatch: Total responses whose re-encoded ids differ from stored ids.
        n_trailing_stop_mismatch: Mismatches attributable solely to a trailing
            stop token id (counted separately, as in Appendix C.1).
        n_other_mismatch: Mismatches not explained by a trailing stop token id.
        mismatched_indices: Indices of all mismatched responses.
        trailing_stop_indices: Indices of trailing-stop-id mismatched responses.
    """

    n_total: int
    n_exact_match: int
    n_mismatch: int
    n_trailing_stop_mismatch: int
    n_other_mismatch: int
    mismatched_indices: list[int]
    trailing_stop_indices: list[int]

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "n_total": self.n_total,
            "n_exact_match": self.n_exact_match,
            "n_mismatch": self.n_mismatch,
            "n_trailing_stop_mismatch": self.n_trailing_stop_mismatch,
            "n_other_mismatch": self.n_other_mismatch,
            "mismatched_indices": list(self.mismatched_indices),
            "trailing_stop_indices": list(self.trailing_stop_indices),
        }


def round_trip_check(
    records: Sequence[ResponseRecord],
    tokenizer: Any,
    *,
    stop_ids: Sequence[int] | None = None,
) -> RoundTripResult:
    """Re-encode each stored response's text and compare with its stored token ids.

    Implements Appendix C.1's round-trip diagnostic. Counts responses whose
    re-encoded ids differ from the stored sampled ``token_ids``, reporting the
    trailing-stop-id case separately (when the response ends in a stop id and
    removing that trailing stop id reconciles the round trip).

    Args:
        records: Stored response records.
        tokenizer: Tokenizer belonging to the model that generated the responses.
        stop_ids: Optional stop token ids to recognize in addition to each
            record's ``stop_ids`` and ``tokenizer.eos_token_id``.

    Returns:
        ``RoundTripResult`` with exact-match, trailing-stop and other mismatch counts.
    """
    n_exact = 0
    mismatched: list[int] = []
    trailing_stop: list[int] = []

    for idx, rec in enumerate(records):
        stored = [int(i) for i in rec.token_ids]
        text = rec.text if rec.text is not None else decode_tokens(tokenizer, stored)
        reencoded = _encode_no_special(tokenizer, text)
        if reencoded == stored:
            n_exact += 1
            continue

        mismatched.append(idx)
        rec_stops = _collect_stop_ids(stop_ids, rec.stop_ids, tokenizer)
        if stored and stored[-1] in rec_stops:
            body = stored[:-1]
            if reencoded == body:
                trailing_stop.append(idx)
            else:
                body_reencoded = _encode_no_special(tokenizer, decode_tokens(tokenizer, body))
                if body_reencoded == body:
                    trailing_stop.append(idx)

    n_total = len(records)
    n_mismatch = len(mismatched)
    n_trailing = len(trailing_stop)
    return RoundTripResult(
        n_total=n_total,
        n_exact_match=n_exact,
        n_mismatch=n_mismatch,
        n_trailing_stop_mismatch=n_trailing,
        n_other_mismatch=n_mismatch - n_trailing,
        mismatched_indices=mismatched,
        trailing_stop_indices=trailing_stop,
    )
