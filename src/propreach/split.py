"""Exact propensity-reach split, prompt-clustered bootstrap and carrier rule."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

DEFAULT_SEED = 20270118
DEFAULT_N_DRAWS = 2000
DEFAULT_STREAM = 0


def draw_multiplicity_matrix(
    n_prompts: int,
    n_draws: int = DEFAULT_N_DRAWS,
    seed: int = DEFAULT_SEED,
    stream: int = DEFAULT_STREAM,
) -> np.ndarray:
    """Draw a prompt-clustered bootstrap multiplicity matrix.

    Each row draws ``n_prompts`` prompt indices uniformly with replacement and
    counts each prompt's multiplicity, matching the supplement's ``ucore.counts``.

    Args:
        n_prompts: Number of prompts in the evaluation set.
        n_draws: Number of bootstrap replicates.
        seed: Primary random seed.
        stream: Secondary stream identifier combined with ``seed``.

    Returns:
        Integer array of shape ``(n_draws, n_prompts)`` whose rows each sum to
        ``n_prompts``.
    """
    if n_prompts <= 0:
        raise ValueError(f"n_prompts must be positive, got {n_prompts}")
    if n_draws <= 0:
        raise ValueError(f"n_draws must be positive, got {n_draws}")
    rng = np.random.default_rng([int(seed), int(stream)])
    idx = rng.integers(0, n_prompts, size=(n_draws, n_prompts))
    out = np.zeros((n_draws, n_prompts), dtype=np.int32)
    rows = np.repeat(np.arange(n_draws), n_prompts)
    np.add.at(out, (rows, idx.ravel()), 1)
    return out


@dataclass(frozen=True)
class Estimate:
    """Point estimate and 95% central bootstrap interval for one scalar quantity.

    Attributes:
        point: Point estimate (occurrences per response for counts/deltas, or
            dimensionless for shares and ratios). ``None`` when undefined.
        ci_low: Lower bound (2.5th percentile) of the 95% bootstrap interval.
        ci_high: Upper bound (97.5th percentile) of the 95% bootstrap interval.
        excludes_zero: True if the 95% interval lies strictly above or strictly
            below zero. ``None`` when undefined.
        direction: ``+1`` if ``ci_low > 0``, ``-1`` if ``ci_high < 0``, and
            ``None`` when the interval includes zero or the quantity is undefined.
    """

    point: float | None
    ci_low: float | None
    ci_high: float | None
    excludes_zero: bool | None
    direction: int | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "point": self.point,
            "ci": [self.ci_low, self.ci_high]
            if (self.ci_low is not None and self.ci_high is not None)
            else None,
            "excludes_zero": self.excludes_zero,
            "direction": self.direction,
        }


def _summarize(point: float, draws: np.ndarray) -> Estimate:
    finite = draws[np.isfinite(draws)]
    if finite.size == 0 or not math.isfinite(point):
        return Estimate(None, None, None, None, None)
    lo = float(np.percentile(finite, 2.5))
    hi = float(np.percentile(finite, 97.5))
    excludes = bool(lo > 0.0 or hi < 0.0)
    direction: int | None = None
    if lo > 0.0:
        direction = 1
    elif hi < 0.0:
        direction = -1
    return Estimate(
        point=float(point),
        ci_low=lo,
        ci_high=hi,
        excludes_zero=excludes,
        direction=direction,
    )


def _ratio_draws(
    num: np.ndarray,
    den: np.ndarray,
    mult: np.ndarray,
) -> tuple[float, np.ndarray]:
    den_sum = float(den.sum())
    pt = float(num.sum()) / den_sum if den_sum != 0.0 else float("nan")
    num_b = mult @ num
    den_b = mult @ den
    with np.errstate(divide="ignore", invalid="ignore"):
        dr = np.where(den_b == 0.0, np.nan, num_b / np.where(den_b == 0.0, 1.0, den_b))
    return pt, dr


def _div_draws(
    num_pt: float,
    num_dr: np.ndarray,
    den_pt: float,
    den_dr: np.ndarray,
) -> tuple[float, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        pt = num_pt / den_pt if den_pt != 0.0 else float("nan")
        dr = np.where(den_dr == 0.0, np.nan, num_dr / np.where(den_dr == 0.0, 1.0, den_dr))
    return float(pt), dr


def classify_carrier(
    share_estimate: Estimate,
    delta_gen_excludes_zero: bool,
) -> str | None:
    """Assign a carrier label by the paper's carrier rule.

    A change is ``"propensity-carried"`` if the share's 95% interval lies
    strictly above ``0.5``, ``"reach-carried"`` if it lies strictly below
    ``0.5``, and ``"mixed"`` otherwise. When the counted change's 95% interval
    includes zero, no label is assigned (returns ``None``).

    Args:
        share_estimate: Bootstrap summary of ``p`` or ``p^B``.
        delta_gen_excludes_zero: Whether ``delta_gen``'s 95% interval excludes 0.

    Returns:
        Carrier label string or ``None``.
    """
    if not delta_gen_excludes_zero:
        return None
    if share_estimate.ci_low is None or share_estimate.ci_high is None:
        return None
    if share_estimate.ci_low > 0.5:
        return "propensity-carried"
    if share_estimate.ci_high < 0.5:
        return "reach-carried"
    return "mixed"


@dataclass(frozen=True)
class SplitResult:
    """Full propensity-reach decomposition and bootstrap intervals per response.

    All count and delta quantities are in expected occurrences per response;
    ``p``, ``p_b`` and ``rho`` are dimensionless ratios.
    """

    c_b_b: Estimate
    c_b_t: Estimate
    c_t_b: Estimate
    c_t_t: Estimate
    delta_gen: Estimate
    delta_prop: Estimate
    delta_reach: Estimate
    delta_prop_b: Estimate
    delta_reach_b: Estimate
    p: Estimate
    p_b: Estimate
    rho: Estimate
    carrier_label: str | None
    carrier_label_b: str | None
    is_reversal: bool
    is_reversal_b: bool
    n_prompts: int
    n_draws: int
    replicates: dict[str, np.ndarray] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize all reported quantities (excluding raw replicates) to JSON."""
        return {
            "n_prompts": self.n_prompts,
            "n_draws": self.n_draws,
            "counts_per_response": {
                "c_B(B)": self.c_b_b.to_dict(),
                "c_B(T)": self.c_b_t.to_dict(),
                "c_T(B)": self.c_t_b.to_dict(),
                "c_T(T)": self.c_t_t.to_dict(),
            },
            "delta_gen": self.delta_gen.to_dict(),
            "successor_reference": {
                "delta_prop": self.delta_prop.to_dict(),
                "delta_reach": self.delta_reach.to_dict(),
                "p": self.p.to_dict(),
                "carrier_label": self.carrier_label,
                "reversal": self.is_reversal,
            },
            "predecessor_reference": {
                "delta_prop_B": self.delta_prop_b.to_dict(),
                "delta_reach_B": self.delta_reach_b.to_dict(),
                "p_B": self.p_b.to_dict(),
                "carrier_label_B": self.carrier_label_b,
                "reversal_B": self.is_reversal_b,
            },
            "rho": self.rho.to_dict(),
        }

    def format_table(self, decimals: int = 3) -> str:
        """Format the split as a plain-text table."""
        fmt = f".{decimals}f"

        def _fmt_est(est: Estimate) -> str:
            if est.point is None or est.ci_low is None or est.ci_high is None:
                return "-"
            return f"{est.point:{fmt}} [{est.ci_low:{fmt}}, {est.ci_high:{fmt}}]"

        def _fmt_dir(est: Estimate) -> str:
            if est.direction == 1:
                return "+"
            if est.direction == -1:
                return "-"
            return "unresolved"

        rows = [
            ("c_B(B)", _fmt_est(self.c_b_b), ""),
            ("c_B(T)", _fmt_est(self.c_b_t), ""),
            ("c_T(B)", _fmt_est(self.c_t_b), ""),
            ("c_T(T)", _fmt_est(self.c_t_t), ""),
            ("delta_gen", _fmt_est(self.delta_gen), _fmt_dir(self.delta_gen)),
            ("delta_prop", _fmt_est(self.delta_prop), _fmt_dir(self.delta_prop)),
            ("delta_reach", _fmt_est(self.delta_reach), _fmt_dir(self.delta_reach)),
            ("delta_prop^B", _fmt_est(self.delta_prop_b), _fmt_dir(self.delta_prop_b)),
            ("delta_reach^B", _fmt_est(self.delta_reach_b), _fmt_dir(self.delta_reach_b)),
            ("p", _fmt_est(self.p), self.carrier_label or "none"),
            ("p^B", _fmt_est(self.p_b), self.carrier_label_b or "none"),
            ("rho", _fmt_est(self.rho), ""),
        ]
        w_name = max(len(r[0]) for r in rows)
        w_val = max(len(r[1]) for r in rows)
        header = f"{'Quantity':<{w_name}}  {'Estimate [95% CI]':<{w_val}}  Note"
        sep = "-" * len(header)
        lines = [header, sep]
        for name, val, note in rows:
            lines.append(f"{name:<{w_name}}  {val:<{w_val}}  {note}".rstrip())
        return "\n".join(lines)


def compute_split(
    c_b_b: Sequence[float] | np.ndarray,
    c_b_t: Sequence[float] | np.ndarray,
    c_t_b: Sequence[float] | np.ndarray,
    c_t_t: Sequence[float] | np.ndarray,
    *,
    responses_per_prompt_b: Sequence[float] | np.ndarray | None = None,
    responses_per_prompt_t: Sequence[float] | np.ndarray | None = None,
    n_draws: int = DEFAULT_N_DRAWS,
    seed: int = DEFAULT_SEED,
    stream: int = DEFAULT_STREAM,
    return_replicates: bool = False,
) -> SplitResult:
    """Compute the propensity-reach split and 95% prompt-clustered bootstrap intervals.

    When ``responses_per_prompt_b`` and ``responses_per_prompt_t`` are omitted,
    each input array is treated as one count per prompt (equivalently one
    response per prompt). When response counts per prompt are provided, each
    input array must hold per-prompt count totals summed across that prompt's
    responses, and per-response means are formed as ratio estimators on the
    shared bootstrap multiplicity matrix (Appendix C.3).

    Args:
        c_b_b: Per-prompt counts for predecessor B on B's responses.
        c_b_t: Per-prompt counts for predecessor B on T's responses.
        c_t_b: Per-prompt counts for successor T on B's responses.
        c_t_t: Per-prompt counts for successor T on T's responses.
        responses_per_prompt_b: Optional response count per prompt for B's responses.
        responses_per_prompt_t: Optional response count per prompt for T's responses.
        n_draws: Number of prompt-clustered bootstrap replicates (default 2,000).
        seed: Bootstrap RNG seed (default 20270118).
        stream: Bootstrap RNG stream identifier (default 0).
        return_replicates: If True, attach the raw bootstrap arrays to the result.

    Returns:
        ``SplitResult`` containing per-response estimates, 95% central bootstrap
        intervals, directions (only where intervals exclude zero) and carrier labels.
    """
    bb = np.asarray(c_b_b, dtype=np.float64)
    bt = np.asarray(c_b_t, dtype=np.float64)
    tb = np.asarray(c_t_b, dtype=np.float64)
    tt = np.asarray(c_t_t, dtype=np.float64)

    if not (bb.ndim == bt.ndim == tb.ndim == tt.ndim == 1):
        raise ValueError("All four per-prompt count arrays must be 1D.")
    n_prompts = int(bb.shape[0])
    if not (bt.shape[0] == tb.shape[0] == tt.shape[0] == n_prompts):
        raise ValueError("All four per-prompt count arrays must have the same length.")
    if n_prompts == 0:
        raise ValueError("At least one prompt is required.")

    den_b = (
        np.ones(n_prompts, dtype=np.float64)
        if responses_per_prompt_b is None
        else np.asarray(responses_per_prompt_b, dtype=np.float64)
    )
    den_t = (
        np.ones(n_prompts, dtype=np.float64)
        if responses_per_prompt_t is None
        else np.asarray(responses_per_prompt_t, dtype=np.float64)
    )
    if den_b.shape != (n_prompts,) or den_t.shape != (n_prompts,):
        raise ValueError("Response count arrays must be 1D with length n_prompts.")

    mult = draw_multiplicity_matrix(n_prompts, n_draws=n_draws, seed=seed, stream=stream).astype(
        np.float64
    )

    bb_pt, bb_dr = _ratio_draws(bb, den_b, mult)
    bt_pt, bt_dr = _ratio_draws(bt, den_t, mult)
    tb_pt, tb_dr = _ratio_draws(tb, den_b, mult)
    tt_pt, tt_dr = _ratio_draws(tt, den_t, mult)

    d_gen_pt, d_gen_dr = tt_pt - bb_pt, tt_dr - bb_dr
    d_prop_pt, d_prop_dr = tt_pt - bt_pt, tt_dr - bt_dr
    d_reach_pt, d_reach_dr = bt_pt - bb_pt, bt_dr - bb_dr
    d_prop_b_pt, d_prop_b_dr = tb_pt - bb_pt, tb_dr - bb_dr
    d_reach_b_pt, d_reach_b_dr = tt_pt - tb_pt, tt_dr - tb_dr

    rho_pt, rho_dr = _div_draws(bt_pt, bt_dr, tt_pt, tt_dr)

    est_bb = _summarize(bb_pt, bb_dr)
    est_bt = _summarize(bt_pt, bt_dr)
    est_tb = _summarize(tb_pt, tb_dr)
    est_tt = _summarize(tt_pt, tt_dr)
    est_gen = _summarize(d_gen_pt, d_gen_dr)
    est_prop = _summarize(d_prop_pt, d_prop_dr)
    est_reach = _summarize(d_reach_pt, d_reach_dr)
    est_prop_b = _summarize(d_prop_b_pt, d_prop_b_dr)
    est_reach_b = _summarize(d_reach_b_pt, d_reach_b_dr)
    est_rho = _summarize(rho_pt, rho_dr)

    gen_resolved = bool(est_gen.excludes_zero)
    if gen_resolved:
        p_pt, p_dr = _div_draws(d_prop_pt, d_prop_dr, d_gen_pt, d_gen_dr)
        p_b_pt, p_b_dr = _div_draws(d_prop_b_pt, d_prop_b_dr, d_gen_pt, d_gen_dr)
        est_p = _summarize(p_pt, p_dr)
        est_p_b = _summarize(p_b_pt, p_b_dr)
    else:
        p_dr = np.full(n_draws, np.nan, dtype=np.float64)
        p_b_dr = np.full(n_draws, np.nan, dtype=np.float64)
        est_p = Estimate(None, None, None, None, None)
        est_p_b = Estimate(None, None, None, None, None)

    label_succ = classify_carrier(est_p, gen_resolved)
    label_pred = classify_carrier(est_p_b, gen_resolved)

    is_rev = bool(est_gen.direction == 1 and est_prop.direction == -1)
    is_rev_b = bool(est_gen.direction == 1 and est_prop_b.direction == -1)

    replicates = None
    if return_replicates:
        replicates = {
            "c_b_b": bb_dr,
            "c_b_t": bt_dr,
            "c_t_b": tb_dr,
            "c_t_t": tt_dr,
            "delta_gen": d_gen_dr,
            "delta_prop": d_prop_dr,
            "delta_reach": d_reach_dr,
            "delta_prop_b": d_prop_b_dr,
            "delta_reach_b": d_reach_b_dr,
            "p": p_dr,
            "p_b": p_b_dr,
            "rho": rho_dr,
        }

    return SplitResult(
        c_b_b=est_bb,
        c_b_t=est_bt,
        c_t_b=est_tb,
        c_t_t=est_tt,
        delta_gen=est_gen,
        delta_prop=est_prop,
        delta_reach=est_reach,
        delta_prop_b=est_prop_b,
        delta_reach_b=est_reach_b,
        p=est_p,
        p_b=est_p_b,
        rho=est_rho,
        carrier_label=label_succ,
        carrier_label_b=label_pred,
        is_reversal=is_rev,
        is_reversal_b=is_rev_b,
        n_prompts=n_prompts,
        n_draws=n_draws,
        replicates=replicates,
    )
