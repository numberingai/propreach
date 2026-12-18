"""Decoding transform mapping next-token logits to the sampling policy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

DEFAULT_NUCLEUS_TOPK = 1024


@dataclass(frozen=True)
class PolicyConfig:
    """Decoding settings defining the next-token policy pi_M(. | h).

    Attributes:
        temperature: Positive temperature divisor for sampling. Setting
            ``temperature=0.0`` selects greedy decoding.
        top_p: Nucleus probability threshold in ``(0, 1]``. Ignored when greedy.
        greedy: If True, place probability 1 on the highest-logit token.
    """

    temperature: float = 0.7
    top_p: float = 0.95
    greedy: bool = False

    def __post_init__(self) -> None:
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be non-negative, got {self.temperature}")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must lie in (0, 1], got {self.top_p}")

    @property
    def is_greedy(self) -> bool:
        """Whether the policy is greedy (point mass on the argmax token)."""
        return self.greedy or self.temperature == 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize decoding settings to a JSON-compatible dictionary."""
        return {
            "temperature": float(self.temperature),
            "top_p": float(self.top_p),
            "greedy": bool(self.is_greedy),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PolicyConfig":
        """Deserialize decoding settings from a dictionary."""
        return cls(
            temperature=float(data.get("temperature", 0.7)),
            top_p=float(data.get("top_p", 0.95)),
            greedy=bool(data.get("greedy", False)),
        )


def apply_decoding_transform(
    logits: torch.Tensor,
    temperature: float = 0.7,
    top_p: float = 0.95,
    *,
    greedy: bool = False,
    topk: int = DEFAULT_NUCLEUS_TOPK,
) -> torch.Tensor:
    """Transform next-token logits into the renormalized truncated distribution.

    Applies temperature scaling, nucleus (top-p) truncation by probability value
    (keeping all tokens tied at the boundary threshold), and renormalization.
    Under greedy decoding (``greedy=True`` or ``temperature == 0``), returns a
    point mass on the most likely token (``argmax``).

    Args:
        logits: Unnormalized next-token logits of shape ``(..., vocab_size)``.
        temperature: Sampling temperature divisor. ``0.0`` selects greedy decoding.
        top_p: Nucleus mass threshold in ``(0, 1]``.
        greedy: Force greedy decoding regardless of ``temperature``.
        topk: Fast-path prefix size for nucleus threshold lookup; rows whose
            top-``topk`` mass is below ``top_p`` fall back to a full sort.

    Returns:
        Probability tensor of shape ``(..., vocab_size)`` summing to 1 along the
        last dimension (float64 if ``logits`` is float64, else float32).
    """
    if logits.ndim < 1:
        raise ValueError(f"logits must have at least 1 dimension, got shape {tuple(logits.shape)}")
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature}")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must lie in (0, 1], got {top_p}")

    out_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
    orig_shape = logits.shape
    vocab_size = orig_shape[-1]
    flat = logits.reshape(-1, vocab_size).to(out_dtype)

    if greedy or temperature == 0.0:
        probs = torch.zeros_like(flat)
        if flat.shape[0] > 0:
            argmax_ids = torch.argmax(flat, dim=-1, keepdim=True)
            probs.scatter_(-1, argmax_ids, 1.0)
        return probs.reshape(orig_shape)

    scaled = flat / float(temperature)
    probs = torch.softmax(scaled, dim=-1)

    if top_p >= 1.0 or flat.shape[0] == 0:
        return probs.reshape(orig_shape)

    k = min(int(topk), vocab_size)
    vals, _ = torch.topk(probs, k, dim=-1)
    cum_incl = vals.cumsum(dim=-1)
    # Keep every token whose strictly preceding cumulative mass is below top_p,
    # so the first token that reaches or crosses top_p is included.
    keep = (cum_incl - vals) < float(top_p)
    last = keep.sum(dim=-1).clamp_min(1) - 1
    thr = vals.gather(-1, last.unsqueeze(-1)).squeeze(-1)

    underflow = cum_incl[:, -1] < float(top_p)
    if bool(underflow.any().item()):
        idx = torch.nonzero(underflow, as_tuple=True)[0]
        full, _ = torch.sort(probs.index_select(0, idx), dim=-1, descending=True)
        f_keep = (full.cumsum(dim=-1) - full) < float(top_p)
        f_last = f_keep.sum(dim=-1).clamp_min(1) - 1
        thr = thr.clone()
        thr[idx] = full.gather(-1, f_last.unsqueeze(-1)).squeeze(-1)

    # Compare by value rather than rank so tokens tied at the threshold are all kept.
    kept = probs >= thr.unsqueeze(-1)
    masked_logits = scaled.masked_fill(~kept, float("-inf"))
    adjusted = torch.softmax(masked_logits, dim=-1)
    return adjusted.reshape(orig_shape)


def truncated_support(probs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the non-zero support of a 1D next-token probability vector.

    Args:
        probs: 1D probability tensor of shape ``(vocab_size,)``.

    Returns:
        Tuple ``(candidate_ids, candidate_probs)`` containing the token indices
        with strictly positive probability and their corresponding probabilities.
    """
    if probs.ndim != 1:
        raise ValueError(f"Expected 1D probability vector, got shape {tuple(probs.shape)}")
    candidate_ids = torch.nonzero(probs > 0, as_tuple=True)[0]
    candidate_probs = probs.index_select(0, candidate_ids)
    return candidate_ids, candidate_probs
