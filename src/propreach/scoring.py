"""Teacher-forced scoring of stored token ids with Hugging Face transformers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .checks import equal_rendering_check
from .events import Event, FirstOccurrence, TokenSetEvent, Where
from .io import ResponseRecord
from .policy import PolicyConfig, apply_decoding_transform, truncated_support
from .split import (
    DEFAULT_N_DRAWS,
    DEFAULT_SEED,
    DEFAULT_STREAM,
    SplitResult,
    compute_split,
)


@dataclass(frozen=True)
class ScoredResponse:
    """Teacher-forced and sampled event counts for one stored response.

    Attributes:
        prompt_id: Identifier of the prompt.
        response_index: Zero-based response index for this prompt.
        expected_count: Teacher-forced expected count ``sum_t w(h_t) pi_M(E | h_t)``
            in occurrences over the scored positions.
        sampled_count: Realized sampled count ``sum_t w(h_t) 1[a_t in E(h_t)]``
            in occurrences over the same scored positions.
        n_scored_positions: Number of response positions included after stop-id
            and window truncation.
    """

    prompt_id: str
    response_index: int
    expected_count: float
    sampled_count: float
    n_scored_positions: int


def _resolve_device(model: Any, device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return torch.device("cpu")


def _resolve_pad_id(tokenizer: Any) -> int:
    for attr in ("pad_token_id", "eos_token_id", "bos_token_id"):
        val = getattr(tokenizer, attr, None)
        if isinstance(val, int):
            return int(val)
        if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and val:
            return int(val[0])
    return 0


def _encode_prompt(tokenizer: Any, rendered_prompt: str) -> list[int]:
    try:
        out = tokenizer(rendered_prompt, add_special_tokens=False)
        ids = out["input_ids"] if isinstance(out, Mapping) else out
        return [int(i) for i in ids]
    except TypeError:
        return [int(i) for i in tokenizer.encode(rendered_prompt, add_special_tokens=False)]


def _truncate_response_ids(
    token_ids: Sequence[int],
    stop_ids: set[int],
    window: int | None,
) -> list[int]:
    """Keep response ids up to and including the first stop id, capped at ``window``."""
    ids = [int(i) for i in token_ids]
    if stop_ids:
        for t, tid in enumerate(ids):
            if tid in stop_ids:
                ids = ids[: t + 1]
                break
    if window is not None:
        if window < 0:
            raise ValueError(f"window must be non-negative, got {window}")
        ids = ids[:window]
    return ids


def _unwrap_token_set(event: Event) -> frozenset[int] | None:
    """Return the underlying token set when ``event`` is a ``TokenSetEvent``
    optionally wrapped only in ``FirstOccurrence`` and/or ``Where``."""
    cur: Event = event
    while isinstance(cur, (FirstOccurrence, Where)):
        cur = cur.event
    if isinstance(cur, TokenSetEvent):
        return cur.token_ids
    return None


def score_responses(
    model: Any,
    tokenizer: Any,
    records: Sequence[ResponseRecord],
    event: Event,
    policy: PolicyConfig | None = None,
    *,
    window: int | None = None,
    stop_ids: Sequence[int] | None = None,
    batch_size: int = 8,
    device: str | torch.device | None = None,
) -> list[ScoredResponse]:
    """Teacher-force a model on stored responses and compute expected event counts.

    Reads each record's stored ``token_ids`` directly and never re-encodes
    response text. At every scored position ``t``, computes the model's
    next-token distribution under ``policy`` (or the record's decoding settings
    if ``policy`` is ``None``) and sums ``w(h_t) * pi_M(E | h_t)`` in float64.

    Args:
        model: Causal language model in eval mode (e.g., Hugging Face
            ``AutoModelForCausalLM``).
        tokenizer: Tokenizer used to encode ``rendered_prompt`` (when
            ``prompt_token_ids`` is absent) and to decode prefixes for
            text-based events.
        records: Stored response records to score.
        event: Behavioral event to measure.
        policy: Decoding policy override. If ``None``, each record's stored
            decoding settings are used.
        window: Optional scoring window (maximum number of leading response
            positions to score).
        stop_ids: Optional stop token ids; positions strictly after the first
            stop id in a response are not scored. If ``None``, each record's
            stored ``stop_ids`` (if any) are respected.
        batch_size: Number of responses per forward pass.
        device: Target compute device; defaults to the model's parameter device.

    Returns:
        List of ``ScoredResponse`` objects aligned with ``records``, with
        expected and sampled counts in occurrences per response.
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if not records:
        return []

    target_device = _resolve_device(model, device)
    pad_id = _resolve_pad_id(tokenizer)
    explicit_stops = {int(i) for i in stop_ids} if stop_ids is not None else None

    prompt_cache: dict[str, list[int]] = {}
    prepared: list[tuple[list[int], list[int], PolicyConfig]] = []
    for rec in records:
        if rec.prompt_token_ids is not None:
            p_ids = [int(i) for i in rec.prompt_token_ids]
        else:
            cached = prompt_cache.get(rec.rendered_prompt)
            if cached is None:
                cached = _encode_prompt(tokenizer, rec.rendered_prompt)
                prompt_cache[rec.rendered_prompt] = cached
            p_ids = cached
        if not p_ids:
            raise ValueError(
                f"Prompt {rec.prompt_id!r} encoded to zero tokens; "
                "at least one prompt token is required for teacher forcing."
            )
        rec_stops = (
            explicit_stops
            if explicit_stops is not None
            else ({int(i) for i in rec.stop_ids} if rec.stop_ids else set())
        )
        r_ids = _truncate_response_ids(rec.token_ids, rec_stops, window)
        rec_policy = policy if policy is not None else rec.policy
        prepared.append((p_ids, r_ids, rec_policy))

    fast_token_set = _unwrap_token_set(event)
    fast_ids_tensor = (
        torch.tensor(sorted(fast_token_set), dtype=torch.long, device=target_device)
        if fast_token_set is not None
        else None
    )

    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()

    results: list[ScoredResponse] = []
    try:
        with torch.no_grad():
            for start in range(0, len(records), batch_size):
                end = min(start + batch_size, len(records))
                batch_indices = list(range(start, end))

                non_empty = [i for i in batch_indices if len(prepared[i][1]) > 0]
                batch_logits: dict[int, torch.Tensor] = {}

                if non_empty:
                    # Feed prompt_ids + resp_ids[:-1] because the final response
                    # token's own outgoing logits are never needed.
                    seqs = [prepared[i][0] + prepared[i][1][:-1] for i in non_empty]
                    max_len = max(len(s) for s in seqs)
                    input_ids = torch.full(
                        (len(seqs), max_len),
                        pad_id,
                        dtype=torch.long,
                        device=target_device,
                    )
                    attention_mask = torch.zeros(
                        (len(seqs), max_len),
                        dtype=torch.long,
                        device=target_device,
                    )
                    for row, seq in enumerate(seqs):
                        seq_len = len(seq)
                        input_ids[row, :seq_len] = torch.tensor(
                            seq, dtype=torch.long, device=target_device
                        )
                        attention_mask[row, :seq_len] = 1

                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )
                    logits = outputs.logits
                    for row, idx in enumerate(non_empty):
                        p_len = len(prepared[idx][0])
                        r_len = len(prepared[idx][1])
                        # Logit at position p_len - 1 + t predicts resp_ids[t].
                        batch_logits[idx] = logits[row, p_len - 1 : p_len - 1 + r_len, :]

                for idx in batch_indices:
                    rec = records[idx]
                    _, r_ids, rec_policy = prepared[idx]
                    r_len = len(r_ids)
                    if r_len == 0:
                        results.append(
                            ScoredResponse(
                                prompt_id=rec.prompt_id,
                                response_index=rec.response_index,
                                expected_count=0.0,
                                sampled_count=0.0,
                                n_scored_positions=0,
                            )
                        )
                        continue

                    resp_logits = batch_logits[idx]
                    probs = apply_decoding_transform(
                        resp_logits,
                        temperature=rec_policy.temperature,
                        top_p=rec_policy.top_p,
                        greedy=rec_policy.is_greedy,
                    )

                    expected_sum = 0.0
                    sampled_sum = 0.0

                    if fast_token_set is not None and fast_ids_tensor is not None:
                        vocab_size = probs.shape[-1]
                        valid_ids = fast_ids_tensor[fast_ids_tensor < vocab_size]
                        if valid_ids.numel() > 0:
                            # Sum in float64 on CPU because MPS does not support float64.
                            pos_masses = (
                                probs.index_select(-1, valid_ids)
                                .detach()
                                .to("cpu")
                                .sum(dim=-1, dtype=torch.float64)
                                .tolist()
                            )
                        else:
                            pos_masses = [0.0] * r_len

                        for t in range(r_len):
                            prefix = r_ids[:t]
                            weight = event.position_weight(prefix, tokenizer=tokenizer)
                            if weight == 0.0:
                                continue
                            expected_sum += weight * float(pos_masses[t])
                            if r_ids[t] in fast_token_set:
                                sampled_sum += weight
                    else:
                        probs_cpu = probs.detach().to("cpu")
                        for t in range(r_len):
                            prefix = r_ids[:t]
                            weight = event.position_weight(prefix, tokenizer=tokenizer)
                            if weight == 0.0:
                                continue
                            cand_ids_t, cand_probs_t = truncated_support(probs_cpu[t])
                            cand_ids = cand_ids_t.tolist()
                            cand_probs = cand_probs_t.tolist()
                            if cand_ids:
                                matches = event.match_candidates(
                                    prefix, cand_ids, tokenizer=tokenizer
                                )
                                mass = sum(
                                    float(p)
                                    for p, hit in zip(cand_probs, matches)
                                    if hit
                                )
                                expected_sum += weight * mass
                            realized_hit = event.match_candidates(
                                prefix, [r_ids[t]], tokenizer=tokenizer
                            )[0]
                            if realized_hit:
                                sampled_sum += weight

                    results.append(
                        ScoredResponse(
                            prompt_id=rec.prompt_id,
                            response_index=rec.response_index,
                            expected_count=float(expected_sum),
                            sampled_count=float(sampled_sum),
                            n_scored_positions=r_len,
                        )
                    )
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    return results


def aggregate_by_prompt(
    scored: Sequence[ScoredResponse],
    prompt_ids: Sequence[str] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Sum teacher-forced expected counts and response counts per prompt.

    Args:
        scored: Output of :func:`score_responses`.
        prompt_ids: Optional fixed prompt order. When omitted, prompt ids are
            ordered lexicographically.

    Returns:
        Tuple ``(ordered_prompt_ids, count_totals, response_counts)`` where
        ``count_totals`` holds the sum of ``expected_count`` per prompt and
        ``response_counts`` holds the number of responses per prompt.
    """
    ordered = (
        [str(pid) for pid in prompt_ids]
        if prompt_ids is not None
        else sorted({str(item.prompt_id) for item in scored})
    )
    index = {pid: i for i, pid in enumerate(ordered)}
    totals = np.zeros(len(ordered), dtype=np.float64)
    counts = np.zeros(len(ordered), dtype=np.float64)
    for item in scored:
        pid = str(item.prompt_id)
        if pid not in index:
            raise ValueError(f"Unexpected prompt_id {pid!r} not in prompt_ids.")
        k = index[pid]
        totals[k] += float(item.expected_count)
        counts[k] += 1.0
    return ordered, totals, counts


def _rebind_rendered_prompts(
    records: Sequence[ResponseRecord],
    prompt_map: Mapping[str, str],
) -> list[ResponseRecord]:
    out: list[ResponseRecord] = []
    for rec in records:
        if rec.prompt_id not in prompt_map:
            raise ValueError(f"Prompt {rec.prompt_id!r} missing when pairing bare renderings.")
        out.append(
            ResponseRecord(
                prompt_id=rec.prompt_id,
                response_index=rec.response_index,
                rendered_prompt=prompt_map[rec.prompt_id],
                token_ids=list(rec.token_ids),
                temperature=rec.temperature,
                top_p=rec.top_p,
                greedy=rec.greedy,
                stop_ids=list(rec.stop_ids) if rec.stop_ids is not None else None,
                prompt_token_ids=None,
                text=rec.text,
            )
        )
    return out


def run_split(
    predecessor: Any,
    successor: Any,
    tokenizer: Any,
    predecessor_responses: Sequence[ResponseRecord],
    successor_responses: Sequence[ResponseRecord],
    event: Event | tuple[Event, Event],
    policy: PolicyConfig | None = None,
    *,
    successor_tokenizer: Any | None = None,
    successor_event: Event | None = None,
    window: int | None = None,
    stop_ids: Sequence[int] | None = None,
    batch_size: int = 8,
    device: str | torch.device | None = None,
    bare: bool = False,
    n_draws: int = DEFAULT_N_DRAWS,
    seed: int = DEFAULT_SEED,
    stream: int = DEFAULT_STREAM,
    return_replicates: bool = False,
) -> SplitResult:
    """Run all four teacher-forced scorings, aggregate by prompt and compute the split.

    Convenience wrapper around :func:`score_responses`, :func:`aggregate_by_prompt`
    and :func:`propreach.split.compute_split`. Accepts either a single shared
    tokenizer or one per model (as ``(pred_tokenizer, succ_tokenizer)`` or via
    ``successor_tokenizer``).

    Args:
        predecessor: Predecessor causal language model ``B``.
        successor: Successor causal language model ``T``.
        tokenizer: Shared tokenizer, predecessor tokenizer (when
            ``successor_tokenizer`` is given), or a 2-tuple
            ``(predecessor_tokenizer, successor_tokenizer)``.
        predecessor_responses: Stored responses sampled from ``B``.
        successor_responses: Stored responses sampled from ``T``.
        event: Behavioral event (or 2-tuple ``(event_b, event_t)``).
        policy: Decoding policy override; if ``None``, each record's stored
            decoding settings are used.
        successor_tokenizer: Optional tokenizer for ``T`` when it differs from ``B``.
        successor_event: Optional event for ``T`` when token ids differ from ``B``.
        window: Optional scoring window in response tokens.
        stop_ids: Optional stop token ids ending a response.
        batch_size: Number of responses per forward pass.
        device: Optional compute device override; defaults to each model's device.
        bare: If True, pair each model with its own rendered prompts and apply
            the bare-rendering check.
        n_draws: Number of prompt-clustered bootstrap replicates (default 2,000).
        seed: Bootstrap random seed (default 20270118).
        stream: Bootstrap stream identifier (default 0).
        return_replicates: If True, attach raw bootstrap arrays to the result.

    Returns:
        ``SplitResult`` matching :func:`propreach.split.compute_split`, with
        counts and deltas in expected occurrences per response.
    """
    if successor_tokenizer is not None:
        tok_b, tok_t = tokenizer, successor_tokenizer
    elif isinstance(tokenizer, tuple) and len(tokenizer) == 2:
        tok_b, tok_t = tokenizer
    else:
        tok_b = tok_t = tokenizer

    if successor_event is not None:
        if isinstance(event, tuple):
            raise ValueError("Pass either a 2-tuple event or successor_event, not both.")
        ev_b, ev_t = event, successor_event
    elif isinstance(event, tuple) and len(event) == 2:
        ev_b, ev_t = event
    else:
        ev_b = ev_t = event

    if bare:
        pred_prompts = {r.prompt_id: r.rendered_prompt for r in predecessor_responses}
        succ_prompts = {r.prompt_id: r.rendered_prompt for r in successor_responses}
        succ_for_pred = _rebind_rendered_prompts(successor_responses, pred_prompts)
        pred_for_succ = _rebind_rendered_prompts(predecessor_responses, succ_prompts)
    else:
        succ_for_pred = successor_responses
        pred_for_succ = predecessor_responses

    rendering = equal_rendering_check(
        predecessor_responses,
        succ_for_pred,
        pred_for_succ,
        successor_responses,
        bare=bare,
    )
    if not rendering.passed:
        raise ValueError(
            "Equal-rendering check failed:\n" + "\n".join(rendering.details[:10])
        )

    scored_bb = score_responses(
        predecessor,
        tok_b,
        predecessor_responses,
        ev_b,
        policy=policy,
        window=window,
        stop_ids=stop_ids,
        batch_size=batch_size,
        device=device,
    )
    scored_bt = score_responses(
        predecessor,
        tok_b,
        succ_for_pred,
        ev_b,
        policy=policy,
        window=window,
        stop_ids=stop_ids,
        batch_size=batch_size,
        device=device,
    )
    scored_tb = score_responses(
        successor,
        tok_t,
        pred_for_succ,
        ev_t,
        policy=policy,
        window=window,
        stop_ids=stop_ids,
        batch_size=batch_size,
        device=device,
    )
    scored_tt = score_responses(
        successor,
        tok_t,
        successor_responses,
        ev_t,
        policy=policy,
        window=window,
        stop_ids=stop_ids,
        batch_size=batch_size,
        device=device,
    )

    prompt_ids, bb_num, bb_den = aggregate_by_prompt(scored_bb)
    _, bt_num, bt_den = aggregate_by_prompt(scored_bt, prompt_ids=prompt_ids)
    _, tb_num, _ = aggregate_by_prompt(scored_tb, prompt_ids=prompt_ids)
    _, tt_num, _ = aggregate_by_prompt(scored_tt, prompt_ids=prompt_ids)

    return compute_split(
        bb_num,
        bt_num,
        tb_num,
        tt_num,
        responses_per_prompt_b=bb_den,
        responses_per_prompt_t=bt_den,
        n_draws=n_draws,
        seed=seed,
        stream=stream,
        return_replicates=return_replicates,
    )

