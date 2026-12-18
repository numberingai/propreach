"""Sampling helper that writes stored responses under an exact PolicyConfig."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch

from .events import decode_tokens
from .io import ResponseRecord
from .policy import PolicyConfig, apply_decoding_transform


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


def _resolve_stop_ids(tokenizer: Any, stop_ids: Sequence[int] | None) -> list[int]:
    if stop_ids is not None:
        return sorted({int(i) for i in stop_ids})
    eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos, int):
        return [int(eos)]
    if isinstance(eos, Sequence) and not isinstance(eos, (str, bytes)):
        return sorted({int(i) for i in eos})
    return []


def _encode_prompt(tokenizer: Any, rendered_prompt: str) -> list[int]:
    try:
        out = tokenizer(rendered_prompt, add_special_tokens=False)
        ids = out["input_ids"] if isinstance(out, Mapping) else out
        return [int(i) for i in ids]
    except TypeError:
        return [int(i) for i in tokenizer.encode(rendered_prompt, add_special_tokens=False)]


def generate_responses(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[tuple[str, str]] | Mapping[str, str],
    policy: PolicyConfig | None = None,
    *,
    n_responses: int = 1,
    max_new_tokens: int = 128,
    stop_ids: Sequence[int] | None = None,
    batch_size: int = 8,
    seed: int | None = None,
    device: str | torch.device | None = None,
) -> list[ResponseRecord]:
    """Sample responses under ``policy`` and return ``ResponseRecord`` entries.

    Samples directly from :func:`propreach.policy.apply_decoding_transform` so
    that the sampling distribution matches teacher-forced scoring exactly.
    When a response produces a token in ``stop_ids``, generation halts and the
    stop token id is kept as the last element of ``token_ids``.

    Args:
        model: Causal language model (e.g., Hugging Face ``AutoModelForCausalLM``).
        tokenizer: Tokenizer matching ``model``.
        prompts: Sequence of ``(prompt_id, rendered_prompt)`` pairs or mapping
            from ``prompt_id`` to ``rendered_prompt``.
        policy: Decoding policy (defaults to temperature 0.7, top-p 0.95).
        n_responses: Number of responses to sample per prompt.
        max_new_tokens: Maximum number of generated response tokens (cap).
        stop_ids: Stop token ids ending a response; defaults to
            ``tokenizer.eos_token_id`` when available.
        batch_size: Number of sequences generated together per batch.
        seed: Optional random seed for reproducible sampling.
        device: Target compute device; defaults to the model's parameter device.

    Returns:
        List of ``ResponseRecord`` entries ordered by prompt and response index.
    """
    if n_responses <= 0:
        raise ValueError(f"n_responses must be positive, got {n_responses}")
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be positive, got {max_new_tokens}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    cfg = policy if policy is not None else PolicyConfig()
    target_device = _resolve_device(model, device)
    pad_id = _resolve_pad_id(tokenizer)
    stops = _resolve_stop_ids(tokenizer, stop_ids)
    stop_set = set(stops)

    prompt_items: list[tuple[str, str]] = (
        [(str(k), str(v)) for k, v in prompts.items()]
        if isinstance(prompts, Mapping)
        else [(str(pid), str(text)) for pid, text in prompts]
    )

    jobs: list[tuple[str, int, str, list[int]]] = []
    for pid, rendered in prompt_items:
        p_ids = _encode_prompt(tokenizer, rendered)
        if not p_ids:
            raise ValueError(f"Prompt {pid!r} encoded to zero tokens.")
        for r_idx in range(n_responses):
            jobs.append((pid, r_idx, rendered, p_ids))

    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(int(seed))

    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()

    records: list[ResponseRecord] = []
    try:
        with torch.no_grad():
            for start in range(0, len(jobs), batch_size):
                batch = jobs[start : start + batch_size]
                bsz = len(batch)
                max_p = max(len(item[3]) for item in batch)

                # Left-pad prompts so every sequence ends at the same column
                # for batched KV-cached autoregressive decoding.
                input_ids = torch.full(
                    (bsz, max_p),
                    pad_id,
                    dtype=torch.long,
                    device=target_device,
                )
                attention_mask = torch.zeros(
                    (bsz, max_p),
                    dtype=torch.long,
                    device=target_device,
                )
                for row, (_, _, _, p_ids) in enumerate(batch):
                    p_len = len(p_ids)
                    input_ids[row, max_p - p_len :] = torch.tensor(
                        p_ids, dtype=torch.long, device=target_device
                    )
                    attention_mask[row, max_p - p_len :] = 1

                position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp_min(0)
                finished = [False] * bsz
                generated: list[list[int]] = [[] for _ in range(bsz)]
                past_key_values = None

                for step in range(max_new_tokens):
                    if step == 0:
                        outputs = model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            position_ids=position_ids,
                            use_cache=True,
                        )
                    else:
                        outputs = model(
                            input_ids=next_input,
                            attention_mask=attention_mask,
                            position_ids=next_pos,
                            past_key_values=past_key_values,
                            use_cache=True,
                        )
                    past_key_values = outputs.past_key_values
                    step_logits = outputs.logits[:, -1, :]
                    probs = apply_decoding_transform(
                        step_logits,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        greedy=cfg.is_greedy,
                    )

                    # Move to CPU before casting to float64 (MPS has no float64) so
                    # generator sampling is identical across CPU, MPS and CUDA.
                    probs_cpu = probs.detach().to("cpu").to(torch.float64)
                    if cfg.is_greedy:
                        next_tokens = torch.argmax(probs_cpu, dim=-1).tolist()
                    else:
                        next_tokens = (
                            torch.multinomial(probs_cpu, num_samples=1, generator=generator)
                            .squeeze(-1)
                            .tolist()
                        )

                    for row, tok_id in enumerate(next_tokens):
                        if finished[row]:
                            continue
                        tid = int(tok_id)
                        generated[row].append(tid)
                        if tid in stop_set:
                            finished[row] = True

                    if all(finished):
                        break

                    next_input = torch.tensor(
                        [pad_id if finished[row] else int(next_tokens[row]) for row in range(bsz)],
                        dtype=torch.long,
                        device=target_device,
                    ).unsqueeze(-1)
                    next_mask_col = torch.tensor(
                        [0 if finished[row] else 1 for row in range(bsz)],
                        dtype=torch.long,
                        device=target_device,
                    ).unsqueeze(-1)
                    attention_mask = torch.cat([attention_mask, next_mask_col], dim=-1)
                    next_pos = position_ids[:, -1:] + next_mask_col
                    position_ids = next_pos

                for row, (pid, r_idx, rendered, p_ids) in enumerate(batch):
                    r_ids = generated[row]
                    records.append(
                        ResponseRecord(
                            prompt_id=pid,
                            response_index=r_idx,
                            rendered_prompt=rendered,
                            token_ids=r_ids,
                            temperature=cfg.temperature,
                            top_p=cfg.top_p,
                            greedy=cfg.is_greedy,
                            stop_ids=list(stops) if stops else None,
                            prompt_token_ids=list(p_ids),
                            text=decode_tokens(tokenizer, r_ids),
                        )
                    )
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    return records
