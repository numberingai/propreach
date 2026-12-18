"""Tests verifying that run_split matches the step-by-step scoring pipeline exactly."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

import propreach
from propreach import (
    PolicyConfig,
    ResponseRecord,
    TokenSetEvent,
    aggregate_by_prompt,
    compute_split,
    run_split,
    score_responses,
)


class _DummyTok:
    pad_token_id = 0
    eos_token_id = 4

    def __init__(self, prefix_id: int = 1) -> None:
        self.prefix_id = prefix_id

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [self.prefix_id, len(text) % 3 + 1]}


class _DummyLM:
    def __init__(self, bias: list[float]) -> None:
        self.bias = torch.tensor(bias, dtype=torch.float32)

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        bsz, seq_len = input_ids.shape
        vocab = self.bias.numel()
        logits = self.bias.view(1, 1, vocab).expand(bsz, seq_len, vocab).clone()
        # Depend slightly on the previous token so trajectories differ in reach.
        for b in range(bsz):
            for pos in range(seq_len):
                tok = int(input_ids[b, pos].item())
                logits[b, pos, 2] += 0.35 * (tok == 3)
        return SimpleNamespace(logits=logits)


def test_run_split_matches_step_by_step_exact() -> None:
    assert "run_split" in propreach.__all__

    model_b = _DummyLM([0.2, 0.4, 0.1, 0.3, -0.5])
    model_t = _DummyLM([0.1, 0.2, 0.0, 0.9, -0.4])
    tok_shared = _DummyTok(prefix_id=1)
    event = TokenSetEvent([2])
    policy = PolicyConfig(temperature=0.7, top_p=0.95)

    recs_b = [
        ResponseRecord(f"p{i:02d}", r, f"Prompt {i}\n", [1, 1 + (i + r) % 3, 2, 4])
        for i in range(15)
        for r in range(2)
    ]
    recs_t = [
        ResponseRecord(f"p{i:02d}", r, f"Prompt {i}\n", [3, 3, 2, 1, 4])
        for i in range(15)
        for r in range(2)
    ]

    # Step-by-step calls.
    sc_bb = score_responses(model_b, tok_shared, recs_b, event, policy=policy, window=4, batch_size=4)
    sc_bt = score_responses(model_b, tok_shared, recs_t, event, policy=policy, window=4, batch_size=4)
    sc_tb = score_responses(model_t, tok_shared, recs_b, event, policy=policy, window=4, batch_size=4)
    sc_tt = score_responses(model_t, tok_shared, recs_t, event, policy=policy, window=4, batch_size=4)

    pids, bb, den_b = aggregate_by_prompt(sc_bb)
    _, bt, den_t = aggregate_by_prompt(sc_bt, prompt_ids=pids)
    _, tb, _ = aggregate_by_prompt(sc_tb, prompt_ids=pids)
    _, tt, _ = aggregate_by_prompt(sc_tt, prompt_ids=pids)

    expected = compute_split(
        bb,
        bt,
        tb,
        tt,
        responses_per_prompt_b=den_b,
        responses_per_prompt_t=den_t,
        n_draws=500,
        seed=20270118,
        stream=11,
        return_replicates=True,
    )

    # One-call API with shared tokenizer.
    got = run_split(
        model_b,
        model_t,
        tok_shared,
        recs_b,
        recs_t,
        event,
        policy,
        window=4,
        batch_size=4,
        n_draws=500,
        seed=20270118,
        stream=11,
        return_replicates=True,
    )

    assert got.to_dict() == expected.to_dict()
    assert got.replicates is not None and expected.replicates is not None
    for key in expected.replicates:
        assert np.array_equal(got.replicates[key], expected.replicates[key], equal_nan=True)

    # One-call API with one tokenizer per model (both tuple and keyword forms).
    tok_b = _DummyTok(prefix_id=1)
    tok_t = _DummyTok(prefix_id=1)
    got_tuple = run_split(
        model_b,
        model_t,
        (tok_b, tok_t),
        recs_b,
        recs_t,
        event,
        policy,
        window=4,
        batch_size=4,
        n_draws=500,
        seed=20270118,
        stream=11,
    )
    got_kw = run_split(
        model_b,
        model_t,
        tok_b,
        recs_b,
        recs_t,
        event,
        policy,
        successor_tokenizer=tok_t,
        window=4,
        batch_size=4,
        n_draws=500,
        seed=20270118,
        stream=11,
    )
    assert got_tuple.to_dict() == expected.to_dict()
    assert got_kw.to_dict() == expected.to_dict()
