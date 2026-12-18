"""Tests for decoding policy, JSONL I/O, Appendix C checks and sampling."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from propreach.checks import (
    calibration_check,
    equal_rendering_check,
    round_trip_check,
    spearman_correlation,
)
from propreach.events import TokenSetEvent
from propreach.generate import generate_responses
from propreach.io import ResponseRecord, read_responses_jsonl, write_responses_jsonl
from propreach.policy import PolicyConfig, apply_decoding_transform, truncated_support
from propreach.scoring import score_responses


def test_policy_greedy_and_nucleus_ties() -> None:
    logits = torch.tensor([1.0, 3.0, 2.0, 2.0], dtype=torch.float64)

    # Greedy puts all probability mass on argmax (index 1).
    p_greedy = apply_decoding_transform(logits, temperature=0.0, top_p=0.95)
    assert p_greedy.tolist() == pytest.approx([0.0, 1.0, 0.0, 0.0])

    p_greedy_flag = apply_decoding_transform(logits, temperature=0.7, top_p=0.95, greedy=True)
    assert p_greedy_flag.tolist() == pytest.approx([0.0, 1.0, 0.0, 0.0])

    # Top-p = 0.75 crosses on the tied value at indices 2 and 3; both tied
    # tokens must be kept inclusively.
    raw = torch.softmax(logits, dim=-1)
    assert raw[1].item() < 0.75
    p_trunc = apply_decoding_transform(logits, temperature=1.0, top_p=0.75)
    assert p_trunc[0].item() == 0.0
    assert p_trunc[2].item() > 0.0
    assert p_trunc[2].item() == pytest.approx(p_trunc[3].item())
    assert p_trunc.sum().item() == pytest.approx(1.0)

    # Topk underflow fallback matches full sort exactly.
    p_small_k = apply_decoding_transform(logits, temperature=1.0, top_p=0.99, topk=1)
    p_full_k = apply_decoding_transform(logits, temperature=1.0, top_p=0.99, topk=4)
    assert torch.allclose(p_small_k, p_full_k, atol=1e-12)

    cand_ids, cand_probs = truncated_support(p_trunc)
    assert cand_ids.tolist() == [1, 2, 3]
    assert cand_probs.sum().item() == pytest.approx(1.0)


def test_io_jsonl_roundtrip(tmp_path: Path) -> None:
    recs = [
        ResponseRecord(
            prompt_id="p0",
            response_index=0,
            rendered_prompt="User: Hi\nAssistant:",
            token_ids=[10, 20, 2],
            temperature=0.7,
            top_p=0.95,
            greedy=False,
            stop_ids=[2],
            text="hello<eos>",
        ),
        ResponseRecord(
            prompt_id="p1",
            response_index=0,
            rendered_prompt="User: Bye\nAssistant:",
            token_ids=[30, 40],
            temperature=0.0,
            top_p=1.0,
            greedy=True,
        ),
    ]
    path = tmp_path / "responses.jsonl"
    write_responses_jsonl(path, recs)
    loaded = read_responses_jsonl(path)
    assert loaded == recs


def test_calibration_check_and_spearman() -> None:
    res_ok = calibration_check(
        [1.02, 0.98, 1.05],
        [1.0, 1.0, 1.0],
        per_token_tf=[10.0, 5.0, 2.0, 1.0],
        per_token_sampled=[11.0, 5.0, 2.0, 1.0],
    )
    assert res_ok.passed is True
    assert res_ok.pooled_ratio == pytest.approx(3.05 / 3.0)
    assert res_ok.spearman == pytest.approx(1.0)

    res_bad_ratio = calibration_check([1.5, 1.5], [1.0, 1.0])
    assert res_bad_ratio.ratio_passed is False
    assert res_bad_ratio.passed is False

    res_bad_rank = calibration_check(
        [1.0, 1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0],
        per_token_tf=[1.0, 2.0, 3.0, 4.0],
        per_token_sampled=[4.0, 3.0, 2.0, 1.0],
    )
    assert res_bad_rank.ratio_passed is True
    assert res_bad_rank.spearman_passed is False
    assert res_bad_rank.passed is False

    # Tie handling in Spearman.
    assert spearman_correlation([1.0, 1.0, 2.0, 3.0], [10.0, 10.0, 20.0, 30.0]) == pytest.approx(1.0)


def test_equal_rendering_check_shared_and_bare() -> None:
    same = {"p0": "Prompt 0\n", "p1": "Prompt 1\n"}
    diff = {"p0": "Prompt 0\n", "p1": "Prompt 1 "}

    assert equal_rendering_check(same, same, same, same, bare=False).passed is True
    bad = equal_rendering_check(same, same, same, diff, bare=False)
    assert bad.passed is False
    assert bad.mismatched_prompt_ids == ["p1"]

    # Bare mode allows B and T to use different renderings, provided each
    # model's two counts share that model's rendering.
    b_rend = {"p0": "Q0\n\n", "p1": "Q1\n\n"}
    t_rend = {"p0": "<user>Q0</user>", "p1": "<user>Q1</user>"}
    assert equal_rendering_check(b_rend, b_rend, t_rend, t_rend, bare=True).passed is True
    assert equal_rendering_check(b_rend, t_rend, t_rend, t_rend, bare=True).passed is False


class _RoundTripTok:
    eos_token_id = 9

    def __init__(self) -> None:
        self.vocab = {1: "a", 2: "b", 3: "ab", 9: "<eos>"}

    def decode(
        self,
        ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        return "".join(self.vocab[i] for i in ids)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        # Greedy re-encoding merges "a"+"b" into token 3 ("ab"), and drops "<eos>".
        out: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<eos>", i):
                i += 5
            elif text.startswith("ab", i):
                out.append(3)
                i += 2
            elif text[i] == "a":
                out.append(1)
                i += 1
            elif text[i] == "b":
                out.append(2)
                i += 1
            else:
                i += 1
        return {"input_ids": out}


def test_round_trip_check_separates_trailing_stop() -> None:
    tok = _RoundTripTok()
    records = [
        ResponseRecord("p0", 0, "p", [3]),         # exact match
        ResponseRecord("p0", 1, "p", [3, 9]),      # trailing stop mismatch only
        ResponseRecord("p0", 2, "p", [1, 2]),      # interior merge mismatch
    ]
    res = round_trip_check(records, tok, stop_ids=[9])
    assert res.n_total == 3
    assert res.n_exact_match == 1
    assert res.n_mismatch == 2
    assert res.n_trailing_stop_mismatch == 1
    assert res.n_other_mismatch == 1
    assert res.trailing_stop_indices == [1]
    assert res.mismatched_indices == [1, 2]


class _ToyKVModel:
    """Minimal causal LM supporting KV cache to test generate_responses."""

    def __init__(self, stop_id: int = 3) -> None:
        self.stop_id = stop_id

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: int | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        bsz, seq_len = input_ids.shape
        step = 0 if past_key_values is None else int(past_key_values) + 1
        logits = torch.full((bsz, seq_len, 4), -10.0, dtype=torch.float32)
        # Emit token 1 at step 0, token 2 at step 1, stop token 3 at step 2.
        target = min(step + 1, self.stop_id)
        logits[:, -1, target] = 10.0
        return SimpleNamespace(logits=logits, past_key_values=step)


class _ToyTok:
    pad_token_id = 0
    eos_token_id = 3

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [0, 1]}

    def decode(self, ids: list[int], **kwargs: object) -> str:
        return " ".join(str(i) for i in ids)


def test_generate_responses_stops_and_records_stop_id() -> None:
    model = _ToyKVModel(stop_id=3)
    tok = _ToyTok()
    recs = generate_responses(
        model,
        tok,
        [("p0", "hello"), ("p1", "world")],
        policy=PolicyConfig(greedy=True),
        n_responses=1,
        max_new_tokens=10,
        stop_ids=[3],
        batch_size=2,
        seed=42,
    )
    assert len(recs) == 2
    for rec in recs:
        assert rec.token_ids == [1, 2, 3]
        assert rec.stop_ids == [3]

    # Scoring stops at the stop token and respects window truncation.
    sc = score_responses(
        model, tok, recs, TokenSetEvent([1, 2]), policy=PolicyConfig(greedy=True), window=2
    )
    assert all(r.n_scored_positions == 2 for r in sc)
