"""Unit tests for all event types, wrappers and fake-judge equivalence."""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import torch

from propreach.events import (
    FirstOccurrence,
    JudgeEvent,
    RegexEvent,
    StringEvent,
    TokenSetEvent,
    Where,
)
from propreach.io import ResponseRecord
from propreach.policy import PolicyConfig
from propreach.scoring import score_responses


class _PieceTokenizer:
    """Minimal deterministic tokenizer over fixed string pieces."""

    pad_token_id = 0
    eos_token_id = 9

    def __init__(self) -> None:
        self.id_to_piece = {
            0: "<pad>",
            1: "Use ",
            2: "Py",
            3: "th",
            4: "on",
            5: "!",
            6: "\n\n",
            7: "However",
            8: " wait",
            9: "<eos>",
            10: "python",
            11: " code",
        }
        self.piece_to_id = {v: k for k, v in self.id_to_piece.items()}

    def decode(
        self,
        ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        return "".join(self.id_to_piece[int(i)] for i in ids)

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [1]}


class _FixedLogitsLM:
    """Deterministic causal LM whose logits depend only on position index."""

    def __init__(self, vocab_size: int = 12) -> None:
        self.vocab_size = vocab_size

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        bsz, seq_len = input_ids.shape
        logits = torch.zeros((bsz, seq_len, self.vocab_size), dtype=torch.float32)
        for b in range(bsz):
            for pos in range(seq_len):
                for v in range(self.vocab_size):
                    logits[b, pos, v] = 0.25 * ((pos + 2 * v + b) % 7) - 0.5
        return SimpleNamespace(logits=logits)


def test_token_set_event() -> None:
    ev = TokenSetEvent([7, 8])
    assert ev.match_candidates([], [1, 7, 8, 9]) == [False, True, True, False]
    prob = ev.probability([], [1, 7, 8, 9], [0.5, 0.2, 0.1, 0.2])
    assert prob == pytest.approx(0.3)


def test_string_event_case_and_first_occurrence() -> None:
    tok = _PieceTokenizer()
    ev = StringEvent("python")

    # Prefix "Use Pyth": candidate "on" completes "Python" (case-insensitive).
    assert ev.match_candidates([1, 2, 3], [1, 4, 5, 10], tok) == [False, True, False, True]
    assert ev.position_weight([1, 2, 3], tok) == 1.0

    # Once "Python" is already in prefix, weight drops to 0 and no candidate matches.
    assert ev.position_weight([1, 2, 3, 4], tok) == 0.0
    assert ev.match_candidates([1, 2, 3, 4], [4, 10], tok) == [False, False]

    # Case-sensitive mode rejects "Python" and accepts lowercase "python".
    ev_cs = StringEvent("python", case_sensitive=True)
    assert ev_cs.match_candidates([1, 2, 3], [4, 10], tok) == [False, True]


def test_regex_event_newly_ending_match() -> None:
    tok = _PieceTokenizer()
    ev = RegexEvent(r"python", flags=re.IGNORECASE)

    # Completing "Python" triggers.
    assert ev.match_candidates([1, 2, 3], [4, 5], tok) == [True, False]
    # After "Python" already ended, appending "!" or " code" does not re-trigger,
    # whereas appending another "python" does trigger.
    assert ev.match_candidates([1, 2, 3, 4], [5, 11, 10], tok) == [False, False, True]


def test_judge_event_prefilter_and_cache() -> None:
    tok = _PieceTokenizer()
    seen: list[str] = []

    def judge(text: str) -> bool:
        seen.append(text)
        return "wait" in text.lower()

    def prefilter(text: str) -> bool:
        return "w" in text.lower()

    ev = JudgeEvent(judge, prefilter=prefilter)

    # First call: only candidate 8 (" wait") passes prefilter.
    res1 = ev.match_candidates([1], [2, 5, 8], tok)
    assert res1 == [False, False, True]
    assert ev.judge_calls == 1
    assert ev.prefilter_skips == 2
    assert seen == ["Use  wait"]

    # Second call with identical text hits cache without calling judge again.
    res2 = ev.match_candidates([1], [8, 5], tok)
    assert res2 == [True, False]
    assert ev.judge_calls == 1
    assert ev.cache_hits == 2


def test_first_occurrence_and_where_wrappers() -> None:
    tok = _PieceTokenizer()
    base = TokenSetEvent([7])

    # FirstOccurrence stops scoring after token 7 appears.
    first_ev = FirstOccurrence(base)
    assert first_ev.position_weight([1, 6], tok) == 1.0
    assert first_ev.match_candidates([1, 6], [7, 8], tok) == [True, False]
    assert first_ev.position_weight([1, 6, 7], tok) == 0.0
    assert first_ev.match_candidates([1, 6, 7], [7, 8], tok) == [False, False]

    # Where scores only immediately after a paragraph break (token 6).
    after_para = Where(lambda prefix: len(prefix) > 0 and prefix[-1] == 6, base)
    assert after_para.position_weight([], tok) == 0.0
    assert after_para.position_weight([1], tok) == 0.0
    assert after_para.position_weight([1, 6], tok) == 1.0
    assert after_para.match_candidates([1, 6], [7, 8], tok) == [True, False]
    assert after_para.match_candidates([1], [7, 8], tok) == [False, False]

    # Nested wrapper: first occurrence of token 7 after a paragraph break.
    nested = FirstOccurrence(after_para)
    # Token 7 not after paragraph break does not consume the first occurrence.
    assert nested.position_weight([7, 6], tok) == 1.0
    # Once token 7 follows token 6, subsequent positions have weight 0.
    assert nested.position_weight([7, 6, 7, 6], tok) == 0.0


def test_fake_judge_matches_string_event_identically() -> None:
    tok = _PieceTokenizer()
    lm = _FixedLogitsLM(vocab_size=12)
    policy = PolicyConfig(temperature=0.8, top_p=0.9)

    records = [
        ResponseRecord("p0", 0, "prompt", [1, 2, 3, 4, 5, 10, 9]),
        ResponseRecord("p0", 1, "prompt", [1, 6, 7, 10, 11, 9]),
        ResponseRecord("p1", 0, "prompt", [1, 2, 3, 11, 8, 9]),
        ResponseRecord("p1", 1, "prompt", [10, 5, 10, 9]),
    ]

    string_ev = StringEvent("python")
    # Fake judge returning whether "python" has occurred (wrapped in FirstOccurrence),
    # matching StringEvent's first-completion semantics exactly.
    judge_ev = FirstOccurrence(
        JudgeEvent(lambda text: "python" in text.lower())
    )

    sc_string = score_responses(lm, tok, records, string_ev, policy=policy, batch_size=2)
    sc_judge = score_responses(lm, tok, records, judge_ev, policy=policy, batch_size=2)

    assert len(sc_string) == len(sc_judge) == len(records)
    for r_str, r_jdg in zip(sc_string, sc_judge):
        assert r_jdg.expected_count == pytest.approx(r_str.expected_count, abs=1e-12)
        assert r_jdg.sampled_count == pytest.approx(r_str.sampled_count, abs=1e-12)
        assert r_jdg.n_scored_positions == r_str.n_scored_positions
