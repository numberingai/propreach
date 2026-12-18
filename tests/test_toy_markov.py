"""Exactness tests on toy Markov-chain policies by full trajectory enumeration."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from propreach.events import TokenSetEvent
from propreach.io import ResponseRecord
from propreach.policy import PolicyConfig
from propreach.scoring import score_responses

# Tiny 4-token vocabulary:
#   0: normal token A
#   1: branch token B (leads to a high-event state)
#   2: event token E
#   3: stop token EOS
VOCAB_SIZE = 4
EVENT_TOKEN = 2
EOS_TOKEN = 3


def _state_of(prefix: tuple[int, ...]) -> int:
    """First-order Markov state determined by the previous token (0 at start)."""
    return 0 if not prefix else prefix[-1]


def _enumerate_trajectories(
    trans: np.ndarray,
    horizon: int,
) -> list[tuple[tuple[int, ...], float]]:
    """Enumerate every trajectory up to ``horizon`` and its exact probability."""
    out: list[tuple[tuple[int, ...], float]] = []

    def dfs(prefix: tuple[int, ...], prob: float) -> None:
        if len(prefix) == horizon or (prefix and prefix[-1] == EOS_TOKEN):
            out.append((prefix, prob))
            return
        state = _state_of(prefix)
        for tok in range(VOCAB_SIZE):
            p = float(trans[state, tok])
            if p > 0.0:
                dfs(prefix + (tok,), prob * p)

    dfs((), 1.0)
    return out


def _exact_tf_count(
    scored_trans: np.ndarray,
    trajectories: list[tuple[tuple[int, ...], float]],
) -> float:
    """Exact expected teacher-forced count c_M(N) over enumerated trajectories."""
    total = 0.0
    for seq, prob in trajectories:
        seq_exp = 0.0
        for t in range(len(seq)):
            state = _state_of(seq[:t])
            seq_exp += float(scored_trans[state, EVENT_TOKEN])
        total += prob * seq_exp
    return total


def _exact_realized_count(
    trajectories: list[tuple[tuple[int, ...], float]],
) -> float:
    """Exact expected realized count E_M[N_E(y)] over enumerated trajectories."""
    return sum(prob * sum(1 for tok in seq if tok == EVENT_TOKEN) for seq, prob in trajectories)


def _continuation_value(
    trans_b: np.ndarray,
    horizon: int,
) -> dict[tuple[int, int], float]:
    """Compute predecessor continuation value V_B(t, state) by backward induction.

    ``V_B(t, state)`` is the expected number of event occurrences under ``B``
    from response step ``t`` through ``horizon - 1`` starting from ``state``.
    After EOS (``state == EOS_TOKEN``) or at ``t == horizon``, the value is 0.
    """
    v: dict[tuple[int, int], float] = {}
    for s in range(VOCAB_SIZE):
        v[(horizon, s)] = 0.0
    for t in range(horizon - 1, -1, -1):
        v[(t, EOS_TOKEN)] = 0.0
        for s in range(VOCAB_SIZE):
            if s == EOS_TOKEN:
                continue
            immediate = float(trans_b[s, EVENT_TOKEN])
            future = sum(
                float(trans_b[s, a]) * v[(t + 1, a)]
                for a in range(VOCAB_SIZE)
                if a != EOS_TOKEN
            )
            v[(t, s)] = immediate + future
    return v


def _equation3_reach(
    trans_b: np.ndarray,
    trans_t: np.ndarray,
    trajectories_t: list[tuple[tuple[int, ...], float]],
    horizon: int,
) -> float:
    """Evaluate Equation (3): sum_t E_{h ~ d^T_t} sum_a (pi_T(a|h) - pi_B(a|h)) V_B(h.a)."""
    v_b = _continuation_value(trans_b, horizon)
    # Collect exact state occupancy d^T(t, state) under T's trajectories.
    occ: dict[tuple[int, int], float] = {}
    for seq, prob in trajectories_t:
        for t in range(len(seq)):
            key = (t, _state_of(seq[:t]))
            occ[key] = occ.get(key, 0.0) + prob

    rhs = 0.0
    for (t, s), d_ts in occ.items():
        for a in range(VOCAB_SIZE):
            delta_pi = float(trans_t[s, a] - trans_b[s, a])
            rhs += d_ts * delta_pi * v_b[(t + 1, a)]
    return rhs


@dataclass
class _MarkovLM:
    """Tiny causal LM whose logits reproduce a Markov transition matrix."""

    trans: np.ndarray

    def __call__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        use_cache: bool = False,
    ) -> SimpleNamespace:
        bsz, seq_len = input_ids.shape
        logits = torch.full((bsz, seq_len, VOCAB_SIZE), -1e9, dtype=torch.float64)
        log_trans = np.log(np.clip(self.trans, 1e-30, 1.0))
        for b in range(bsz):
            for pos in range(seq_len):
                # Prompt token is token id 0 (initial state 0); subsequent
                # positions use the previous token id as Markov state.
                state = int(input_ids[b, pos].item())
                for a in range(VOCAB_SIZE):
                    if self.trans[state, a] > 0.0:
                        logits[b, pos, a] = float(log_trans[state, a])
        return SimpleNamespace(logits=logits)


class _DummyTokenizer:
    pad_token_id = 0
    eos_token_id = EOS_TOKEN

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [0]}


@pytest.mark.parametrize(
    "trans_b,trans_t",
    [
        # General case: both propensity and reach shift.
        (
            np.array(
                [
                    [0.40, 0.30, 0.20, 0.10],
                    [0.20, 0.20, 0.45, 0.15],
                    [0.35, 0.25, 0.15, 0.25],
                    [0.00, 0.00, 0.00, 1.00],
                ],
                dtype=np.float64,
            ),
            np.array(
                [
                    [0.20, 0.50, 0.25, 0.05],
                    [0.10, 0.25, 0.55, 0.10],
                    [0.20, 0.40, 0.25, 0.15],
                    [0.00, 0.00, 0.00, 1.00],
                ],
                dtype=np.float64,
            ),
        ),
        # Reversal case: T visits state 1 (high event rate) much more often,
        # while lowering pi_T(E | s) < pi_B(E | s) at every state s.
        (
            np.array(
                [
                    [0.70, 0.10, 0.10, 0.10],
                    [0.15, 0.15, 0.65, 0.05],
                    [0.65, 0.10, 0.15, 0.10],
                    [0.00, 0.00, 0.00, 1.00],
                ],
                dtype=np.float64,
            ),
            np.array(
                [
                    [0.10, 0.78, 0.07, 0.05],
                    [0.10, 0.25, 0.60, 0.05],
                    [0.15, 0.70, 0.10, 0.05],
                    [0.00, 0.00, 0.00, 1.00],
                ],
                dtype=np.float64,
            ),
        ),
    ],
)
def test_markov_exact_split_and_equation3(trans_b: np.ndarray, trans_t: np.ndarray) -> None:
    horizon = 4
    traj_b = _enumerate_trajectories(trans_b, horizon)
    traj_t = _enumerate_trajectories(trans_t, horizon)

    assert sum(p for _, p in traj_b) == pytest.approx(1.0, abs=1e-12)
    assert sum(p for _, p in traj_t) == pytest.approx(1.0, abs=1e-12)

    c_bb = _exact_tf_count(trans_b, traj_b)
    c_bt = _exact_tf_count(trans_b, traj_t)
    c_tb = _exact_tf_count(trans_t, traj_b)
    c_tt = _exact_tf_count(trans_t, traj_t)

    # Teacher-forced self-counts equal exact expected realized counts.
    assert c_bb == pytest.approx(_exact_realized_count(traj_b), abs=1e-12)
    assert c_tt == pytest.approx(_exact_realized_count(traj_t), abs=1e-12)

    # Exact split identities at both references.
    delta_gen = c_tt - c_bb
    delta_prop = c_tt - c_bt
    delta_reach = c_bt - c_bb
    delta_prop_b = c_tb - c_bb
    delta_reach_b = c_tt - c_tb

    assert delta_prop + delta_reach == pytest.approx(delta_gen, abs=1e-12)
    assert delta_prop_b + delta_reach_b == pytest.approx(delta_gen, abs=1e-12)

    # Equation (3): change in reach equals continuation-value-weighted earlier changes.
    rhs = _equation3_reach(trans_b, trans_t, traj_t, horizon)
    assert rhs == pytest.approx(delta_reach, abs=1e-12)

    # Verify score_responses reproduces the exact enumerated expectations when
    # weighted by the trajectory probabilities.
    lm_b = _MarkovLM(trans_b)
    lm_t = _MarkovLM(trans_t)
    tok = _DummyTokenizer()
    event = TokenSetEvent([EVENT_TOKEN])
    policy = PolicyConfig(temperature=1.0, top_p=1.0)

    recs_b = [
        ResponseRecord("p0", i, "prompt", list(seq), temperature=1.0, top_p=1.0)
        for i, (seq, _) in enumerate(traj_b)
    ]
    recs_t = [
        ResponseRecord("p0", i, "prompt", list(seq), temperature=1.0, top_p=1.0)
        for i, (seq, _) in enumerate(traj_t)
    ]

    sc_bb = score_responses(lm_b, tok, recs_b, event, policy=policy, batch_size=16)
    sc_bt = score_responses(lm_b, tok, recs_t, event, policy=policy, batch_size=16)
    sc_tt = score_responses(lm_t, tok, recs_t, event, policy=policy, batch_size=16)

    tf_bb = sum(p * r.expected_count for (_, p), r in zip(traj_b, sc_bb))
    tf_bt = sum(p * r.expected_count for (_, p), r in zip(traj_t, sc_bt))
    tf_tt = sum(p * r.expected_count for (_, p), r in zip(traj_t, sc_tt))

    assert tf_bb == pytest.approx(c_bb, abs=1e-10)
    assert tf_bt == pytest.approx(c_bt, abs=1e-10)
    assert tf_tt == pytest.approx(c_tt, abs=1e-10)


def test_markov_reversal_has_opposite_signs() -> None:
    trans_b = np.array(
        [
            [0.70, 0.10, 0.10, 0.10],
            [0.15, 0.15, 0.65, 0.05],
            [0.65, 0.10, 0.15, 0.10],
            [0.00, 0.00, 0.00, 1.00],
        ],
        dtype=np.float64,
    )
    trans_t = np.array(
        [
            [0.10, 0.78, 0.07, 0.05],
            [0.10, 0.25, 0.60, 0.05],
            [0.15, 0.70, 0.10, 0.05],
            [0.00, 0.00, 0.00, 1.00],
        ],
        dtype=np.float64,
    )
    traj_b = _enumerate_trajectories(trans_b, horizon=4)
    traj_t = _enumerate_trajectories(trans_t, horizon=4)
    c_bb = _exact_tf_count(trans_b, traj_b)
    c_bt = _exact_tf_count(trans_b, traj_t)
    c_tt = _exact_tf_count(trans_t, traj_t)

    assert c_tt - c_bb > 0.0
    assert c_tt - c_bt < 0.0
    assert c_bt - c_bb > 0.0
