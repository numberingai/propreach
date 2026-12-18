"""Reproduction test for Figure 1 using stored per-prompt counts from the supplement.

Fixture ``examples/data/figure1_released_conn31.npz`` holds the exact per-prompt
teacher-forced expected counts (summed across 9 responses per prompt on 600
model-written prompts, released format, first 384 tokens, 31 line-opening
connectives) for Olmo-3-1025-7B to Olmo-3-7B-RL-Zero-Code, extracted from the
OpenReview supplementary archive
(``reproduction/code_addendum/data/checkpoints/stored/released_tf_*__natpop600.npz``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from propreach.split import compute_split

FIXTURE_PATH = (
    Path(__file__).resolve().parents[1] / "examples" / "data" / "figure1_released_conn31.npz"
)


def test_reproduce_figure1_olmo3_connectives() -> None:
    assert FIXTURE_PATH.is_file(), f"Missing fixture: {FIXTURE_PATH}"
    with np.load(FIXTURE_PATH, allow_pickle=False) as data:
        res = compute_split(
            data["c_b_b"],
            data["c_b_t"],
            data["c_t_b"],
            data["c_t_t"],
            responses_per_prompt_b=data["responses_per_prompt_b"],
            responses_per_prompt_t=data["responses_per_prompt_t"],
            n_draws=2000,
            seed=20270118,
            stream=34300,
        )

    assert res.n_prompts == 600
    assert res.n_draws == 2000

    # Paper Figure 1 and Section 3 counts per response: 1.022, 1.380, 1.224.
    assert res.c_b_b.point == pytest.approx(1.0219221203191706, abs=1e-9)
    assert res.c_b_t.point == pytest.approx(1.3801389653351928, abs=1e-9)
    assert res.c_t_t.point == pytest.approx(1.2236710932139843, abs=1e-9)
    assert round(res.c_b_b.point, 3) == 1.022
    assert round(res.c_b_t.point, 3) == 1.380
    assert round(res.c_t_t.point, 3) == 1.224

    # Paper Section 4.1 printed intervals:
    #   delta_gen   =  0.20 [ 0.17,  0.24]
    #   delta_prop  = -0.16 [-0.17, -0.14]
    #   delta_reach =  0.36 [ 0.32,  0.40]
    assert res.delta_gen.point == pytest.approx(0.20174897289481364, abs=1e-9)
    assert res.delta_gen.ci_low == pytest.approx(0.16532048864762633, abs=1e-9)
    assert res.delta_gen.ci_high == pytest.approx(0.2412751074097505, abs=1e-9)
    assert (round(res.delta_gen.point, 2), round(res.delta_gen.ci_low, 2), round(res.delta_gen.ci_high, 2)) == (
        0.20,
        0.17,
        0.24,
    )

    assert res.delta_prop.point == pytest.approx(-0.1564678721212085, abs=1e-9)
    assert res.delta_prop.ci_low == pytest.approx(-0.16950514068000389, abs=1e-9)
    assert res.delta_prop.ci_high == pytest.approx(-0.1446508472714635, abs=1e-9)
    assert (round(res.delta_prop.point, 2), round(res.delta_prop.ci_low, 2), round(res.delta_prop.ci_high, 2)) == (
        -0.16,
        -0.17,
        -0.14,
    )

    assert res.delta_reach.point == pytest.approx(0.35821684501602213, abs=1e-9)
    assert res.delta_reach.ci_low == pytest.approx(0.32431274257519765, abs=1e-9)
    assert res.delta_reach.ci_high == pytest.approx(0.39601711395399963, abs=1e-9)
    assert (round(res.delta_reach.point, 2), round(res.delta_reach.ci_low, 2), round(res.delta_reach.ci_high, 2)) == (
        0.36,
        0.32,
        0.40,
    )

    assert res.carrier_label == "reach-carried"
    assert res.is_reversal is True
