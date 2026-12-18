"""Tests for prompt-clustered bootstrap shared draws and carrier rules."""

from __future__ import annotations

import numpy as np
import pytest

from propreach.split import compute_split


def test_bootstrap_shared_draw_and_replicate_identities() -> None:
    rng = np.random.default_rng(12345)
    n = 80
    bb = rng.uniform(0.5, 1.5, size=n)
    bt = bb + rng.uniform(0.25, 0.45, size=n)
    tt = bt - rng.uniform(0.10, 0.20, size=n)
    tb = bb - rng.uniform(0.05, 0.15, size=n)

    res = compute_split(
        bb,
        bt,
        tb,
        tt,
        n_draws=2000,
        seed=20270118,
        stream=7,
        return_replicates=True,
    )
    assert res.replicates is not None
    rep = res.replicates

    # Exact identities hold on every single bootstrap replicate because all
    # quantities share one multiplicity draw matrix.
    assert np.allclose(rep["delta_prop"] + rep["delta_reach"], rep["delta_gen"], atol=1e-12)
    assert np.allclose(rep["delta_prop_b"] + rep["delta_reach_b"], rep["delta_gen"], atol=1e-12)
    assert np.allclose(rep["c_t_t"] - rep["c_b_b"], rep["delta_gen"], atol=1e-12)
    assert np.allclose(rep["c_b_t"] / rep["c_t_t"], rep["rho"], atol=1e-12)
    assert np.allclose(rep["delta_prop"] / rep["delta_gen"], rep["p"], atol=1e-12)
    assert np.allclose(rep["delta_prop_b"] / rep["delta_gen"], rep["p_b"], atol=1e-12)

    # Reversal case: delta_gen > 0, delta_prop < 0 -> reach-carried.
    assert res.delta_gen.direction == 1
    assert res.delta_prop.direction == -1
    assert res.carrier_label == "reach-carried"
    assert res.is_reversal is True


def test_carrier_rule_propensity_mixed_and_unresolved() -> None:
    n = 60
    # 1. Propensity-carried: nearly all change is in delta_prop.
    bb = np.ones(n)
    bt = np.full(n, 1.05)
    tt = np.full(n, 2.00) + np.linspace(-0.05, 0.05, n)
    tb = np.full(n, 1.95) + np.linspace(-0.05, 0.05, n)
    res_prop = compute_split(bb, bt, tb, tt, n_draws=2000)
    assert res_prop.carrier_label == "propensity-carried"
    assert res_prop.carrier_label_b == "propensity-carried"
    assert res_prop.delta_gen.direction == 1

    # 2. Mixed: p straddles 0.5.
    bb2 = np.ones(n)
    bt2 = np.full(n, 1.5) + np.linspace(-0.2, 0.2, n)
    tt2 = np.full(n, 2.0)
    tb2 = np.full(n, 1.5) + np.linspace(-0.2, 0.2, n)
    res_mixed = compute_split(bb2, bt2, tb2, tt2, n_draws=2000)
    assert res_mixed.carrier_label == "mixed"

    # 3. Unresolved delta_gen: interval includes 0 -> no label and no direction.
    rng = np.random.default_rng(99)
    bb3 = np.ones(n)
    noise = rng.normal(0.0, 0.5, size=n)
    noise -= noise.mean()  # exact zero mean shift
    tt3 = bb3 + noise
    res_unres = compute_split(bb3, bb3, tt3, tt3, n_draws=2000)
    assert res_unres.delta_gen.excludes_zero is False
    assert res_unres.delta_gen.direction is None
    assert res_unres.p.point is None
    assert res_unres.p_b.point is None
    assert res_unres.carrier_label is None
    assert res_unres.carrier_label_b is None
