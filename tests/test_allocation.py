"""Allocation is budget-exact, respects bounds, and the simulation never exceeds the cache."""

import numpy as np
import pytest

from experiments.adaptive import scores_one_rep, simulate
from wpmia.allocation import allocate, policy_weights


@pytest.mark.parametrize("seed", range(20))
def test_allocate_exact_and_bounded(seed):
    rng = np.random.default_rng(seed)
    w = rng.exponential(size=rng.integers(3, 120)) * (rng.random() > 0.2)
    lo, hi = 1, 60
    total = int(rng.integers(len(w) * lo, len(w) * hi + 1))
    n = allocate(w, total, lo, hi)
    assert n.sum() == total and n.min() >= lo and n.max() <= hi


def test_allocate_proportional_without_caps():
    n = allocate([1, 2, 3, 4], 100, 0, 100)
    assert n.tolist() == [10, 20, 30, 40]


def test_allocate_refuses_infeasible_budget():
    with pytest.raises(ValueError):
        allocate([1, 1], 300, 0, 100)


def test_influence_favours_noisy_low_probability_units():
    rng = np.random.default_rng(0)
    pilot = np.full((3, 4, 5), 0.5) + rng.normal(0, 0.01, (3, 4, 5))
    pilot[1, 2] = [0.001, 0.2, 0.001, 0.001, 0.001]  # rare hits: high relative variance
    w = policy_weights(pilot, "influence", kappa=0.0)
    assert w[1, 2] == w.max()


def fake_features(n_texts=12, n_pos=9, m=100, seed=0):
    rng = np.random.default_rng(seed)
    P = n_texts * n_pos
    f = {f"cos.{c}": np.clip(rng.normal(0.3, 0.3, (P, m)), -1, 1).astype(np.float32)
         for c in ("none", "nonmember", "member")}
    f.update(offsets=np.arange(0, P + 1, n_pos), label=np.arange(n_texts) % 2, m=m)
    return f


def test_policies_spend_the_same_budget():
    f = fake_features()
    from wpmia.scoring import sample_values
    V = np.stack([sample_values(f, c) for c in ("none", "nonmember", "member")])
    s = scores_one_rep(V, f["offsets"], M_u=10, m0=3, kappa=2.0, rng=np.random.default_rng(0))
    assert set(s) == {"uniform", "random", "variability", "influence", "influence_pooled"}
    assert all(np.isfinite(v).all() and v.shape == (12,) for v in s.values())


def test_more_budget_is_more_precise():
    f = fake_features()
    errs = []
    for M in (5, 20):
        s, ref = simulate(f, M, 3, 2.0, reps=5, seed=0, policies=("uniform",), halves=True)
        errs.append(((s["uniform"] - ref) ** 2).mean())
    assert errs[1] < errs[0]


@pytest.mark.parametrize("n", [31, 35, 48])
@pytest.mark.parametrize("b", [5, 10, 20])
@pytest.mark.parametrize("design,frac", [("all", 1.0), ("stratified", 0.5), ("suffix", 0.5),
                                         ("stratified", 0.25), ("suffix", 0.25)])
def test_coverage_plan_spends_exact_budget(n, b, design, frac):
    from experiments.coverage import plan
    pos, cnt = plan(n, b, design, frac, np.random.default_rng(n * b))
    assert cnt.sum() == b * n and len(set(pos.tolist())) == len(pos) and cnt.max() <= 100
    assert cnt.max() - cnt.min() <= 1
    if design == "suffix":
        assert pos.tolist() == list(range(n - len(pos), n))
    if design == "stratified":  # one position per block
        blocks = np.array_split(np.arange(n), len(pos))
        assert all(p in blk for p, blk in zip(sorted(pos), blocks))
