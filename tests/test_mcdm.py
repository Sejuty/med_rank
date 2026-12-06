import numpy as np
import pytest

from medrank.mcdm import topsis as T
from medrank.mcdm.constraints import feasible
from medrank.mcdm.method_agreement import borda, promethee, vikor
from medrank.mcdm.smaa import rank_draws, ranks


# The published-example self-tests copied from human_ai.
def test_crisp_car_example():
    T._check_crisp_car_example()


def test_fuzzy_hiring_example():
    T._check_fuzzy_hiring_example()


def test_properties():
    T._check_properties()


DIRS = [T.COST, T.COST, T.BENEFIT, T.COST]
BOUNDS = [(0, 0.6), (0, 0.1), (0.6, 1.0), (0, 10)]


def test_bounds_ideal_and_anti_ideal():
    x = np.array([[0.0, 0.0, 1.0, 0.0],      # best possible everywhere
                  [0.6, 0.1, 0.6, 10.0],     # worst possible everywhere
                  [0.3, 0.05, 0.8, 5.0]])    # exactly halfway
    cc = T.topsis_bounds(x, [1, 1, 1, 1], BOUNDS, DIRS)["closeness"]
    assert np.allclose(cc, [1.0, 0.0, 0.5])


def test_bounds_no_rank_reversal():
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.uniform(0, .6, 6), rng.uniform(0, .1, 6),
                         rng.uniform(.6, 1, 6), rng.uniform(0, 10, 6)])
    w = [0.4, 0.1, 0.3, 0.2]
    full = T.topsis_bounds(x, w, BOUNDS, DIRS)["closeness"]
    part = T.topsis_bounds(x[[0, 2, 4]], w, BOUNDS, DIRS)["closeness"]
    assert np.allclose(full[[0, 2, 4]], part)   # removing options changes nothing


def test_bounds_batch_matches_single():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, (50, 5, 4)) * np.array([.6, .1, .4, 10]) + np.array([0, 0, .6, 0])
    w = rng.dirichlet(np.ones(4), 50)
    batch = T.topsis_bounds_batch(x, w, BOUNDS, DIRS)
    for i in (0, 17, 49):
        assert np.allclose(batch[i], T.topsis_bounds(x[i], w[i], BOUNDS, DIRS)["closeness"])


def test_feasible_benefit_and_cost():
    x = np.array([[0.1, 0.02, 0.90, 1.0], [0.1, 0.02, 0.80, 1.0]])
    crit = ["fpr", "ece_sweep", "worst_group_sens", "ms"]
    assert feasible(x, crit, DIRS, {"worst_group_sens": 0.85}).tolist() == [True, False]
    assert feasible(x, crit, DIRS, {"fpr": 0.05}).tolist() == [False, False]


def test_smaa_infeasible_ranked_last():
    class Dec:
        criteria = ["fpr", "ece_sweep", "worst_group_sens", "ms"]
        directions, bounds = DIRS, BOUNDS
    # Option 0 is best on everything but fails the hard rule.
    x = np.array([[[0.0, 0.0, 0.84, 0.0], [0.5, 0.09, 0.9, 9.0]]])
    r, ok = rank_draws(x, np.array([.25] * 4), Dec, {"worst_group_sens": 0.85})
    assert ok.tolist() == [[False, True]]
    assert r.tolist() == [[1, 0]]


def test_ranks():
    assert ranks(np.array([[0.2, 0.9, 0.5]])).tolist() == [[2, 0, 1]]


def test_other_methods_agree_on_dominance():
    x = np.array([[0.1, 0.01, 0.95, 1.0], [0.3, 0.05, 0.80, 5.0], [0.5, 0.09, 0.70, 9.0]])
    is_b = np.array(DIRS) == T.BENEFIT
    w = np.full(4, 0.25)
    for f in (vikor, promethee, borda):
        assert np.argmax(f(x, w, is_b)) == 0
        assert np.argmin(f(x, w, is_b)) == 2


def test_bad_bounds():
    with pytest.raises(ValueError):
        T.oriented(np.zeros((1, 1)), [(1, 1)], [T.COST])
