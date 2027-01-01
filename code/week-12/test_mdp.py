import itertools

import numpy as np
import pytest

from convergence import errors, random_map
from grid import GAMMA, make_grid
from mdp import MDP, evaluate, in_place_sweep, policy_iteration, q_values, value_iteration
from pump import pump
from rewards import TRAP, arrival
from utility import BRIDGE, SAFE, ask_first, expected, linear, urgent


def random_mdp(seed, actions=2, states=4):
    rng = np.random.default_rng(seed)
    P = rng.random((actions, states, states)) * (rng.random((actions, states, states)) < 0.6) + 1e-3
    return MDP(P / P.sum(axis=2, keepdims=True), rng.normal(size=P.shape))


@pytest.mark.parametrize("seed", range(25))
def test_both_methods_match_every_policy(seed):
    """La fuerza bruta evalúa las 2^4 políticas; la mejor lo es en todos los estados a la vez."""
    mdp, gamma = random_mdp(seed), 0.8
    values = np.array([evaluate(mdp, np.array(p), gamma) for p in itertools.product(range(2), repeat=4)])
    best = values.max(axis=0)
    assert (np.abs(values - best).max(axis=1) < 1e-9).any()
    assert np.allclose(value_iteration(mdp, gamma, 1e-6)[0], best, atol=1e-6, rtol=0)
    assert np.allclose(policy_iteration(mdp, gamma)[1], best)


@pytest.mark.parametrize("seed", range(25))
def test_contraction(seed):
    mdp, rng = random_mdp(seed), np.random.default_rng(100 + seed)
    U, W = rng.normal(size=(2, 4)) * 10
    apart = np.abs(q_values(mdp, U, 0.7).max(axis=0) - q_values(mdp, W, 0.7).max(axis=0)).max()
    assert apart <= 0.7 * np.abs(U - W).max() + 1e-12


@pytest.mark.parametrize("seed", range(10))
def test_policy_iteration_only_improves(seed):
    mdp = make_grid(random_map(seed, 6, 6)).mdp
    values = [evaluate(mdp, p, 0.9) for p in policy_iteration(mdp, 0.9)[2]]
    for a, b in itertools.pairwise(values):
        assert (b >= a - 1e-9).all() and (b > a + 1e-9).any()


def test_evaluate_matches_a_long_sum():
    mdp, policy = pump(), np.array([0, 1, 1])
    V = np.zeros(3)
    for _ in range(400):
        V = q_values(mdp, V, GAMMA)[policy, np.arange(3)]
    assert np.allclose(V, evaluate(mdp, policy, GAMMA))


def test_pump_by_hand():
    _, history = value_iteration(pump(), 0.9)
    assert np.allclose(history[2], [17.92, 8.7, 0]) and np.allclose(history[3][2], 1.128)
    assert list(policy_iteration(pump(), 0.9)[0]) == [0, 1, 1]
    assert list(policy_iteration(pump(), 0.5)[0]) == [0, 0, 0]


def test_errors_respect_the_bound():
    sync, same = errors(make_grid().mdp, GAMMA, 40)
    for k in range(41):
        assert max(sync[k], same[k]) <= sync[0] * GAMMA**k + 1e-9
    assert np.abs(in_place_sweep(pump(), np.zeros(3), 0.9) - [10, 7, 0]).max() < 1e-9


def test_rewards_shape_behaviour():
    lazy = make_grid(step=1.5)
    policy = policy_iteration(lazy.mdp, GAMMA)[0]
    assert arrival(lazy.mdp, policy, lazy.index("I"), lazy.index("H")) < 1e-9
    trap = make_grid(TRAP, bonus={"P": 5})
    policy = policy_iteration(trap.mdp, GAMMA)[0]
    assert arrival(trap.mdp, policy, trap.index("I"), trap.index("H")) < 0.6


def test_utility():
    assert expected(BRIDGE) < expected(SAFE)
    assert expected(BRIDGE, linear) > expected(SAFE, linear)
    assert expected(BRIDGE, urgent) < expected(SAFE, urgent)
    for u in (linear, urgent):
        assert ask_first(u) >= max(expected(SAFE, u), expected(BRIDGE, u))
