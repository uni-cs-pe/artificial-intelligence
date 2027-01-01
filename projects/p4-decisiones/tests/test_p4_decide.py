"""Pruebas públicas de P4."""

import itertools
import os

import numpy as np
import pytest

from mundo import City, Patrol, generate_city
from yanapay.decide import greedy_policy, policy_value, q_learning, q_value, value_iteration

SEED = int(os.environ.get("YANAPAY_SEED", "0"))


def patrol(seed, side=4, **options):
    city = generate_city(seed, side, side, damage=0.2)
    danger = np.random.default_rng(seed).choice(len(city) - 1, size=2, replace=False)
    return Patrol(city, goal=len(city) - 1, danger=frozenset(danger.tolist()), **options)


# 0 -> 1 (1 min), 0 -> 2 (2 min), 1 -> 3 y 2 -> 3 (1 min); la meta es 3. De 4 no se sale.
TOY = Patrol(City(positions=((0.0, 0.0),) * 5, streets=({1: 60.0, 2: 120.0}, {3: 60.0}, {3: 60.0}, {}, {})),
             goal=3, danger=frozenset({1}), slip=0.25, prize=10.0, penalty=4.0, gamma=0.5)
CASES = [patrol(SEED * 100 + i) for i in range(8)]
every_case = pytest.mark.parametrize("mdp", CASES, ids=lambda m: "caso")


def test_q_value_by_hand():
    v = np.array([0.0, 8.0, 6.0, 0.0, 0.0])
    # A 1: -1 - 4 + 0.5 * 8 = -1. A 2: -2 + 0.5 * 6 = 1.
    assert q_value(TOY, v, 0, 1) == pytest.approx(0.75 * -1 + 0.25 * 1)
    assert q_value(TOY, v, 0, 2) == pytest.approx(0.75 * 1 + 0.25 * -1)
    assert q_value(TOY, v, 1, 3) == pytest.approx(9)


def test_value_iteration_by_hand():
    v = value_iteration(TOY)
    np.testing.assert_allclose(v, [0.75 * 2.5 + 0.25 * -0.5, 9, 9, 0, 0], atol=1e-6)


@every_case
def test_optimal_values_satisfy_bellman(mdp):
    v = value_iteration(mdp)
    assert v[mdp.goal] == 0
    for s in mdp.states:
        best = max((sum(p * (r + mdp.gamma * v[n]) for p, n, r in mdp.transitions(s, a)) for a in mdp.actions(s)), default=0)
        assert v[s] == pytest.approx(best, abs=1e-6)


@every_case
def test_greedy_policy_is_optimal(mdp):
    v = value_iteration(mdp)
    policy = greedy_policy(mdp, v)
    assert set(policy) == {s for s in mdp.states if mdp.actions(s)}
    np.testing.assert_allclose(policy_value(mdp, policy), v, atol=1e-5)


def test_policy_value_matches_simulation():
    mdp = CASES[0]
    policy = {s: mdp.actions(s)[0] for s in mdp.states if mdp.actions(s)}
    v = np.zeros(len(mdp.states))
    for _ in range(2000):
        v = np.array([sum(p * (r + mdp.gamma * v[n]) for p, n, r in mdp.transitions(s, policy[s])) if s in policy else 0.0
                      for s in mdp.states])
    np.testing.assert_allclose(policy_value(mdp, policy), v, atol=1e-6)


def test_no_policy_is_better():
    mdp = patrol(SEED, side=2)
    states = [s for s in mdp.states if mdp.actions(s)]
    v = value_iteration(mdp)
    for choice in itertools.product(*(mdp.actions(s) for s in states)):
        assert np.all(policy_value(mdp, dict(zip(states, choice))) <= v + 1e-6)


class OnlyExperience:
    """La patrulla sin su modelo: solo se puede actuar y ver qué pasa."""

    def __init__(self, mdp):
        self._mdp, self.steps = mdp, 0
        self.states, self.gamma = mdp.states, mdp.gamma
        self.actions, self.is_terminal = mdp.actions, mdp.is_terminal

    def step(self, state, action, rng):
        self.steps += 1
        return self._mdp.step(state, action, rng)


@pytest.mark.parametrize("seed", range(4))
def test_q_learning_gets_close_to_the_optimum(seed):
    mdp = patrol(SEED * 100 + 50 + seed)
    hidden = OnlyExperience(mdp)
    q = q_learning(hidden, episodes=3000, seed=seed)
    assert hidden.steps > 0
    assert set(q) == {(s, a) for s in mdp.states for a in mdp.actions(s)}
    policy = {s: max(mdp.actions(s), key=lambda a: q[s, a]) for s in mdp.states if mdp.actions(s)}
    starts = list(policy)
    gap = value_iteration(mdp)[starts] - policy_value(mdp, policy)[starts]
    assert gap.mean() < 1.0, "en promedio, a menos de 1 punto del óptimo"


def test_q_learning_learns_values_and_not_only_the_order():
    mdp = patrol(SEED * 100 + 60)
    q, v = q_learning(OnlyExperience(mdp), episodes=4000, seed=1), value_iteration(mdp)
    off = [abs(max(q[s, a] for a in mdp.actions(s)) - v[s]) for s in mdp.states if mdp.actions(s)]
    assert np.median(off) < 1.5


def test_q_learning_is_reproducible():
    assert q_learning(TOY, 50, seed=3) == q_learning(TOY, 50, seed=3)
    assert q_learning(TOY, 0, seed=3) == {(0, 1): 0, (0, 2): 0, (1, 3): 0, (2, 3): 0}
