"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from learn import GAMMA, epsilon_greedy
from world import World, exact_q, policy_value

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "generalize.py").exists() else "lab"


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_generalize", HERE / folder / "generalize.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)


@pytest.mark.parametrize("row", ([1, 2, 0, 0], [3, 3, 1, 0], [0, 0, 0, 0]))
@pytest.mark.parametrize("epsilon", (0.0, 0.3, 1.0))
def test_probabilities_match_the_frequencies(row, epsilon):
    row, rng = np.array(row, dtype=float), np.random.default_rng(5)
    p = lab.action_probabilities(row, epsilon)
    assert p.shape == (4,) and p.sum() == pytest.approx(1)
    seen = np.bincount([epsilon_greedy(row, epsilon, rng) for _ in range(8000)], minlength=4) / 8000
    assert np.abs(seen - p).max() < 0.03


def exact_epsilon_q(world, epsilon):
    """El valor de actuar siempre con epsilon-greedy, calculado con el modelo."""
    P, r = world.model()
    Q = np.zeros((len(world), 4))
    for _ in range(3000):
        greedy = Q == Q.max(axis=1, keepdims=True)
        p = epsilon / 4 + (1 - epsilon) * greedy / greedy.sum(axis=1, keepdims=True)
        Q = (r + GAMMA * P @ (p * Q).sum(axis=1)).T
    return Q


def test_expected_sarsa_learns_the_value_of_exploring():
    # Un pasillo sin desvíos: con eta chico queda cerca del valor exacto.
    world = World(("I..H",), {"H": 10.0}, slip=0.0)
    Q = lab.expected_sarsa(world, 6000, np.random.default_rng(0), eta=0.05, epsilon=0.4)
    exact = exact_epsilon_q(world, 0.4)
    assert np.abs(Q[:3] - exact[:3]).max() < 0.5
    assert exact_q(world, GAMMA)[0].max() - Q[0].max() > 0.5, "ese es el objetivo de Q-learning"
    assert (Q[3] == 0).all(), "la celda final no se actualiza"


def test_expected_sarsa_learns_a_good_policy():
    world = World()
    best = exact_q(world, GAMMA)[world.start].max()
    values = [policy_value(world, lab.expected_sarsa(world, 500, np.random.default_rng(s)).argmax(axis=1), GAMMA) for s in range(10)]
    assert np.median(values) > best - 1.5


def test_a_cut_episode_is_not_a_finished_one():
    """Sin salida posible, el valor es el de caminar para siempre: -1 / (1 - gamma) = -20."""
    world = World(("I.",), {"H": 0.0}, slip=0.0)
    Q = lab.expected_sarsa(world, 60, np.random.default_rng(0), eta=0.5)
    assert np.allclose(Q, -20, atol=0.5)


def test_experiment_scores_each_run_without_exploring():
    world, etas, epsilons, seeds = World(), [0.1, 0.5], [0.05, 0.2, 0.5], [3, 8]
    values = lab.experiment(world, etas, epsilons, seeds, 30)
    assert values.shape == (2, 3, 2)
    for i, j, k in ((0, 0, 0), (1, 2, 1), (0, 1, 1)):
        Q = lab.expected_sarsa(world, 30, np.random.default_rng(seeds[k]), etas[i], epsilons[j])
        assert values[i, j, k] == pytest.approx(policy_value(world, Q.argmax(axis=1), GAMMA))


@pytest.mark.parametrize("seed", range(5))
def test_linear_update_with_one_feature_per_state_is_the_table(seed):
    rng, n = np.random.default_rng(seed), 5
    Q, X = rng.normal(size=(n, 4)), np.eye(n)
    W = Q.T.copy()
    for _ in range(50):
        s, t, a = int(rng.integers(n)), int(rng.integers(n)), int(rng.integers(4))
        reward, finished = float(rng.normal()), bool(rng.random() < 0.3)
        Q[s, a] += 0.3 * (reward + (0 if finished else GAMMA * Q[t].max()) - Q[s, a])
        assert lab.linear_update(W, X[s], a, reward, X[t], finished, 0.3) is None
        assert np.allclose(W.T, Q)


def test_linear_update_scales_with_the_features():
    W = np.zeros((4, 2))
    lab.linear_update(W, np.array([1.0, 3.0]), 2, 10.0, np.array([1.0, 0.0]), True, 0.1)
    assert np.allclose(W, [[0, 0], [0, 0], [1, 3], [0, 0]])


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
def test_starter_is_unfinished():
    with pytest.raises(NotImplementedError):
        load("lab").action_probabilities(np.zeros(4), 0.1)
