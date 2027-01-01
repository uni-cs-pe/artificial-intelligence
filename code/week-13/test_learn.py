import numpy as np
import pytest

from chain import walk
from cliff import path, ravine
from exploration import corridor, success
from learn import GAMMA, epsilon_greedy, learn_model, q_learning, sarsa, td_values
from shaping import field, learn, naive, potential
from world import World, exact_q, policy_value


def test_act_follows_the_model():
    world, rng = World(), np.random.default_rng(1)
    P, r = world.model()
    assert np.allclose(P.sum(axis=2), 1)
    s, a, n = 5, 0, 20000
    count, total = np.zeros(len(world)), 0.0
    for _ in range(n):
        world.restart(s)
        reward, finished = world.act(a, rng)
        count[world.state] += 1
        total += reward
        assert finished == world.ends[world.state]
    assert np.abs(count / n - P[a, s]).max() < 0.015
    assert total / n == pytest.approx(r[a, s], abs=0.25)


def test_exact_q_solves_bellman():
    world = World()
    Q, (P, r) = exact_q(world, GAMMA), world.model()
    assert np.allclose(Q.T, r + GAMMA * P @ Q.max(axis=1))
    assert policy_value(world, Q.argmax(axis=1), GAMMA) == pytest.approx(Q[world.start].max())


def test_epsilon_greedy_frequencies():
    rng, row = np.random.default_rng(2), np.array([0.0, 3.0, 1.0, 3.0])
    picks = np.bincount([epsilon_greedy(row, 0.2, rng) for _ in range(20000)], minlength=4) / 20000
    assert np.abs(picks - [0.05, 0.45, 0.05, 0.45]).max() < 0.015


def test_chain_by_hand():
    rows = walk(40)
    assert np.allclose(rows[8][4][:3], [-0.2, 3.625, 8.75])
    assert np.allclose(rows[-1][4][:3], [6.2, 8, 10], atol=1e-3)


@pytest.mark.parametrize("seed", range(5))
def test_q_learning_with_decreasing_eta_gets_close(seed):
    world = World()
    Q, _ = q_learning(world, 3000, np.random.default_rng(seed), eta=None, epsilon=0.3)
    exact = exact_q(world, GAMMA)
    assert abs(Q[world.start].max() - exact[world.start].max()) < 0.7
    assert policy_value(world, Q.argmax(axis=1), GAMMA) > exact[world.start].max() - 1


def test_deterministic_world_with_eta_one_is_exact():
    """Sin azar en el mundo, eta = 1 y todo par visitado muchas veces: llega al valor exacto."""
    world = World(slip=0.0)
    Q, _ = q_learning(world, 3000, np.random.default_rng(0), eta=1.0, epsilon=1.0)
    ends = np.array(world.ends)
    assert np.allclose(Q[~ends], exact_q(world, GAMMA)[~ends])


def test_td_and_model():
    world = World()
    best = exact_q(world, GAMMA)
    V = td_values(world, best.argmax(axis=1), 3000, np.random.default_rng(0), eta=0.02)
    assert abs(V[world.start] - best[world.start].max()) < 0.8
    Q = learn_model(world, 40000, np.random.default_rng(0))
    assert np.abs(Q - best)[world.start].max() < 1


def test_cliff_story():
    world = ravine()
    short, _ = q_learning(world, 1000, np.random.default_rng(0))
    safe, _ = sarsa(world, 1000, np.random.default_rng(0))
    assert len(path(world, short.argmax(axis=1))) < len(path(world, safe.argmax(axis=1)))


def test_exploration_and_shaping():
    assert success(corridor(), 0.0, 100, 10) == 0 and success(corridor(), 0.4, 1000, 10) == 1
    world = field()
    loop, good = (policy_value(world, learn(world, make(world), 300, np.random.default_rng(0)).argmax(axis=1), GAMMA)
                  for make in (naive, potential))
    assert good > 9 and loop < 6


def test_potential_cancels_along_any_path():
    """La suma descontada del premio solo depende de dónde se empezó."""
    world, rng = field(), np.random.default_rng(4)
    extra = potential(world)
    for _ in range(20):
        s, total, weight, finished = world.restart(), 0.0, 1.0, False
        while not finished:
            _, finished = world.act(int(rng.integers(4)), rng)
            total += weight * extra(s, world.state, finished)
            weight *= GAMMA
            s = world.state
        assert total == pytest.approx(9)  # -F(inicio): la distancia inicial
