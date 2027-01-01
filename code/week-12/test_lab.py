"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

from convergence import random_map
from grid import make_grid
from mdp import MDP, policy_iteration

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "deadline.py").exists() else "lab"


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_deadline", HERE / folder / "deadline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)


def random_mdp(seed, actions=2, states=3):
    rng = np.random.default_rng(seed)
    P = rng.random((actions, states, states)) + 0.01
    return MDP(P / P.sum(axis=2, keepdims=True), rng.normal(size=P.shape)), rng.normal(size=states)


def play(mdp, plan, final):
    """El valor de una política que fija una acción por estado y por paso restante."""
    V = final
    for actions in plan:  # de 1 paso restante hacia arriba
        V = np.array([mdp.P[a, s] @ (mdp.R[a, s] + V) for s, a in enumerate(actions)])
    return V


@pytest.mark.parametrize("seed", range(8))
def test_finite_horizon_matches_every_plan(seed):
    mdp, final = random_mdp(seed)
    V, policy = lab.finite_horizon(mdp, 3, final)
    choices = list(itertools.product(range(2), repeat=3))
    best = np.max([play(mdp, plan, final) for plan in itertools.product(choices, repeat=3)], axis=0)
    assert V.shape == policy.shape == (4, 3)
    assert np.allclose(V[0], final) and np.allclose(V[3], best)
    assert (policy[0] == -1).all() and np.allclose(play(mdp, policy[1:], final), V[3])


def test_arrival_does_not_need_to_stop_at_the_goal():
    """Pasar por la meta y seguir de largo también cuenta como llegar."""
    P = np.array([[[0, 1, 0], [0, 0, 1], [0, 0, 1.0]]])
    mdp = MDP(P, np.full_like(P, -3))
    problem, final = lab.arrival_problem(mdp, [1])
    V, _ = lab.finite_horizon(problem, 2, final)
    assert V[:, 0].tolist() == [0, 1, 1] and V[:, 2].tolist() == [0, 0, 0]
    assert (mdp.P == P).all() and P[0, 1, 2] == 1


@pytest.mark.parametrize("seed", range(6))
def test_arrival_probability_by_walking_the_chain(seed):
    mdp, _ = random_mdp(seed, states=4)
    problem, final = lab.arrival_problem(mdp, [2, 3])
    V, policy = lab.finite_horizon(problem, 5, final)
    for start in (0, 1):
        away = np.eye(4)[start]
        for left in range(5, 0, -1):  # probabilidad de no haber llegado todavía
            step = np.zeros(4)
            for s in (0, 1):
                step += away[s] * mdp.P[policy[left, s], s]
            step[[2, 3]] = 0
            away = step
        assert V[5, start] == pytest.approx(1 - away.sum())
    assert (np.diff(V, axis=0) >= -1e-12).all() and V.max() <= 1 + 1e-12


def test_simulate_uses_the_steps_left():
    # La acción 1 avanza y la 0 se queda; solo se avanza cuando quedan 2 pasos.
    stay, go = np.eye(3), np.array([[0, 1, 0], [0, 0, 1], [0, 0, 1.0]])
    mdp = MDP(np.array([stay, go]), np.zeros((2, 3, 3)))
    policy = np.array([[-1] * 3, [0] * 3, [1] * 3, [0] * 3])
    assert list(lab.simulate(mdp, policy, 0, np.random.default_rng(0))) == [0, 0, 1, 1]


def test_simulate_agrees_with_the_value():
    grid = make_grid()
    problem, final = lab.arrival_problem(grid.mdp, [grid.index("H")])
    V, policy = lab.finite_horizon(problem, 7, final)
    start, rng = grid.index("I"), np.random.default_rng(3)
    ends = [lab.simulate(problem, policy, start, rng)[-1] == grid.index("H") for _ in range(3000)]
    assert abs(np.mean(ends) - V[7, start]) < 0.04  # más de 4 desviaciones estándar


@pytest.mark.parametrize("sweeps", (1, 3, 20))
@pytest.mark.parametrize("seed", range(5))
def test_modified_policy_iteration(seed, sweeps):
    mdp = make_grid(random_map(seed, 6, 6)).mdp
    policy, V, rounds = lab.modified_policy_iteration(mdp, 0.9, sweeps)
    assert np.allclose(V, policy_iteration(mdp, 0.9)[1], atol=1e-6, rtol=0)
    if sweeps == 20:
        assert rounds < lab.modified_policy_iteration(mdp, 0.9, 1)[2] / 3


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
def test_starter_is_unfinished():
    starter = load("lab")
    mdp, final = random_mdp(0)
    with pytest.raises(NotImplementedError):
        starter.finite_horizon(mdp, 2, final)
