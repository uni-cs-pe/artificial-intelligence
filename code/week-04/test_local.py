from itertools import product

import numpy as np
import pytest

from camps import Camps
from landscape import COSTS, boltzmann, descent, visits
from local import anneal, descend, genetic, random_search, restarts, run
from mundo import generate_city
from queens import Queens, Swaps


def attacks(rows):
    n = len(rows)
    return sum(rows[a] == rows[b] or abs(rows[a] - rows[b]) == b - a for a in range(n) for b in range(a + 1, n))


@pytest.mark.parametrize("problem", [Queens(6), Swaps(6)])
def test_queens_cost_and_neighbors(problem):
    rng = np.random.default_rng(0)
    for _ in range(50):
        rows = problem.random(rng)
        assert problem.cost(rows) == attacks(rows)
        around = problem.neighbors(rows)
        assert len(set(around)) == len(around) and rows not in around
    assert problem.random_neighbor(rows, rng) in problem.neighbors(rows)


def test_descent_ends_in_a_local_minimum():
    problem = Queens(8)
    for seed in range(20):
        state, value = descend(problem, problem.cost, np.random.default_rng(seed))
        assert value == problem.cost(state) <= min(map(problem.cost, problem.neighbors(state)))


@pytest.mark.parametrize("method,options", [
    (random_search, {}), (restarts, {}), (restarts, {"sideways": 5}), (anneal, {"hot": 1.0, "cold": 0.1}),
    (genetic, {"size": 10}), (genetic, {"size": 10, "crossover": False})])
def test_every_method_respects_the_budget_and_the_seed(method, options):
    a = run(method, Queens(10), 500, 3, goal=0, **options)
    b = run(method, Queens(10), 500, 3, goal=0, **options)
    assert a.best == b.best and a.used == b.used <= 500
    assert a.best_cost == Queens(10).cost(a.best)
    assert a.used == 500 or a.best_cost == 0


def test_camps_against_brute_force():
    problem = Camps(generate_city(1, 4, 4), count=2)
    best = min(problem.cost(s) for s in product(range(16), repeat=2))
    assert run(anneal, problem, 2_000, 0, hot=20.0, cold=0.2).best_cost == pytest.approx(best)
    assert run(restarts, problem, 2_000, 0).best_cost == pytest.approx(best)


def test_landscape():
    assert [descent(s) for s in range(12)] == [1, 1, 1, 3, 6, 6, 6, 6, 6, 10, 10, 10]
    for t in (1, 4):
        assert np.abs(visits(t, 200_000, 0) - boltzmann(t)).max() < 0.03
    assert boltzmann(0.1).argmax() == COSTS.index(min(COSTS))
