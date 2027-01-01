from collections import deque

import numpy as np
import pytest

from city_plan import SEED, build, sites
from deliveries import small
from mundo import load_pisco, shake
from planning import (INF, Action, Problem, applicable, astar, execute, h_add, h_max, h_plus, h_zero, relax,
                      result)

FACTS = "abcdefg"


def random_problem(seed):
    rng = np.random.default_rng(seed)

    def some(k):
        return frozenset(str(x) for x in rng.choice(list(FACTS), size=int(rng.integers(1, k + 1)), replace=False))

    actions = tuple(Action(f"a{i}", some(2), some(2), some(2), int(rng.integers(1, 5))) for i in range(10))
    return Problem(some(2), some(3), actions)


def true_costs(problem):
    """Costo exacto hasta la meta desde cada estado alcanzable: relajar hasta que nada cambie."""
    states, queue = {problem.start}, deque([problem.start])
    while queue:
        s = queue.popleft()
        for a in problem.actions:
            if applicable(s, a) and result(s, a) not in states:
                states.add(result(s, a))
                queue.append(result(s, a))
    cost = {s: 0 if problem.goal <= s else INF for s in states}
    for _ in states:
        for s in states:
            for a in problem.actions:
                if applicable(s, a):
                    cost[s] = min(cost[s], a.cost + cost[result(s, a)])
    return cost


@pytest.mark.parametrize("seed", range(40))
def test_astar_and_heuristics(seed):
    problem = random_problem(seed)
    exact = true_costs(problem)
    for h in (h_zero, h_max, h_plus):
        plan = astar(problem, h)
        assert plan.cost == exact[problem.start]
        if plan.steps is not None:
            assert problem.goal <= execute(problem.start, plan.steps)
            assert sum(a.cost for a in plan.steps) == plan.cost
    for s in exact:
        assert h_max(s, problem) <= h_plus(s, problem) <= exact[s]          # admisibles
        for a in problem.actions:
            if applicable(s, a):
                for h in (h_max, h_plus):                                   # consistentes
                    assert h(s, problem) <= a.cost + h(result(s, a), problem)


def test_relaxing_only_adds_facts():
    problem = small()
    steps = astar(problem).steps
    real = relaxed = problem.start
    free = {a.name: a for a in relax(problem).actions}
    for a in steps:
        real, relaxed = result(real, a), result(relaxed, free[a.name])
        assert real <= relaxed


def test_small_delivery():
    problem = small()
    values = [h(problem.start, problem) for h in (h_max, h_plus, h_add)]
    assert values == [3, 6, 8] and astar(problem).cost == 7


def test_impossible_action_is_reported():
    problem = small()
    with pytest.raises(ValueError):
        execute(problem.start, [a for a in problem.actions if a.name == "cargar(agua,almacen)"])


def test_city_plan():
    city = shake(load_pisco(), SEED)
    assert len(sites(city)) == 6
    for seed in range(3):
        problem = build(city, seed)
        a, b = astar(problem), astar(problem, h_max)
        assert a.cost == b.cost and b.expanded < a.expanded
        assert problem.goal <= execute(problem.start, b.steps)
