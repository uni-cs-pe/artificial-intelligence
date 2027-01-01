import itertools

import numpy as np
import pytest

from astar import astar, greedy, zero
from city_astar import SEED, compare, endpoints, straight_line
from mundo import generate_city, load_pisco, shake
from pancakes import beam_search, gap, ida_star, random_stack, successors
from small_graph import GRAPH, H, consistent
import reopen


def random_graph(rng, n=7):
    return {a: [(b, int(rng.integers(0, 10))) for b in range(n) if a != b and rng.random() < 0.35] for a in range(n)}


def exact_costs(graph, goal):
    """Costo real a la meta desde cada nodo, relajando aristas hasta que nada cambie."""
    d = {n: float("inf") for n in graph}
    d[goal] = 0
    for _ in graph:
        for a in graph:
            for b, step in graph[a]:
                d[a] = min(d[a], step + d[b])
    return d


def test_small_graph_as_in_the_notes():
    goal = lambda s: s == "G"
    assert consistent(GRAPH, H)
    best = astar("S", goal, GRAPH.get, H.get)
    assert best.path == list("SACEG") and best.cost == 9 and best.expanded == list("SACEG")
    assert astar("S", goal, GRAPH.get, zero).expanded == list("SACDBEG")
    assert greedy("S", goal, GRAPH.get, H.get).cost == 12


def test_reopening_matters():
    goal = lambda s: s == "G"
    exact = exact_costs(reopen.GRAPH, "G")
    assert all(reopen.H[n] <= exact[n] for n in exact)
    assert astar("S", goal, reopen.GRAPH.get, reopen.H.get, reopen=False).cost == 6
    assert astar("S", goal, reopen.GRAPH.get, reopen.H.get).cost == 5


@pytest.mark.parametrize("seed", range(200))
def test_optimal_with_any_admissible_heuristic(seed):
    rng = np.random.default_rng(seed)
    graph = random_graph(rng)
    exact = exact_costs(graph, 6)
    h = {n: int(rng.integers(0, d + 1)) if d < float("inf") else 50 for n, d in exact.items()}
    assert astar(0, lambda s: s == 6, graph.get, h.get).cost == exact[0]
    for weight in (1.5, 3):
        assert astar(0, lambda s: s == 6, graph.get, h.get, weight=weight).cost <= weight * exact[0] or exact[0] == float("inf")


@pytest.mark.parametrize("seed", range(20))
def test_consistent_never_reopens(seed):
    city = generate_city(seed, 10, 10, damage=0.2)
    h = straight_line(city, 99)
    a = astar(0, lambda s: s == 99, city.neighbors, h)
    b = astar(0, lambda s: s == 99, city.neighbors, h, reopen=False)
    blind = astar(0, lambda s: s == 99, city.neighbors, zero)
    assert a.expanded == b.expanded and len(set(a.expanded)) == len(a.expanded)
    assert a.cost == pytest.approx(blind.cost) and len(a.expanded) <= len(blind.expanded)


def test_pisco_claims():
    for city in (load_pisco(), shake(load_pisco(), SEED)):
        _, goal = endpoints(city)
        h = straight_line(city, goal)
        assert all(h(a) <= t + h(b) + 1e-9 for a in range(len(city)) for b, t in city.neighbors(a))
        r = compare(city)
        assert r["A*"].cost == pytest.approx(r["Costo uniforme"].cost)
        assert r["A* con 2h"].cost <= 2 * r["A*"].cost
        assert city.route_time(r["A*"].path) == pytest.approx(r["A*"].cost)
    assert len(r["Costo uniforme"].expanded) == 1365  # el mismo número de la semana 1


def test_gap_is_consistent_and_methods_agree():
    for stack in itertools.permutations(range(1, 7)):
        assert all(gap(stack) <= 1 + gap(child) for child, _ in successors(stack))
        assert (gap(stack) == 0) == (stack == (1, 2, 3, 4, 5, 6))
    for seed in range(10):
        start = random_stack(6, seed)
        done = lambda s: gap(s) == 0
        best = astar(start, done, successors, zero)
        assert astar(start, done, successors, gap).cost == best.cost
        assert len(ida_star(start, done, successors, gap)[0]) == len(best.path)
        path = beam_search(start, done, successors, gap, 5)
        assert path is None or len(path) >= len(best.path)


def test_no_solution():
    graph = {"a": [("b", 1)], "b": [("a", 1)], "c": []}
    for method in (astar, greedy):
        r = method("a", lambda s: s == "c", graph.get, zero)
        assert r.path is None and r.cost == float("inf")
    assert ida_star("a", lambda s: s == "c", graph.get, zero)[0] is None
