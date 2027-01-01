import itertools

import numpy as np
import pytest

from city_search import SEED, compare, endpoints
from growth import bfs_nodes, deepening_nodes
from jugs import successors
from mundo import generate_city, load_pisco, shake
from search import bfs, dfs, iterative_deepening, path_cost, uniform_cost
from small_graph import GRAPH, early_goal


def run(method, graph, start, goal):
    return method(start, lambda s: s == goal, graph.get)


def test_small_graph_as_in_the_notes():
    assert run(bfs, GRAPH, "S", "G").path == list("SBG")
    assert run(dfs, GRAPH, "S", "G").path == list("SACDG")
    best = run(uniform_cost, GRAPH, "S", "G")
    assert best.path == list("SACEG") and best.cost == 9
    assert early_goal("S", "G") == (list("SACDG"), 11)


def shortest_by_force(graph, start, goal):
    others = [n for n in graph if n not in (start, goal)]
    costs = [float("inf")]
    for k in range(len(others) + 1):
        for middle in itertools.permutations(others, k):
            path = [start, *middle, goal]
            if all(b in dict(graph[a]) for a, b in zip(path, path[1:])):
                costs.append(path_cost(graph.get, path))
    return min(costs)


@pytest.mark.parametrize("seed", range(40))
def test_uniform_cost_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    graph = {a: [(b, int(rng.integers(0, 9))) for b in range(6) if a != b and rng.random() < 0.35] for a in range(6)}
    expected = shortest_by_force(graph, 0, 5)
    got = run(uniform_cost, graph, 0, 5)
    assert got.cost == expected and (got.path is None) == (expected == float("inf"))


@pytest.mark.parametrize("seed", range(10))
def test_bfs_and_deepening_use_the_fewest_steps(seed):
    city = generate_city(seed, 4, 4)
    a = bfs(0, lambda s: s == 15, city.neighbors)
    b = iterative_deepening(0, lambda s: s == 15, city.neighbors, limit=15)
    assert (a.path and len(a.path)) == (b.path and len(b.path))


def test_unreachable_goal():
    for method in (bfs, dfs, uniform_cost):
        r = run(method, {"a": [("b", 1)], "b": [], "c": []}, "a", "c")
        assert r.path is None and r.cost == float("inf")


def test_jugs():
    r = bfs((0, 0), lambda s: 4 in s, successors)
    assert len(r.path) - 1 == 6
    assert len(bfs((0, 0), lambda s: False, successors).expanded) == 16


def test_city_claims():
    for city in (load_pisco(), shake(load_pisco(), SEED)):
        r = compare(city)
        assert r["Costo uniforme"].cost <= min(r["BFS"].cost, r["DFS"].cost)
        assert len(r["BFS"].path) <= min(len(r["Costo uniforme"].path), len(r["DFS"].path))
        for x in r.values():
            assert city.route_time(x.path) == pytest.approx(x.cost)
            assert (x.path[0], x.path[-1]) == endpoints(city)


def test_growth():
    assert bfs_nodes(10, 5) == 111_111 and deepening_nodes(10, 5) == 123_456
