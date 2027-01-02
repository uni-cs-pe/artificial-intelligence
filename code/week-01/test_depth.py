"""Lo que afirman las secciones que amplían el capítulo."""

import math

import pytest

import jugs
import reflex
from city_depth import dfs_minutes, expansion_costs
from city_search import SEED, endpoints
from limits import Enough, capped, double_or_minus_one, halves, one_avenue
from memory import bytes_per_state, frontier_trace, largest_frontier
from mundo import load_pisco, shake
from search import bfs, dfs, uniform_cost
from small_graph import GRAPH
from solved import STREETS, jugs_of, trace, two_trucks
from tree import grid, path_layers, state_layers, tree_layers
from turns import corner_only, with_heading


def test_reflex_loops_and_planners_arrive():
    walk = reflex.reflex_grid()
    assert reflex.HOSPITAL not in walk and walk[12] == reflex.START and len(walk) == 14
    found = [f(reflex.START, lambda s: s == reflex.HOSPITAL, reflex.successors) for f in (bfs, uniform_cost)]
    assert [(len(r.path) - 1, r.cost) for r in found] == [(4, 8), (6, 6)]


def test_reflex_never_arrives_in_pisco():
    for seed in range(30):
        city = shake(load_pisco(), seed)
        assert not reflex.reflex_city(city, *endpoints(city))[0]


def test_turns_need_the_heading():
    r = uniform_cost(("S", None), lambda s: s[0] == "G", with_heading)
    assert r.cost == 8 and [c for c, _ in r.path] == list("SBXG")
    assert corner_only()["G"][0] == 10 and corner_only()["X"][0] == 5


def test_tree_counts():
    assert sum(tree_layers("S", GRAPH.get, 6)) == 11
    assert tree_layers((0, 0), grid, 6) == [4**d for d in range(7)]
    assert state_layers((0, 0), grid, 6) == [1] + [4 * d for d in range(1, 7)]
    assert path_layers((0, 0), grid, 4) == [1, 4, 12, 36, 100]
    assert sum(state_layers((0, 0), jugs.successors, 9)) == 16


@pytest.mark.parametrize("b,d", [(2, 3), (2, 7), (3, 5), (5, 4)])
def test_largest_frontier(b, d):
    assert largest_frontier(b, d, False) == b**d
    assert largest_frontier(b, d, True) == d * (b - 1) + 1
    for last_in in (False, True):
        steps = frontier_trace(b, d, last_in)
        assert max(len(f) for _, f in steps) == largest_frontier(b, d, last_in)
        assert len(steps) == sum(b**i for i in range(d + 1))


def test_bytes_per_state():
    assert 100 < bytes_per_state(50_000) < 300


def test_infinite_spaces():
    assert len(bfs(1, lambda n: n == 11, double_or_minus_one).path) == 7
    successors, seen = capped(double_or_minus_one, 500)
    with pytest.raises(Enough):
        dfs(1, lambda n: n == 11, successors)
    assert seen == [2**i for i in range(500)]
    successors, seen = capped(halves, 40)
    with pytest.raises(Enough):
        uniform_cost(0, lambda s: s == "meta", successors)
    assert seen == list(range(40))
    a, b = (f((0, 0), lambda s: s == "meta", one_avenue) for f in (bfs, uniform_cost))
    assert a.cost == b.cost == 12 and len(a.expanded) == 6 and len(b.expanded) == 266


def test_city_depth():
    city = shake(load_pisco(), SEED)
    nodes, costs = expansion_costs(city)
    start, goal = endpoints(city)
    assert costs == sorted(costs) and nodes[-1] == goal
    assert costs[-1] == pytest.approx(uniform_cost(start, lambda s: s == goal, city.neighbors).cost)
    times = [dfs_minutes(city, seed) for seed in range(30)]
    assert min(times) > costs[-1] / 60 and max(times) > 10 * min(times)


def test_solved_exercises():
    assert len(bfs((1, 4), lambda s: s == (4, 1), two_trucks).path) == 6
    rows, pushed = trace(STREETS, "S", "G")
    r = uniform_cost("S", lambda s: s == "G", STREETS.get)
    assert r.path == list("SBACDG") and r.cost == rows[-1][1] == 8 and pushed == 10
    assert [s for s, _, old, _ in rows if not old] == r.expanded
    dry = bfs((0, 0), lambda s: 5 in s, jugs_of(4, 6))
    assert dry.path is None and all(x % 2 == 0 for s in dry.expanded for x in s)


def test_rubik_positions():
    assert math.factorial(8) * 3**7 * (math.factorial(12) // 2) * 2**11 == 43_252_003_274_489_856_000
