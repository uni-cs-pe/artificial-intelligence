"""Lo que afirman las secciones que amplían el capítulo."""

import itertools

import numpy as np
import pytest

from astar import astar, zero
from astar_trace import along, steps
from beam_trace import STACK, layers
from city_astar import SEED, endpoints, straight_line
from ida_trace import least_visits_in_pisco, rounds
from mundo import load_pisco, shake
from pancakes import beam_search, gap, ida_star, random_stack, successors
from reopen_cost import chain, count
from small_graph import GRAPH, H, consistent
from test_astar import exact_costs, random_graph
from ties import STRONG, WEAK, expanded, graph
from weaker import gap_ignoring, measure
from yesterday import many, yesterday
import reopen
import solved
import weighted


def at_goal(state):
    return state == "G"


@pytest.mark.parametrize("graph,h", [(GRAPH, H), (reopen.GRAPH, reopen.H), (weighted.GRAPH, weighted.H), (solved.GRAPH, solved.H)])
@pytest.mark.parametrize("weight,reopening", [(1, True), (1, False), (2, True)])
def test_steps_follow_astar(graph, h, weight, reopening):
    r = astar("S", at_goal, graph.get, h.get, weight=weight, reopen=reopening)
    run = steps(graph, h, weight=weight, reopening=reopening)
    assert [s.state for s in run if s.kind != "copia vieja"] == r.expanded and run[-1].g == r.cost


def test_f_along_a_path():
    assert along("SACEG", GRAPH, H) == [7, 8, 8, 9, 9]
    assert along("SABG", reopen.GRAPH, reopen.H) == [0, 5, 2, 5]


@pytest.mark.parametrize("seed", range(50))
def test_smallest_f_in_the_frontier_never_passes_the_optimum(seed):
    rng = np.random.default_rng(seed)
    graph = random_graph(rng)
    exact = exact_costs(graph, 6)
    if exact[0] == float("inf"):
        return
    h = {n: int(rng.integers(0, d + 1)) if d < float("inf") else 50 for n, d in exact.items()}
    assert all(s.priority <= exact[0] for s in steps(graph, h, 0, 6))
    r = astar(0, lambda s: s == 6, graph.get, h.get, weight=2)
    bound = weighted.lower_bound(r, 0, graph.get, h.get)
    assert bound <= exact[0] and r.cost <= 2 * bound


@pytest.mark.parametrize("k", [1, 3, 5, 7])
def test_reopening_can_be_exponential(k):
    graph, h = chain(k)
    exact = exact_costs(graph, "meta")
    assert all(h[n] <= exact[n] for n in graph)
    states, blind, informed, times = count(k)
    assert states == blind == 2 * k + 2 and times == 2**k and informed == 3 * 2**k - 1


def test_a_dominated_heuristic_can_expand_less():
    exact = exact_costs(graph(20), "G")
    for h in (WEAK, STRONG):
        assert all(h.get(a, 0) <= step + h.get(b, 0) for a, row in graph(20).items() for b, step in row)
        assert all(h.get(a, 0) <= exact[a] for a in exact)
    assert expanded(WEAK, 20) == 4 and expanded(STRONG, 20) == 24


def test_ignoring_pancakes_weakens_gap():
    for stack in itertools.permutations(range(1, 6)):
        values = [gap_ignoring(k)(stack) for k in range(6)]
        assert values[0] == gap(stack) and values == sorted(values, reverse=True)
        for k in range(6):
            assert all(gap_ignoring(k)(stack) <= 1 + gap_ignoring(k)(child) for child, _ in successors(stack))
    medians = [row[2] for row in measure(6)]
    assert medians == sorted(medians)


def test_yesterday_is_a_relaxation():
    before = load_pisco()
    _, goal = endpoints(before)
    h, line = yesterday(before, goal), straight_line(before, goal)
    for seed in (SEED, 0, 1):
        city = shake(before, seed)
        for a in range(0, len(city), 9):
            assert h(a) >= line(a) - 1e-9
            assert all(h(a) <= t + h(b) + 1e-9 for b, t in city.neighbors(a))
    assert all(b < a for a, b in many(before))


def test_weighted():
    assert consistent(weighted.GRAPH, weighted.H)
    a, b = (astar("S", at_goal, weighted.GRAPH.get, weighted.H.get, weight=w) for w in (1, 2))
    assert (a.cost, b.cost) == (9, 11) and b.path == list("SCG")
    assert weighted.lower_bound(b, "S", weighted.GRAPH.get, weighted.H.get) == 8
    for sure, real in weighted.certificates():
        assert real <= sure + 1e-9 and sure <= 1
    assert weighted.reopened() > 0  # 2h ya no es consistente


def test_ida_rounds():
    trace = rounds(GRAPH, H)
    visited = ["".join(e["path"][-1] for e in r["events"] if e["in"]) for r in trace]
    assert [r["limit"] for r in trace] == [7, 8, 9] and visited == ["S", "SAC", "SACEG"]
    path, total, times = ida_star("S", at_goal, GRAPH.get, H.get)
    assert path == list("SACEG") and total == 9 and times == 3
    values, visits = least_visits_in_pisco()
    assert values == 644 and visits == 643 * 644 // 2


def test_beam_layers():
    done = lambda s: gap(s) == 0
    for stack in [STACK, *(random_stack(6, seed) for seed in range(10))]:
        for width in (1, 2, 4):
            assert len(layers(stack, width)) == len(beam_search(stack, done, successors, gap, width))
    best = astar(STACK, done, successors, zero).cost
    assert [len(layers(STACK, w)) - 1 for w in (1, 2)] == [4, 3] and best == 3


def test_solved_exercises():
    assert consistent(solved.GRAPH, solved.H)
    run = steps(solved.GRAPH, solved.H)
    assert "".join(s.state for s in run) == "SBACDAG" and run[5].kind == "copia vieja" and run[-1].g == 14
    states = [(a, b) for a in solved.LANE for b in solved.LANE if a != b]
    for s in states:
        assert solved.ghosts(s) <= solved.true_cost(s)
        assert all(solved.ghosts(s) <= 1 + solved.ghosts(t) for t, _ in solved.two_trucks(s))
    assert solved.ghosts((1, 4)) == 3 and solved.true_cost((1, 4)) == 5 and solved.TO_4[1] + solved.TO_1[4] == 6
