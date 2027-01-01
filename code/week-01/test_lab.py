"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
from pathlib import Path

import pytest

from mundo import generate_city
from search import bfs, uniform_cost

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "rescue.py").exists() else "lab"


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_rescue", HERE / folder / "rescue.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)
GRAPH = {"S": [("A", 2), ("B", 6)], "A": [("C", 2), ("D", 7)], "B": [("G", 6)],
         "C": [("D", 1), ("E", 2)], "D": [("G", 6)], "E": [("G", 3)], "G": []}
NAMES = ["Queue", "Stack", "PriorityQueue"]


def solve(name, graph=GRAPH, start="S", goal="G"):
    return lab.search(start, lambda s: s == goal, graph.get, getattr(lab, name)())


def drain(frontier):
    out = []
    while len(frontier):
        out.append(frontier.pop())
    return out


def test_stack():
    s = lab.Stack()
    for item, cost in (("a", 3), ("b", 1), ("c", 2)):
        s.push(item, cost)
    assert len(s) == 3 and drain(s) == [("c", 2), ("b", 1), ("a", 3)]


def test_priority_queue_breaks_ties_without_comparing_items():
    q = lab.PriorityQueue()
    first, second = object(), object()
    q.push("caro", 9)
    q.push(first, 1)
    q.push(second, 1)
    assert len(q) == 3 and [item for item, _ in drain(q)] == [first, second, "caro"]


def test_queue_gives_fewest_steps():
    path, cost, _ = solve("Queue")
    assert path == ["S", "B", "G"] and cost == 12


def test_priority_queue_gives_lowest_cost():
    path, cost, _ = solve("PriorityQueue")
    assert path == ["S", "A", "C", "E", "G"] and cost == 9, "¿comprueban la meta al sacar el estado?"


@pytest.mark.parametrize("name", NAMES)
def test_every_frontier(name):
    path, cost, expanded = solve(name)
    assert path[0] == "S" and path[-1] == "G" and len(expanded) == len(set(expanded))
    assert cost == sum(dict(GRAPH[a])[b] for a, b in zip(path, path[1:]))
    assert solve(name, start="G")[:2] == (["G"], 0)
    path, cost, _ = solve(name, {"a": [("b", 1)], "b": [("a", 1)], "c": []}, "a", "c")
    assert path is None and cost == float("inf")


@pytest.mark.parametrize("seed", range(15))
def test_search_on_cities(seed):
    city = generate_city(seed, 8, 8, damage=0.25)
    goal = lambda s: s == 63
    path, cost, _ = lab.search(0, goal, city.neighbors, lab.PriorityQueue())
    assert cost == pytest.approx(uniform_cost(0, goal, city.neighbors).cost)
    path, _, _ = lab.search(0, goal, city.neighbors, lab.Queue())
    expected = bfs(0, goal, city.neighbors).path
    assert (path and len(path)) == (expected and len(expected))


@pytest.mark.parametrize("seed", range(15))
def test_medicine_problem(seed):
    city = generate_city(seed, 8, 8, damage=0.2)
    depots = [7, 30, 56]

    def best(a, b):
        return uniform_cost(a, lambda s: s == b, city.neighbors).cost

    # Con un solo depósito el problema se parte en dos viajes; se queda el mejor.
    expected = min(best(0, d) + best(d, 63) for d in depots)
    path, cost, _ = lab.search(*lab.medicine_problem(city, 0, depots, 63), lab.PriorityQueue())
    assert cost == pytest.approx(expected)
    if path:
        assert path[0] == (0, False) and path[-1] == (63, True)
        assert {corner for corner, _ in path} & set(depots)


def test_medicine_problem_when_the_start_is_a_depot():
    city = generate_city(1, 8, 8, damage=0)
    path, cost, _ = lab.search(*lab.medicine_problem(city, 0, [0], 9), lab.PriorityQueue())
    assert path[0] == (0, True)
    assert cost == pytest.approx(uniform_cost(0, lambda s: s == 9, city.neighbors).cost)


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
def test_starter_is_unfinished():
    starter = load("lab")
    with pytest.raises(NotImplementedError):
        starter.search("S", lambda s: s == "G", GRAPH.get, starter.Queue())
