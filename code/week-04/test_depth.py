"""Lo que afirman las secciones que amplían el capítulo."""

from itertools import combinations

import numpy as np
import pytest

from blocks import GROUPS, SCATTERED, WIDTH, Blocks
from camps import Camps
from cooling import COLD, cool, geometric, logarithmic, transition, waiting
from generation import generation
from landscape import COSTS, boltzmann
from local import run
from luck import at_least
from mundo import load_pisco
from one_camp import basins
from queens import Queens
from repair import steps
from ridge import BOTH, ONE, cost, ends
from solved import LOADS, LUMPY, START, gap, moves, swaps, three, within
from stuck import SEED, final, first_improvement, kind, walk
from tours import Tours
from worsening import worse


@pytest.fixture(scope="module")
def pisco():
    return Camps(load_pisco())


def test_the_walk_shown_in_the_notes():
    path = walk(Queens(8), SEED, 100)
    assert [v for _, v, _ in path] == [10, 5, 3, 1, 1, 0]
    assert walk(Queens(8), SEED, 0)[-1][0] == path[3][0] and min(path[3][2].values()) == 1  # ahí para el descenso simple
    assert kind(1, [1, 2]) == "meseta" and kind(1, [2, 3]) == "mínimo estricto" and kind(0, [1]) == "resuelto"


def test_final_is_the_end_of_the_walk():
    for seed in range(20):
        assert final(Queens(8), seed) == walk(Queens(8), seed, 0)[-1][0]


def test_first_improvement_ends_in_a_local_minimum():
    problem = Queens(8)
    for seed in range(20):
        m = run(first_improvement, problem, 100_000, seed, goal=0)
        assert m.best_cost <= min(map(problem.cost, problem.neighbors(m.best)))


def test_ridge():
    for a in range(5):  # en la diagonal, mover uno empeora siempre y mover los dos mejora
        assert cost(a + 1, a + 1) < cost(a, a) < min(cost(a + 1, a), cost(a, a + 1))
    assert sum(s == (5, 5) for s in ends(ONE).values()) == 11
    assert set(ends(BOTH).values()) == {(5, 5)}


def test_pisco_is_connected_and_one_camp_has_many_basins(pisco):
    seen, todo = {0}, [0]
    while todo:
        new = [b for b in pisco.around[todo.pop()] if b not in seen]
        seen.update(new)
        todo += new
    assert len(seen) == len(pisco.meters)
    costs, final = basins(pisco)
    assert len(set(final)) == 84 and final.count(int(costs.argmin())) == 1659
    assert all(costs[a] <= min(costs[pisco.around[a]]) for a in set(final))


def test_a_small_worsening_is_often_accepted_even_when_cold(pisco):
    good = run(lambda p, meter, rng: [meter(p.random(rng)) for _ in range(300)], pisco, 300, 0).best
    d = worse(pisco, np.random.default_rng(0), good)
    assert np.exp(-d / 50).mean() > 0.9 > np.exp(-d / 0.5).mean()


@pytest.mark.parametrize("reverse", [False, True])
def test_tours(reverse):
    problem = Tours(0, reverse, n=6)
    order = tuple(range(6))
    around = problem.neighbors(order)
    assert all(sorted(o) == list(order) and o != order for o in around)
    assert problem.random_neighbor(order, np.random.default_rng(0)) in around


def test_repair():
    path = steps()
    assert [len(s["clashes"]) for s in path] == [4, 2, 1, 1, 1, 0]


def test_cooling():
    for t in (4, 1, 0.5):
        p = transition(t)
        assert p.sum(axis=1) == pytest.approx(1)
        flow = boltzmann(t)[:, None] * p
        assert np.allclose(flow, flow.T)  # lo que va de s a t es lo que vuelve
    assert waiting(1) < waiting(0.5) / 10 < waiting(0.25) / 3000
    final = [cool(n, geometric(n))[0][10] for n in (10, 100, 1000)]
    assert final == sorted(final) and final[-1] < boltzmann(COLD)[10]


def test_depth_of_the_landscape_decides_the_logarithmic_cooling():
    depth = max(COSTS[6:10]) - COSTS[6]
    assert depth == 3
    gain = {c: np.diff([p[10] for _, p in cool(10_000, logarithmic(c), (1000, 10_000))[1]])[0] for c in (1, 2, 3, 4)}
    assert gain[1] < gain[2] < 0.01 < 0.1 < min(gain[3], gain[4])


def test_generation():
    price = Queens(6).cost
    people, children = generation()
    assert [price(p) for p in people] == [9, 3, 6, 5]
    assert [(price(c["a"]), price(c["b"]), price(c["crossed"]), price(c["child"])) for c in children] == [
        (3, 6, 5, 4), (6, 3, 2, 2), (3, 5, 7, 7)]


def test_blocks():
    rng = np.random.default_rng(0)
    together, scattered = Blocks(), Blocks(SCATTERED)
    for _ in range(50):
        bits = together.random(rng)
        moved = [0] * together.n
        for here, there in enumerate(SCATTERED):
            moved[there] = bits[here]
        assert scattered.cost(tuple(moved)) == together.cost(bits)  # es el mismo problema con otros nombres
    assert together.cost((1,) * together.n) == 0 and together.cost((0,) * together.n) == GROUPS
    assert together.cost((1,) * (WIDTH - 1) + (0,) * (together.n - WIDTH + 1)) == GROUPS + WIDTH - 1


def test_luck():
    assert at_least(0, 30) == 1 and at_least(2, 2) == 0.25
    assert 2 * at_least(20, 30) > 0.05 > 2 * at_least(21, 30)


def test_solved():
    assert gap(START, LOADS) == 2 < min(moves(START, LOADS).values())
    assert swaps(START, LOADS)[4, 5] == 0 and gap((9, 5, 3), LOADS) == 0
    assert {gap(c, LUMPY) for c in combinations(LUMPY, 3)} == {8} and gap((10,), LUMPY) == 0
    assert within(0.2, 300, 1000) < within(0.6, 1000, 1000) and within(0.6, 1000, 900) == 0
    for t in (1, 0.45):  # la fórmula contra el sistema de ecuaciones de tres estados en fila
        a = 0.5 * np.exp(-2 / t)
        h = np.linalg.solve(np.array([[a, -a], [-0.5, 1.0]]), np.ones(2))
        assert three(t)[1] == pytest.approx(h[0])


def test_tabu_table():
    """La tabla de la búsqueda tabú: cada paso va a la mejor vecina que no esté entre las últimas `memory` visitadas."""
    for memory, path, stuck in ((0, [6, 7, 6, 7], False), (1, [6, 7, 8, 9, 10, 11], True)):
        for i, here in enumerate(path):
            banned = path[max(0, i - memory):i]
            free = [s for s in (here - 1, here + 1) if 0 <= s < 12 and s not in banned]
            if i + 1 < len(path):
                assert COSTS[path[i + 1]] == min(COSTS[s] for s in free) and path[i + 1] in free
            else:
                assert (not free) == stuck


def test_loads_are_all_reachable():
    splits = {frozenset(c) for k in range(7) for c in combinations(LOADS, k)}
    seen, todo = {frozenset(START)}, [frozenset(START)]
    while todo:
        s = todo.pop()
        for x in LOADS:
            if (n := s ^ {x}) not in seen:
                seen.add(n)
                todo.append(n)
    assert seen == splits and len(splits) == 2**6
