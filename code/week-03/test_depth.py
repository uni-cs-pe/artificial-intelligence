"""Lo que afirman las secciones que amplían el capítulo."""

from itertools import combinations

import numpy as np
import pytest

from csp import CSP, ac3, backtrack, coloring, satisfied
from exam_day import problem as exam_day
from groups import crowded, radio
from hard_zone import expected, measure
from maps import BORDERS, EDGES, NORTH, north_edges
from moments import STEPS, TRIO, after, checked, cuts
from north import COLORS, problem as north
from orders import repeated, sizes
from peru import METHODS
from repeaters import cycle, problem as repeaters
from solved import CUT, by_cut, peel, reordered, tents
from test_csp import all_solutions, random_csp
from tree_csp import PARENT, problem as tree, solve_tree

BIG_CUT = ("Piura", "La Libertad", "San Martín", "Ucayali", "Lima", "Ayacucho", "Cusco", "Puno")


@pytest.mark.parametrize("n,d", [(2, 2), (3, 2), (4, 3)])
def test_sizes(n, d):
    paths = [()]
    for path in paths:  # crece mientras se recorre
        used = {x for x, _ in path}
        paths += [(*path, (x, a)) for x in range(n) if x not in used for a in range(d)]
    assert sizes(n, d)[:2] == (len(paths), len({frozenset(p) for p in paths}))
    fixed = [p for p in paths if [x for x, _ in p] == list(range(len(p)))]
    assert sizes(n, d)[2] == len(fixed)


@pytest.mark.parametrize("options", METHODS.values())
def test_no_partial_assignment_is_visited_twice(options):
    for csp in (north(), coloring(BORDERS, EDGES, COLORS), *(random_csp(seed) for seed in range(20))):
        assert repeated(csp, **options)[1] == 0


def test_exam_day():
    work = lambda free, **o: backtrack(exam_day(free=free), **o).assignments
    for free in range(6):
        assert work(free) == 4 + free + (3 ** (free + 1) - 3) // 2  # lo que se repite sin servir
        assert work(free, forward=True) == 4 + free
        assert work(free, forward=True, mrv=True) == 3 + free
    first = exam_day(("Cálculo", "Física", "Química", "Inglés"))
    assert backtrack(first, forward=True).assignments == 8
    assert backtrack(first, forward=True, lcv=True).assignments == 4


@pytest.mark.parametrize("csp", [north(), coloring(BORDERS, EDGES, COLORS)])
def test_why_forward_checking_ties_on_the_map(csp):
    order, gaps = list(csp.domains), []
    backtrack(csp, forward=True, trace=lambda event, x, a, domains, assigned: event == "falla" and gaps.append(
        order.index(next(y for y in order if not domains[y])) - order.index(x)))
    assert gaps and set(gaps) == {1}


def test_the_north_half_already_needs_four_colors():
    gaps, deepest = [], 0

    def watch(event, x, a, domains, assigned):
        nonlocal deepest
        gaps.append(event == "falla")
        deepest = max(deepest, len(assigned))

    backtrack(coloring(BORDERS, EDGES, COLORS), forward=True, trace=watch)
    assert sum(gaps) == 24 and list(BORDERS)[deepest] == "Lima"
    half = list(BORDERS)[:deepest + 1]
    csp = coloring(half, [e for e in EDGES if set(e) <= set(half)], COLORS)
    assert backtrack(csp, forward=True).solution is None


def test_repeaters_and_cycle():
    assert ac3(repeaters())[0] == {"P": [1, 2, 3], "Q": [5, 6], "R": [2, 3]}
    assert [ac3(cycle(d)) for d in (5, 10, 20, 40)] == [(None, 6), (None, 15), (None, 29), (None, 60)]


@pytest.mark.parametrize("seed", range(30))
def test_the_result_of_ac3_does_not_depend_on_the_order(seed):
    csp = random_csp(seed)
    rng = np.random.default_rng(seed)
    results = []
    for _ in range(4):
        order = [int(x) for x in rng.permutation(list(csp.domains))]
        rules = {x: {int(y): csp.rules[x][int(y)] for y in rng.permutation(list(csp.rules[x]))} for x in order}
        results.append(ac3(CSP({x: csp.domains[x] for x in order}, rules))[0])
    assert all(r == results[0] for r in results)


def test_four_moments():
    assigned, seen = {}, []
    for x, a in STEPS:
        assigned[x] = a
        domains = checked(assigned)
        seen.append((crowded(domains, TRIO), ac3(after(assigned))[0] is None, not all(domains.values())))
    assert seen == [(False, False, False), (True, False, False), (True, True, False), (True, True, True)]
    csp = after(dict(STEPS[:2]))
    assert next(all_solutions(csp), None) is None and next(all_solutions(after(dict(STEPS[:1]))), None)
    other = cuts({"Piura": "rojo", "San Martín": "verde", "Lambayeque": "verde"})
    assert [(x, lost) for (x, _), lost, _ in other] == [("La Libertad", ["azul"]), ("Amazonas", ["azul"]), ("Amazonas", ["rojo"])]


def test_group_rule():
    for channels in (12, 13):
        assert sum(map(len, ac3(radio(channels))[0].values())) == 55 * channels
    for d in (2, 3):  # todas distintas: se descarta justo cuando no hay solución
        csp = coloring(range(3), combinations(range(3), 2), range(d))
        assert crowded(csp.domains, range(3)) == (next(all_solutions(csp), None) is None)


def test_expected_solutions():
    def brute(seed):
        rng = np.random.default_rng(seed)
        pairs = [(a, b) for a, b in combinations(range(4), 2) if rng.random() < 0.3]
        return sum(1 for _ in all_solutions(coloring(range(4), pairs, range(2))))
    assert abs(np.mean([brute(seed) for seed in range(1500)]) - expected(0.3, 4, 2)) < 0.4
    for row in measure(25):  # la fracción con solución no pasa del promedio de soluciones
        assert row["solved"] <= row["expected"] + 0.08


@pytest.mark.parametrize("seed", range(30))
def test_trees(seed):
    rng = np.random.default_rng(seed)
    parent = {x: int(rng.integers(0, x)) for x in range(1, 7)}
    csp = CSP({x: list(range(3)) for x in range(7)})
    for x, p in parent.items():
        table = rng.random((3, 3)) < 0.45
        csp.add(p, x, lambda a, b, table=table: bool(table[a, b]))
    steps = []
    solution = solve_tree(csp, parent, lambda event, *rest: steps.append(event))
    assert steps.count("sube") <= 6
    assert (solution is None) == (next(all_solutions(csp), None) is None)
    assert solution is None or satisfied(csp, solution)


def test_tree_example():
    assert solve_tree(tree(), PARENT) == {"A": 4, "B": 2, "C": 1, "D": 3, "E": 3}
    csp = tree()  # si A pregunta antes de que C escuche a D, conserva el 1
    keep = [a for a in csp.domains["A"] if all(any(csp.rules["A"][x](a, b) for b in csp.domains[x]) for x in "BC")]
    assert keep == [1, 4] and not csp.rules["A"]["C"](1, 1)


def test_solved_tents():
    csp = tents()
    assert ac3(csp)[0] == {"triaje": [1], "farmacia": [3, 4], "almacén": [3, 4], "baños": [2], "cocina": [5]}
    assert [tuple(s.values()) for s in all_solutions(csp)] == [(1, 3, 4, 2, 5), (1, 4, 3, 2, 5)]


def test_solved_peel():
    for csp, colors in ((coloring(BORDERS, EDGES, range(4)), 4), (radio(13), 13)):
        aside, left = peel(csp, colors)
        assert not left and backtrack(reordered(csp, aside[::-1])).assignments == len(aside)
    assert len(peel(radio(12), 12)[1]) == 16


def triangle_or_cycle(nodes, edges):
    """Un ciclo cualquiera, lo más corto posible, o None si no hay."""
    near = {x: [b if a == x else a for a, b in edges if x in (a, b) and {a, b} <= nodes] for x in nodes}
    best = None
    for root in sorted(nodes):
        parent, layer = {root: None}, [root]
        for x in layer:
            for y in near[x]:
                if y not in parent:
                    parent[y] = x
                    layer.append(y)
                elif y != parent[x]:
                    cycle = set()
                    for z in (x, y):
                        while z is not None:
                            cycle.add(z)
                            z = parent[z]
                    best = cycle if best is None or len(cycle) < len(best) else best
        if best and len(best) == 3:
            break
    return best


def cuttable(nodes, edges, k):
    """¿Se puede quedar sin ciclos quitando k variables? Todo corte toca a cada ciclo."""
    cycle = triangle_or_cycle(nodes, edges)
    return cycle is None or (k > 0 and any(cuttable(nodes - {x}, edges, k - 1) for x in sorted(cycle)))


def test_solved_cut():
    solution, tries = by_cut()
    assert tries == 1 and satisfied(north(), solution)
    north_nodes, edges = set(NORTH), north_edges()
    assert triangle_or_cycle(north_nodes - set(CUT), edges) is None and not cuttable(north_nodes, edges, 1)
    assert triangle_or_cycle(set(BORDERS) - set(BIG_CUT), EDGES) is None and not cuttable(set(BORDERS), EDGES, 7)
