from itertools import product

import numpy as np
import pytest

from channels import interference, largest_clique, shelters
from compare import exams
from csp import CSP, ac3, backtrack, coloring, satisfied
from maps import BORDERS, EDGES
from mundo import load_pisco
from north import problem as north
from peru import METHODS
from talks import problem as talks, triangle


def random_csp(seed, n=6, d=3):
    """Restricciones al azar: una tabla de pares permitidos por cada par relacionado."""
    rng = np.random.default_rng(seed)
    csp = CSP({x: list(range(d)) for x in range(n)})
    for x in range(n):
        for y in range(x + 1, n):
            if rng.random() < 0.6:
                table = rng.random((d, d)) < 0.55
                csp.add(x, y, lambda a, b, table=table: bool(table[a, b]))
    return csp


def all_solutions(csp):
    names = list(csp.domains)
    for values in product(*csp.domains.values()):
        candidate = dict(zip(names, values))
        if satisfied(csp, candidate):
            yield candidate


@pytest.mark.parametrize("seed", range(60))
def test_every_method_agrees_with_brute_force(seed):
    csp = random_csp(seed)
    original = {x: list(d) for x, d in csp.domains.items()}
    exists = next(all_solutions(csp), None) is not None
    for options in METHODS.values():
        out = backtrack(csp, **options)
        assert (out.solution is not None) == exists
        assert out.solution is None or satisfied(csp, out.solution)
    assert csp.domains == original


@pytest.mark.parametrize("seed", range(60))
def test_ac3_keeps_every_solution_and_leaves_support(seed):
    csp = random_csp(seed)
    domains, _ = ac3(csp)
    solutions = list(all_solutions(csp))
    if domains is None:
        assert not solutions
        return
    assert all(s[x] in domains[x] for s in solutions for x in s)
    for x in domains:
        for y, rule in csp.rules[x].items():
            assert all(any(rule(a, b) for b in domains[y]) for a in domains[x])


@pytest.mark.parametrize("seed", range(10))
def test_forward_checking_never_assigns_more(seed):
    csp = exams(seed, 0.4, courses=14)
    assert backtrack(csp, forward=True).assignments <= backtrack(csp).assignments


def test_talks_and_triangle():
    assert ac3(talks(4))[0] == {"A": [1, 2], "B": [2, 3], "C": [3, 4]}
    assert ac3(talks(3))[0] == {"A": [1], "B": [2], "C": [3]}
    assert ac3(talks(2))[0] is None
    assert ac3(triangle())[0] is not None and backtrack(triangle()).solution is None


def test_map_claims():
    assert len(BORDERS) == 25
    pairs = {frozenset(e) for e in EDGES}
    assert len(pairs) == len(EDGES)
    clique = ["Arequipa", "Ayacucho", "Apurímac", "Cusco"]
    assert all(frozenset((a, b)) in pairs for a in clique for b in clique if a != b)
    assert backtrack(coloring(BORDERS, EDGES, range(3)), forward=True, mrv=True).solution is None
    assert backtrack(coloring(BORDERS, EDGES, range(4)), forward=True, mrv=True).assignments == 25
    assert satisfied(north(), backtrack(north(), forward=True).solution)


def test_channels():
    city = load_pisco()
    nodes = shelters(city)
    edges = interference(city, nodes)
    needed = largest_clique(nodes, edges)
    assert backtrack(coloring(nodes, edges, range(needed - 1)), forward=True, mrv=True, limit=10_000).solution is None


def test_limit():
    out = backtrack(exams(0, 0.4), limit=5)
    assert not out.finished and out.assignments == 5
