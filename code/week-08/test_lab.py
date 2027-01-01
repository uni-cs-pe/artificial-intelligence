"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "repairs.py").exists() else "lab"


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_repairs", HERE / folder / "repairs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_search(lab):
    assert lab.cheapest("a", "a", {"a": []}.get) == 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        d = np.where(rng.random((7, 7)) < 0.35, rng.integers(1, 9, (7, 7)), math.inf)
        graph = {a: [(b, d[a, b]) for b in range(7) if b != a and d[a, b] < math.inf] for a in range(7)}
        np.fill_diagonal(d, 0)
        for k in range(7):
            d = np.minimum(d, d[:, k : k + 1] + d[k])
        got = lab.cheapest(0, 6, graph.get)
        assert (math.inf if got is None else got) == d[0, 6]


def check_propagation(lab):
    less, more = (lambda a, b: a < b), (lambda a, b: a > b)
    for names in itertools.permutations("ABCD"):  # A < B < C < D, en cualquier orden de las restricciones
        rules = {}
        for x, y in sorted(zip("ABC", "BCD"), key=lambda p: names.index(p[0])):
            rules[x, y], rules[y, x] = less, more
        before = {x: {1, 2, 3, 4} for x in "ABCD"}
        assert lab.propagate(before, rules) == {"A": {1}, "B": {2}, "C": {3}, "D": {4}}
        assert before["A"] == {1, 2, 3, 4}


def minimax(node, maximizing):
    if not isinstance(node, list):
        return node
    return (max if maximizing else min)(minimax(c, not maximizing) for c in node)


def check_pruning(lab):
    for seed in range(60):
        rng = np.random.default_rng(seed)
        tree = rng.integers(0, 20, (3, 3, 3)).tolist()
        for maximizing in (True, False):
            assert lab.alphabeta(tree, maximizing) == minimax(tree, maximizing)


CHECKS = [check_search, check_propagation, check_pruning]


@pytest.mark.parametrize("check", CHECKS)
def test_repairs(check):
    check(load(FOLDER))


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
@pytest.mark.parametrize("check", CHECKS)
def test_starter_is_broken(check):
    with pytest.raises(AssertionError):
        check(load("lab"))
