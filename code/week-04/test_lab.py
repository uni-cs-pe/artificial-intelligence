"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
import math
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "visits.py").exists() else "lab"


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_visits", HERE / folder / "visits.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)


def points(seed, n):
    p = np.random.default_rng(seed).uniform(0, 1000, size=(n, 2))
    return np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])


def shortest(dist):
    """El mejor recorrido, exacto: para cada conjunto de visitas y cada final, el camino más corto desde 0."""
    n = len(dist)
    best = {(1 << k, k): dist[0, k] for k in range(1, n)}
    for size in range(2, n):
        for group in combinations(range(1, n), size):
            bits = sum(1 << k for k in group)
            for k in group:
                rest = bits & ~(1 << k)
                best[bits, k] = min(best[rest, m] + dist[m, k] for m in group if m != k)
    full = (1 << n) - 2
    return min(best[full, k] + dist[k, 0] for k in range(1, n))


@pytest.mark.parametrize("n", [8, 30, 200])
def test_min_conflicts(n):
    solved = 0
    for seed in range(5):
        rows, steps = lab.min_conflicts(n, seed)
        if rows is None:
            continue
        solved += 1
        assert len(rows) == n and all(0 <= r < n for r in rows) and steps <= 10_000
        for line in (rows, [r + c for c, r in enumerate(rows)], [r - c for c, r in enumerate(rows)]):
            assert len(set(line)) == n, "hay dos reinas que se atacan"
    assert solved >= 4


def test_min_conflicts_admits_failure():
    assert lab.min_conflicts(3, 0, max_steps=50) == (None, 50)


@pytest.mark.parametrize("seed", range(5))
def test_reversal_change(seed):
    dist = points(seed, 9)
    order = [int(x) for x in np.random.default_rng(seed).permutation(9)]
    before = lab.tour_length(order, dist)
    for i in range(9):
        for j in range(i, 9):
            after = order[:i] + order[i:j + 1][::-1] + order[j + 1:]
            assert lab.reversal_change(order, i, j, dist) == pytest.approx(lab.tour_length(after, dist) - before, abs=1e-6), (i, j)


class Counting:
    """Una matriz que cuenta cuántas veces la consultan."""

    def __init__(self, dist):
        self.dist, self.reads = dist, 0

    def __getitem__(self, key):
        self.reads += 1
        return self.dist[key]


def test_reversal_change_is_constant_time():
    dist = Counting(points(0, 300))
    lab.reversal_change(list(range(300)), 20, 250, dist)
    assert dist.reads <= 4


def test_starting_temperature():
    for worse in ([5.0], [1.0, 10.0, 100.0], list(np.random.default_rng(0).exponential(40, size=200))):
        for accept in (0.05, 0.5, 0.9):
            t = lab.starting_temperature(worse, accept)
            assert np.mean([math.exp(-d / t) for d in worse]) == pytest.approx(accept, abs=0.002)
    assert lab.starting_temperature([5.0], 0.5) == pytest.approx(5 / math.log(2), rel=0.02)


def test_anneal_tour_is_close_to_the_best():
    ratios = []
    for seed in range(8):
        dist = points(seed, 10)
        order = lab.anneal_tour(dist, seed, 5_000)
        assert sorted(order) == list(range(10))
        ratios.append(lab.tour_length(order, dist) / shortest(dist))
    assert min(ratios) > 1 - 1e-9 and np.mean(ratios) < 1.03


def test_anneal_tour_repeats_with_the_same_seed():
    dist = points(3, 20)
    assert lab.anneal_tour(dist, 7, 2_000) == lab.anneal_tour(dist, 7, 2_000)


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
def test_starter_is_unfinished():
    starter = load("lab")
    for call in (lambda: starter.min_conflicts(8, 0), lambda: starter.anneal_tour(points(0, 5), 0, 10)):
        with pytest.raises(NotImplementedError):
            call()
