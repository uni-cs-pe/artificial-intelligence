"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from hmm import HMM, filter_beliefs, simulate
from pump import LOW, NORMAL, PUMP, SEEN
from test_hmm import all_sequences, marginal, random_hmm

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "tracker.py").exists() else "lab"


def load(folder, name):
    spec = importlib.util.spec_from_file_location(f"{folder}_{name}", HERE / folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab, floor = load(FOLDER, "tracker"), load("lab", "building")


def fill(hmm, seen) -> dict[tuple, float]:
    """P(secuencia, señales que llegaron): suma sobre todo lo que pudo decir cada señal perdida."""
    total = {}
    for full in product(*(range(hmm.sense.shape[1]) if e is None else [e] for e in seen)):
        for path, p in all_sequences(hmm, full).items():
            total[path] = total.get(path, 0) + p
    return total


GAPS = [[None, 0, 1, None], [0, None, None, 1], [None, None, None, None], [1, 0, 0, None]]


@pytest.mark.parametrize("seen", GAPS)
@pytest.mark.parametrize("seed", range(5))
def test_gaps_against_every_sequence(seen, seed):
    hmm = random_hmm(np.random.default_rng(seed))
    beliefs = lab.filter_with_gaps(hmm, seen)
    for t in range(len(seen)):
        assert beliefs[t] == pytest.approx(marginal(fill(hmm, seen[:t + 1]), t, 3))
    assert lab.log_likelihood(hmm, seen) == pytest.approx(np.log(sum(fill(hmm, seen).values())))


def test_without_gaps_it_is_the_filter_of_the_notes():
    assert lab.filter_with_gaps(PUMP, SEEN) == pytest.approx(filter_beliefs(PUMP, SEEN)[0])


def test_likelihood_of_a_long_sequence():
    _, seen = simulate(PUMP, 5000, np.random.default_rng(1))
    value = lab.log_likelihood(PUMP, seen)
    assert np.isfinite(value) and value < -1000


def test_impossible_signals():
    hmm = HMM(("a", "b"), ("u", "v"), np.array([1.0, 0.0]), np.eye(2), np.eye(2))
    assert lab.log_likelihood(hmm, [0, None, 1]) == -np.inf
    assert lab.best_model([hmm, PUMP], [0, None, 1]) == 1


def test_best_model():
    calm, nervous = floor.building(stay=0.8), floor.building(stay=0.05)
    right = sum(lab.best_model([calm, nervous], floor.walk(m, 400, seed)[1]) == i
                for i, m in enumerate((calm, nervous)) for seed in range(10))
    assert right >= 16
    assert lab.best_model([PUMP, PUMP], SEEN) == 0


@pytest.mark.parametrize("seen", [SEEN, [LOW, None, NORMAL, None, LOW]])
def test_many_particles_approach_the_exact_belief(seen):
    n = 20_000
    estimate = lab.particle_filter(PUMP, seen, n, np.random.default_rng(3))
    assert estimate.shape == (len(seen), 2) and estimate.sum(axis=1) == pytest.approx(1)
    assert np.abs(estimate - lab.filter_with_gaps(PUMP, seen)).max() < 0.03


def test_particles_in_the_building():
    hmm = floor.building()
    _, seen = floor.walk(hmm, 25, 0)
    estimate = lab.particle_filter(hmm, seen, 20_000, np.random.default_rng(0))
    distance = np.abs(estimate - lab.filter_with_gaps(hmm, seen)).sum(axis=1) / 2
    assert distance.max() < 0.08


def test_particles_start_again_when_all_die():
    hmm = HMM(("a", "b"), ("u", "v"), np.array([0.5, 0.5]), np.eye(2), np.eye(2))
    out = lab.particle_filter(hmm, [0, 1, 1], 400, np.random.default_rng(0))
    assert out[0] == pytest.approx([1, 0])                  # solo sobreviven las que explican la señal
    assert 0.35 < out[1, 0] < 0.65                          # ninguna explica la segunda: se reparten
    assert out.sum(axis=1) == pytest.approx(1)
