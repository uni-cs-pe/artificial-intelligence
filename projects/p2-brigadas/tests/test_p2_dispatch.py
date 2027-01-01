"""Pruebas públicas de P2. No usan sus rutas: los tiempos se calculan aquí."""

import itertools
import os

import numpy as np
import pytest

from mundo import Brigade, City, Incident, Scenario, generate_city, generate_scenario
from yanapay.dispatch import HORIZON, arrivals, attend_all, improve, is_valid, points, value

SEED = int(os.environ.get("YANAPAY_SEED", "0"))


def all_times(city):
    d = np.full((len(city), len(city)), np.inf)
    np.fill_diagonal(d, 0)
    for a, row in enumerate(city.streets):
        for b, t in row.items():
            d[a, b] = t
    for k in range(len(city)):
        d = np.minimum(d, d[:, k : k + 1] + d[k])
    return d


def case(seed, incidents=5, brigades=2):
    # Ciudad grande y lenta: los plazos aprietan.
    s = generate_scenario(generate_city(seed, 7, 7, damage=0.2, block=900.0), seed, incidents, brigades)
    p = points(s)
    return s, all_times(s.city)[np.ix_(p, p)]


def every_plan(scenario):
    """Todos los planes de dos brigadas, válidos o no."""
    ids = range(len(scenario.incidents))
    for owner in itertools.product((None, 0, 1), repeat=len(ids)):
        groups = [[i for i in ids if owner[i] == b] for b in (0, 1)]
        for x in itertools.permutations(groups[0]):
            for y in itertools.permutations(groups[1]):
                yield {0: x, 1: y}


# Una fila de esquinas: base 0, emergencias en 1 y 2, base en 3.
TOY = Scenario(
    City(positions=((0.0, 0.0),) * 4, streets=({}, {}, {}, {})),
    (Incident(0, 1, "rescate", 4, 300.0, 1000.0), Incident(1, 2, "médica", 2, 600.0, 900.0)),
    (Brigade(0, 0, frozenset({"rescate", "médica"})), Brigade(1, 3, frozenset({"bomberos"}))),
)
TIMES = np.array([[0, 9, 100, 200], [9, 0, 50, 50], [100, 50, 0, 400], [250, 50, 350, 0]], dtype=float)


def test_arrivals_add_travel_and_service():
    assert arrivals(TOY, TIMES, 0, [0, 1]) == [100, 100 + 300 + 400]
    assert arrivals(TOY, TIMES, 0, [1, 0]) == [200, 200 + 600 + 350]
    assert arrivals(TOY, TIMES, 0, []) == []


def test_is_valid():
    assert is_valid(TOY, TIMES, {0: (0, 1), 1: ()})
    assert is_valid(TOY, TIMES, {}), "no atender a nadie es válido"
    assert not is_valid(TOY, TIMES, {0: (1, 0)}), "llega a la 0 en 1150, después de su plazo"
    assert not is_valid(TOY, TIMES, {1: (0,)}), "la brigada 1 no sabe de rescate"
    assert not is_valid(TOY, TIMES, {0: (0, 0)}), "la misma emergencia dos veces"


def test_deadline_is_inclusive_and_unreachable_is_invalid():
    times = TIMES.copy()
    times[0, 2] = 1000.0
    assert is_valid(TOY, times, {0: (0,)})
    times[0, 2] = np.inf
    assert not is_valid(TOY, times, {0: (0,)})


def test_value():
    assert value(TOY, TIMES, {0: (0, 1), 1: ()}) == pytest.approx(4 * (1 - 100 / HORIZON) + 2 * (1 - 800 / HORIZON))
    assert value(TOY, TIMES, {}) == 0


@pytest.mark.parametrize("seed", range(SEED * 100, SEED * 100 + 12))
def test_attend_all_is_complete(seed):
    scenario, times = case(seed, incidents=4)
    valid = [p for p in every_plan(scenario) if is_valid(scenario, times, p)]
    for size in range(5):
        for required in itertools.combinations(range(4), size):
            plan = attend_all(scenario, times, required)
            possible = any(set(required) <= {i for o in p.values() for i in o} for p in valid)
            assert (plan is not None) == possible, f"required={required}"
            if plan is not None:
                assert is_valid(scenario, times, plan)
                assert set(required) <= {i for o in plan.values() for i in o}


@pytest.mark.parametrize("seed", range(SEED * 100, SEED * 100 + 40))
def test_attend_all_when_any_brigade_can_go(seed):
    # Las dos brigadas saben de todo y los plazos aprietan: hay que arrepentirse de decisiones.
    rng = np.random.default_rng(seed)
    skills = frozenset({"médica", "rescate", "bomberos"})
    calls = tuple(Incident(i, 0, "rescate", 1, 60.0 * int(rng.integers(1, 8)), 60.0 * int(rng.integers(8, 26)))
                  for i in range(5))
    scenario = Scenario(TOY.city, calls, (Brigade(0, 0, skills), Brigade(1, 0, skills)))
    times = 60.0 * rng.integers(1, 9, size=(7, 7))
    for k in range(7):  # como en toda matriz de rutas más rápidas, desviarse nunca ahorra
        times = np.minimum(times, times[:, k : k + 1] + times[k])
    possible = any(is_valid(scenario, times, p) for p in every_plan(scenario) if len(p[0]) + len(p[1]) == 5)
    plan = attend_all(scenario, times, range(5))
    assert (plan is not None) == possible
    assert plan is None or (is_valid(scenario, times, plan) and sum(map(len, plan.values())) == 5)


def test_attend_all_with_more_incidents():
    # Con plazos amplios siempre se puede; hay que encontrarlo sin probar todo.
    scenario, times = case(SEED + 3, incidents=14, brigades=3)
    calls = tuple(Incident(c.id, c.node, c.skill, c.people, c.service, 1e6) for c in scenario.incidents)
    scenario = Scenario(scenario.city, calls, scenario.brigades)
    times = np.minimum(times, 5000.0)
    plan = attend_all(scenario, times, range(14))
    assert plan is not None and is_valid(scenario, times, plan)


def test_improve_is_valid_reproducible_and_never_worse():
    for seed in range(SEED * 100, SEED * 100 + 6):
        scenario, times = case(seed, incidents=8, brigades=3)
        start = {}
        for i, b in itertools.product(range(8), range(3)):
            if is_valid(scenario, times, {b: (i,)}):
                start = {b: (i,)}
        copy = dict(start)
        got = improve(scenario, times, start, seed=1)
        assert start == copy, "improve no debe modificar el plan que recibe"
        assert is_valid(scenario, times, got)
        assert value(scenario, times, got) >= value(scenario, times, start) - 1e-9
        assert got == improve(scenario, times, start, seed=1)
        assert value(scenario, times, improve(scenario, times, got, seed=2, steps=30)) >= value(scenario, times, got) - 1e-9


def test_improve_gets_close_to_the_best_plan():
    ratios = []
    for seed in range(SEED * 100, SEED * 100 + 12):
        scenario, times = case(seed)
        best = max(value(scenario, times, p) for p in every_plan(scenario) if is_valid(scenario, times, p))
        if best > 0:
            ratios.append(value(scenario, times, improve(scenario, times, {}, seed=seed)) / best)
    assert max(ratios) <= 1 + 1e-9
    assert np.mean(ratios) >= 0.95, "en promedio, al menos 95 % del mejor plan posible"
