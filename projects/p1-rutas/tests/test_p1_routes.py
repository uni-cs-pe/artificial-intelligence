"""Pruebas públicas de P1. YANAPAY_SEED cambia las ciudades."""

import os

import numpy as np
import pytest

from mundo import City, generate_city, load_pisco, shake
from mundo.city import MAX_SPEED
from yanapay.routes import astar, nearest, straight_line, time_matrix, uniform_cost

SEED = int(os.environ.get("YANAPAY_SEED", "0"))
CITIES = [generate_city(SEED * 100 + i, 6, 6, damage=0.3) for i in range(12)]
every_city = pytest.mark.parametrize("city", CITIES, ids=lambda c: "ciudad")


def all_times(city):
    """Todos los tiempos por programación dinámica (Floyd y Warshall), sin búsqueda."""
    d = np.full((len(city), len(city)), np.inf)
    np.fill_diagonal(d, 0)
    for a, row in enumerate(city.streets):
        for b, t in row.items():
            d[a, b] = t
    for k in range(len(city)):
        d = np.minimum(d, d[:, k : k + 1] + d[k])
    return d


def check(city, route, start, goal, expected):
    if np.isinf(expected):
        assert route is None
        return
    assert route.nodes[0] == start and route.nodes[-1] == goal
    assert city.route_time(list(route.nodes)) == pytest.approx(route.time)
    assert route.time == pytest.approx(expected)
    assert isinstance(route.nodes, tuple) and route.expanded >= 1


@every_city
@pytest.mark.parametrize("method", [uniform_cost, astar])
def test_routes_are_the_fastest(city, method):
    d = all_times(city)
    for start, goal in ((0, 35), (35, 0), (5, 30), (14, 14)):
        check(city, method(city, start, goal), start, goal, d[start, goal])


@every_city
def test_straight_line_is_admissible_and_in_seconds(city):
    d = all_times(city)
    h = straight_line(city, 35)
    assert h(35) == 0
    assert all(h(n) <= d[n, 35] + 1e-9 for n in range(len(city)))
    assert h(0) == pytest.approx(city.distance(0, 35) / MAX_SPEED)


def test_astar_expands_fewer_corners():
    city = shake(load_pisco(), 100 + SEED)
    pairs = np.random.default_rng(SEED).integers(len(city), size=(12, 2)).tolist()
    blind = informed = 0
    for a, b in pairs:
        u, s = uniform_cost(city, a, b), astar(city, a, b)
        assert (u is None) == (s is None)
        if u:
            assert s.time == pytest.approx(u.time) and s.expanded <= u.expanded
            blind, informed = blind + u.expanded, informed + s.expanded
    assert informed < 0.8 * blind


def test_astar_with_an_inconsistent_heuristic():
    # S-A-C cuesta 2 y S-C cuesta 3, pero h hace que C salga primero por el camino malo.
    rows = ({1: 1.0, 2: 3.0}, {2: 1.0}, {3: 3.0}, {})
    city = City(positions=((0.0, 0.0),) * 4, streets=rows)
    h = {0: 0.0, 1: 4.0, 2: 0.0, 3: 0.0}  # admisible: lo que falta es 5, 4, 3 y 0
    route = astar(city, 0, 3, h.get)
    assert route.nodes == (0, 1, 2, 3) and route.time == 5


@every_city
def test_astar_with_any_admissible_heuristic(city):
    d = all_times(city)
    rng = np.random.default_rng(SEED)
    h = {n: float(rng.random() * min(d[n, 35], 1e6)) for n in range(len(city))}
    check(city, astar(city, 0, 35, h.get), 0, 35, d[0, 35])


@every_city
def test_nearest(city):
    d = all_times(city)
    goals = [7, 22, 33]
    route = nearest(city, 0, goals)
    best = d[0, goals].min()
    if np.isinf(best):
        assert route is None
    else:
        assert route.nodes[-1] in goals
        check(city, route, 0, route.nodes[-1], best)
    assert nearest(city, 0, []) is None
    assert nearest(city, 7, goals).nodes == (7,)


def test_nearest_means_time_and_not_distance():
    # La meta 1 está al lado, pero su calle es lentísima.
    city = City(positions=((0.0, 0.0), (10.0, 0.0), (900.0, 0.0)), streets=({1: 500.0, 2: 100.0}, {}, {}))
    assert nearest(city, 0, [1, 2]).nodes == (0, 2)


@every_city
def test_time_matrix(city):
    sources, targets = [0, 9, 9, 35], [3, 0, 20]
    got = time_matrix(city, sources, targets)
    assert got.shape == (4, 3)
    np.testing.assert_allclose(got, all_times(city)[np.ix_(sources, targets)])


def test_time_matrix_is_fast_enough_for_pisco():
    city = shake(load_pisco(), 100 + SEED)
    points = list(range(0, len(city), 150))
    got = time_matrix(city, points, points)
    assert np.all(np.diag(got) == 0) and got.shape == (len(points),) * 2
