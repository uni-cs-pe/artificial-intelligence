"""Pruebas públicas de P0. YANAPAY_SEED cambia las ciudades: YANAPAY_SEED=7 make test."""

import os

import numpy as np
import pytest

from mundo import City, Place, generate_city, load_pisco, shake
from yanapay.recon import cut_off_places, isolated, reachable, served, zones

SEED = int(os.environ.get("YANAPAY_SEED", "0"))


def make(n, streets, places=()):
    rows = [{} for _ in range(n)]
    for a, b in streets:
        rows[a][b] = 60.0
    return City(positions=tuple((100.0 * i, 0.0) for i in range(n)), streets=tuple(rows), places=tuple(places))


# 0 <-> 1 -> 2 -> 3 -> 2, y aparte 4 <-> 5 y 6 sola
TOY = make(7, [(0, 1), (1, 0), (1, 2), (2, 3), (3, 2), (4, 5), (5, 4)],
           [Place("Norte", "hospital", 3), Place("Sur", "colegio", 5), Place("Alba", "hospital", 6),
            Place("Centro", "colegio", 1)])


def closure(city):
    """Quién llega a quién, elevando la matriz del grafo: lento y sin búsqueda."""
    m = np.eye(len(city), dtype=int)
    for a, row in enumerate(city.streets):
        m[a, list(row)] = 1
    for _ in range(len(city).bit_length()):
        m = (m @ m > 0).astype(int)
    return m.astype(bool)


CITIES = [generate_city(SEED * 100 + i, 7, 7, damage=0.35) for i in range(12)]


def test_reachable_follows_the_direction():
    assert reachable(TOY, 0) == {0, 1, 2, 3}
    assert reachable(TOY, 2) == {2, 3}
    assert reachable(TOY, 6) == {6}


@pytest.mark.parametrize("city", CITIES, ids=lambda c: "ciudad")
def test_reachable_on_cities(city):
    m = closure(city)
    for start in range(0, len(city), 5):
        assert reachable(city, start) == set(np.flatnonzero(m[start]).tolist())


def test_served_requires_coming_back():
    assert served(TOY, 0) == {0, 1}, "de 2 y 3 no se puede volver a 0"
    assert served(TOY, 6) == {6}


@pytest.mark.parametrize("city", CITIES, ids=lambda c: "ciudad")
def test_served_on_cities(city):
    m = closure(city)
    for base in range(0, len(city), 5):
        assert served(city, base) == set(np.flatnonzero(m[base] & m[:, base]).tolist())


def test_isolated():
    assert isolated(TOY, [0]) == {2, 3, 4, 5, 6}
    assert isolated(TOY, [0, 4]) == {2, 3, 6}
    assert isolated(TOY, []) == set(range(7))


def test_isolated_does_not_change_its_argument():
    bases = [0, 4]
    isolated(TOY, bases)
    assert bases == [0, 4]


def test_zones_order_and_direction():
    assert zones(TOY, {2, 3, 4, 5, 6}) == [{2, 3}, {4, 5}, {6}]
    assert zones(TOY, range(7)) == [{0, 1, 2, 3}, {4, 5}, {6}], "el sentido no importa"
    assert zones(TOY, []) == []


def test_zones_stay_inside_the_given_corners():
    assert zones(TOY, {0, 2, 3}) == [{2, 3}, {0}], "0 y 2 solo se unen pasando por 1"


def test_zones_do_not_change_their_argument():
    corners = {2, 3, 6}
    zones(TOY, corners)
    assert corners == {2, 3, 6}


@pytest.mark.parametrize("city", CITIES, ids=lambda c: "ciudad")
def test_zones_are_a_partition(city):
    corners = isolated(city, [0])
    groups = zones(city, corners)
    assert sorted(n for g in groups for n in g) == sorted(corners)
    assert [(-len(g), min(g)) for g in groups] == sorted((-len(g), min(g)) for g in groups)
    of = {n: i for i, g in enumerate(groups) for n in g}
    for a in corners:
        assert all(of[a] == of[b] for b, _ in city.neighbors(a) if b in of)


def test_cut_off_places():
    assert [p.name for p in cut_off_places(TOY, [0])] == ["Sur", "Alba", "Norte"]
    assert cut_off_places(TOY, range(7)) == []


def test_pisco_before_the_quake_has_nobody_isolated():
    city = load_pisco()
    assert isolated(city, [0]) == set()


def test_pisco_after_the_quake():
    city = shake(load_pisco(), 100 + SEED)
    bases = [p.node for p in city.places_of("bomberos", "hospital")]
    alone = isolated(city, bases)
    assert alone and not alone & set(bases)
    assert {p.node for p in cut_off_places(city, bases)} == {p.node for p in city.places} & alone
