"""Comprueba lo que afirman las secciones que amplían el capítulo."""

import itertools

import numpy as np
import pytest

from acting import force
from blackout import PRIORS, alarms_needed, follow, from_odds, odds, update
from by_hand import cycle, noisy_or, worlds_of_the_query
from effects import BOTH, EITHER, SWITCHES, WITH_NEIGHBOR, injured_rates, visited_streets
from gas import GAS
from mornings import MORNINGS, given, p, shoes_and_reading
from network import Network, query
from orders import ORDERS, build
from reach import GIVEN, SEVEN, ladder, reachable
from sensor import FALSE_ALARM, HIT, PRIOR, posterior
from separation import d_separated, descendants, paths
from solved import FRIDGE, ON_TIME, radio, rate
from structures import COMMON_EFFECT
from test_network import independent, random_network

T, F = True, False


def test_mornings_by_hand():
    assert sum(MORNINGS.values()) == 100
    assert (p(neblina=T), p(demora=T), p(neblina=T, demora=T)) == (0.20, 0.30, 0.14)
    assert given("neblina", demora=T) == pytest.approx(0.14 / 0.30)
    forward = p(neblina=T) * given("choque", neblina=T) * given("demora", neblina=T, choque=T)
    backward = p(demora=T) * given("choque", demora=T) * given("neblina", demora=T, choque=T)
    assert forward == pytest.approx(0.06) and backward == pytest.approx(0.06)


def test_children_are_independent_only_within_each_age():
    together, by_age = shoes_and_reading()
    assert together[T] == pytest.approx(74 / 90) and together[F] == pytest.approx(36 / 110)
    assert all(row[T] == pytest.approx(row[F]) for row in by_age.values())


def test_three_hypotheses():
    (_, products, one), (_, _, two) = follow(PRIORS)
    assert products == pytest.approx([0.03, 0.27, 0.10])
    assert one == pytest.approx([0.075, 0.675, 0.25]) and [round(x, 3) for x in two] == [0.009, 0.211, 0.780]
    rng = np.random.default_rng(0)
    for _ in range(50):                                   # un cero no se recupera, y el orden de las pistas no importa
        a, b = rng.random(3), rng.random(3)
        prior = np.array([0.5, 0.5, 0.0])
        ab = update(update(prior, a)[1], b)[1]
        assert ab[2] == 0 and ab == pytest.approx(update(update(prior, b)[1], a)[1])


def test_odds_are_the_same_rule():
    for prior in (0.001, 0.02, 0.3, 0.9):
        assert from_odds(odds(prior) * HIT / FALSE_ALARM) == pytest.approx(posterior(prior, HIT, FALSE_ALARM))
    assert [alarms_needed(q) for q in (0.001, PRIOR, 0.3)] == [5, 3, 2]


def test_query_by_hand():
    rows = worlds_of_the_query()
    leak, z = sum(q for w, _, q in rows if w["fuga"]), sum(q for *_, q in rows)
    assert len(rows) == 8 and leak / z == pytest.approx(query(GAS, "fuga", {"alarma": T, "llamada": F}))


def test_cycle_is_not_a_distribution():
    table = cycle()
    assert sum(table.values()) == pytest.approx(0.36)
    # Dividir entre la suma no lo arregla: quedan cuatro mundos iguales, y P(Ana | Beto) da 0.5 y no 0.9.
    assert table[T, T] / (table[T, T] + table[F, T]) == pytest.approx(0.5)


def test_noisy_or():
    alone, leak = {"a": 0.7, "b": 0.5, "c": 0.2}, 0.1
    assert noisy_or(alone, leak, set()) == pytest.approx(leak)
    for c, q in alone.items():
        assert noisy_or(alone, leak, {c}) == pytest.approx(q)
    assert noisy_or({"fuga": 0.95, "replica": 0.4}, 0.02, {"fuga", "replica"}) == pytest.approx(0.969, abs=5e-4)
    # Contra una simulación: cada causa presente, y el motivo sin nombre, falla por su cuenta.
    rng, n = np.random.default_rng(0), 200_000
    fails = np.prod([rng.random(n) < (1 - alone[c]) / (1 - leak) for c in "abc"], axis=0) * (rng.random(n) < 1 - leak)
    assert 1 - fails.mean() == pytest.approx(noisy_or(alone, leak, set("abc")), abs=0.005)


@pytest.mark.parametrize("seed", range(12))
def test_a_node_ignores_its_non_descendants_given_its_parents(seed):
    net = random_network(np.random.default_rng(seed))
    for x in net.names:
        for y in set(net.names) - descendants(net, x) - set(net.parents[x]):
            assert independent(net, x, y, net.parents[x])


@pytest.mark.parametrize("seed", range(40))
def test_what_decides_if_one_cause_lowers_the_other(seed):
    a, c, both, only_a, only_c, none = np.random.default_rng(seed).uniform(0.05, 0.95, 6)
    net = Network({"a": (), "c": (), "e": ("a", "c")},
                  {"a": {(): a}, "c": {(): c}, "e": {(T, T): both, (T, F): only_a, (F, T): only_c, (F, F): none}})
    with_both, without = query(net, "a", {"e": T, "c": T}), query(net, "a", {"e": T, "c": F})
    assert (with_both < without) == (both * none < only_a * only_c)
    assert (with_both < query(net, "a", {"e": T})) == (with_both < without)


def test_two_kinds_of_common_effect():
    lower = [query(EITHER, "foco", e) for e in ({}, {"oscuras": T}, {"oscuras": T, "corte": T})]
    higher = [query(BOTH, "generador", e) for e in ({}, {"oscuras": T}, {"oscuras": T, "corte": T})]
    assert [round(x, 3) for x in lower] == [0.100, 0.340, 0.105]
    assert [round(x, 3) for x in higher] == [0.200, 0.540, 0.692]


def test_a_descendant_also_opens():
    seen, both = query(WITH_NEIGHBOR, "fuga", {"aviso": T}), query(WITH_NEIGHBOR, "fuga", {"aviso": T, "replica": T})
    assert query(WITH_NEIGHBOR, "fuga", {"replica": T}) == pytest.approx(0.05)
    assert both < seen < query(COMMON_EFFECT, "fuga", {"alarma": T})


def test_two_switches():
    assert independent(SWITCHES, "foco", "uno", ()) and independent(SWITCHES, "foco", "dos", ())
    assert not d_separated(SWITCHES, "foco", "uno") and not independent(SWITCHES, "foco", "uno", ("dos",))


def test_choosing_the_rows_creates_a_relation():
    blocked, injured, visited = visited_streets(200_000, seed=0)
    a, b = injured_rates(blocked, injured, np.ones_like(visited))
    assert abs(a - b) < 0.01
    a, b = injured_rates(blocked, injured, visited)
    # Exacto: entre las visitadas y abiertas, 0.1 * 0.9 / (0.1 * 0.9 + 0.9 * 0.05)
    assert a == pytest.approx(0.1, abs=0.01) and b == pytest.approx(0.09 / 0.135, abs=0.01)


def test_seven_nodes():
    assert ["N" in reachable(SEVEN, "H", g)[0] for g in GIVEN] == [True, False, True, False]


@pytest.mark.parametrize("seed", range(30))
def test_reachable_agrees_with_the_paths(seed):
    net = random_network(np.random.default_rng(100 + seed), n=6)
    for x in net.names:
        others = [v for v in net.names if v != x]
        for k in range(len(others) + 1):
            for g in itertools.combinations(others, k):
                found, steps = reachable(net, x, set(g))
                assert found == {y for y in others if y not in g and not d_separated(net, x, y, set(g))}
                assert steps <= 5 * sum(map(len, net.parents.values()))


def test_ladder_has_exponentially_many_paths():
    for k in (2, 4, 8):
        assert len(paths(ladder(k), "c0", f"c{k}")) == 2**k and reachable(ladder(k), "c0", set())[1] == 4 * k


def test_seeing_is_not_doing():
    backwards = build(GAS, ORDERS[1])
    assert query(force(GAS, "alarma", T), "fuga") == pytest.approx(query(GAS, "fuga"))
    assert query(backwards, "fuga", {"alarma": T}) == pytest.approx(query(GAS, "fuga", {"alarma": T}))
    assert query(force(backwards, "alarma", T), "fuga") == pytest.approx(0.243, abs=5e-4)
    # La réplica no tiene padres: verla y provocarla dan lo mismo.
    assert query(force(GAS, "replica", T), "fuga") == pytest.approx(query(GAS, "fuga", {"replica": T}))


def test_solved_exercises():
    assert FRIDGE.size() == 17
    assert "termometro" not in reachable(FRIDGE, "corte", {"fria"})[0]
    assert "termometro" in reachable(FRIDGE, "corte", {"fria", "mensaje"})[0]
    assert radio(True) == pytest.approx(2 / 3, abs=0.01) and radio(False) == pytest.approx(1 / 2, abs=0.01)
    north, south = ON_TIME["Norte"], ON_TIME["Sur"]
    assert all(rate([north[z]]) > rate([south[z]]) for z in ("cerca", "lejos"))
    assert rate(north.values()) < rate(south.values())
