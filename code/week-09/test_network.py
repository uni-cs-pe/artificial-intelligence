import itertools

import numpy as np
import pytest

from gas import GAS
from network import Network, joint_table, probability, query
from orders import ORDERS, build
from reports import FALSE_ALARM, HIT, REPORTS, belief, calibration, pairs, prior_from_simulations
from mundo import load_pisco
from sensor import posterior, simulate
from separation import d_separated
from structures import CASES


def random_network(rng, n=5):
    names = [f"x{i}" for i in range(n)]
    parents = {x: tuple(u for u in names[:i] if rng.random() < 0.45)[:3] for i, x in enumerate(names)}
    cpt = {x: {row: float(rng.uniform(0.05, 0.95)) for row in itertools.product([True, False], repeat=len(ps))}
           for x, ps in parents.items()}
    return Network(parents, cpt)


def test_bayes_against_counts():
    rings, leaks = simulate(200_000, seed=0)
    assert leaks / rings == pytest.approx(posterior(0.02, 0.90, 0.10), abs=0.01)


@pytest.mark.parametrize("seed", range(20))
def test_joint_is_a_distribution_and_keeps_the_tables(seed):
    net = random_network(np.random.default_rng(seed))
    assert sum(p for _, p in joint_table(net)) == pytest.approx(1)
    for x in net.names:                       # la conjunta devuelve las tablas con las que se armó
        for row, p in net.cpt[x].items():
            assert query(net, x, dict(zip(net.parents[x], row))) == pytest.approx(p)


def test_query_against_samples():
    rng = np.random.default_rng(1)
    n = 200_000
    drawn = {}
    for x in GAS.names:
        p = np.zeros(n)
        for row, value in GAS.cpt[x].items():
            match = np.ones(n, bool)
            for u, wanted in zip(GAS.parents[x], row):
                match &= drawn[u] == wanted
            p[match] = value
        drawn[x] = rng.random(n) < p
    seen = drawn["alarma"] & drawn["llamada"]
    assert drawn["fuga"][seen].mean() == pytest.approx(query(GAS, "fuga", {"alarma": True, "llamada": True}), abs=0.02)


def independent(net, x, y, given):
    """Compara P(x | dado, y) con P(x | dado, no y) en todos los valores de lo dado."""
    for row in itertools.product([True, False], repeat=len(given)):
        fixed = dict(zip(sorted(given), row))
        if abs(query(net, x, {**fixed, y: True}) - query(net, x, {**fixed, y: False})) > 1e-9:
            return False
    return True


@pytest.mark.parametrize("seed", range(12))
def test_d_separation_matches_the_numbers(seed):
    net = random_network(np.random.default_rng(seed))
    for x, y in itertools.combinations(net.names, 2):
        others = [v for v in net.names if v not in (x, y)]
        for k in range(len(others) + 1):
            for given in itertools.combinations(others, k):
                # Separadas implica independientes. Al revés no es un teorema, pero
                # con tablas al azar se cumple casi siempre, y aquí se comprueba.
                assert d_separated(net, x, y, set(given)) == independent(net, x, y, given)


def test_not_separated_can_be_independent():
    net = Network({"a": (), "b": ("a",)}, {"a": {(): 0.3}, "b": {(True,): 0.6, (False,): 0.6}})
    assert not d_separated(net, "a", "b") and independent(net, "a", "b", ())


def test_three_structures():
    for _, net, x, y, z in CASES[:2]:
        assert query(net, x, {y: True}) > query(net, x) + 0.05
        assert query(net, x, {z: True, y: True}) == pytest.approx(query(net, x, {z: True}))
    _, net, x, y, z = CASES[2]
    assert query(net, x, {y: True}) == pytest.approx(query(net, x))
    assert query(net, x, {z: True, y: True}) < query(net, x, {z: True}) - 0.05


def test_every_order_gives_the_same_joint():
    sizes = []
    for order in ORDERS:
        net = build(GAS, order)
        sizes.append(net.size())
        for world, p in joint_table(GAS):
            assert probability(net, world) == pytest.approx(p)
    assert sizes == [11, 19, 31]


def test_impossible_evidence_is_an_error():
    net = Network({"a": ()}, {"a": {(): 0.0}})
    with pytest.raises(ValueError):
        query(net, "a", {"a": True})


def test_reports():
    # Bayes de a uno da lo mismo que con todos los reportes a la vez.
    for k in range(REPORTS + 1):
        a = HIT**k * (1 - HIT) ** (REPORTS - k)
        b = FALSE_ALARM**k * (1 - FALSE_ALARM) ** (REPORTS - k)
        assert belief(0.18, k) == pytest.approx(posterior(0.18, a, b))
    before = load_pisco()
    streets = pairs(before)
    prior = prior_from_simulations(before, streets, range(30))
    good = calibration(before, streets, prior, range(1000, 1030), False)
    assert all(abs(p - real) < 0.03 for _, p, _, real in good)
    bad = calibration(before, streets, prior, range(1000, 1030), True)
    assert bad[-1][1] - bad[-1][3] > 0.3
