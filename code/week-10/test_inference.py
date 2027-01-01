import itertools

import numpy as np
import pytest

from errors import errors, rms
from factors import Factor, Work, multiply, node_factor, sum_out, variable_elimination, worlds
from gas import GAS, SEEN
from growth import chain, cost, grid, star
from network import Network, query
from route import by_formula, in_order, route_network
from sampling import likelihood_weighting, rejection_sampling, sample, weighted_sample


def random_network(rng, n=6):
    names = [f"x{i}" for i in range(n)]
    parents = {x: tuple(u for u in names[:i] if rng.random() < 0.45)[:3] for i, x in enumerate(names)}
    cpt = {x: {row: float(rng.uniform(0.05, 0.95)) for row in itertools.product([True, False], repeat=len(ps))}
           for x, ps in parents.items()}
    return Network(parents, cpt)


def random_evidence(rng, net, x, chance=0.35):
    return {v: bool(rng.random() < 0.5) for v in net.names if v != x and rng.random() < chance}


@pytest.mark.parametrize("seed", range(30))
def test_elimination_matches_the_joint_with_any_order(seed):
    rng = np.random.default_rng(seed)
    net = random_network(rng)
    x = net.names[int(rng.integers(6))]
    evidence = random_evidence(rng, net, x)
    expected = query(net, x, evidence)
    hidden = [v for v in net.names if v != x and v not in evidence]
    for _ in range(4):
        order = [str(v) for v in rng.permutation(hidden)]
        assert variable_elimination(net, x, evidence, order) == pytest.approx(expected)
    assert variable_elimination(net, x, evidence) == pytest.approx(expected)


def test_factor_operations():
    f = Factor(("a", "b"), {values: i + 1.0 for i, (values, _) in enumerate(worlds(("a", "b")))})
    g = Factor(("b", "c"), {values: i + 1.0 for i, (values, _) in enumerate(worlds(("b", "c")))})
    h = multiply(f, g)
    assert h.names == ("a", "b", "c")
    for _, w in worlds(h.names):
        assert h.at(w) == f.at(w) * g.at(w)
    s = sum_out(h, "b")
    for _, w in worlds(s.names):
        assert s.at(w) == h.at(w | {"b": True}) + h.at(w | {"b": False})
    # Sacar factor común: si g no menciona a "a", da igual sumar antes o después.
    left, right = sum_out(multiply(f, g), "a"), multiply(sum_out(f, "a"), g)
    for _, w in worlds(left.names):
        assert left.at(w) == pytest.approx(right.at(w))


def test_evidence_disappears_from_a_factor():
    f = node_factor(GAS, "alarma", SEEN)
    assert f.names == ("fuga", "replica") and f.rows[(False, True)] == pytest.approx(0.4)


def test_leaves_without_evidence_do_not_matter():
    with_leaf = variable_elimination(GAS, "fuga", {"alarma": True})
    pruned = Network({x: GAS.parents[x] for x in GAS.names if x != "llamada"}, GAS.cpt)
    assert variable_elimination(pruned, "fuga", {"alarma": True}) == pytest.approx(with_leaf)


def test_growth():
    assert cost(chain(40), "x39", [f"x{i}" for i in range(39)]).biggest == 4
    leaves = [f"h{i}" for i in range(2, 12)]
    assert cost(star(12), "h1", leaves + ["centro"]).biggest == 4
    assert cost(star(12), "h1", ["centro"] + leaves).biggest == 2**12
    net = grid(5)
    assert cost(net, net.names[-1], net.names[:-1]).biggest == 2 ** (5 + 1)


def test_samples_follow_the_network():
    rng = np.random.default_rng(0)
    worlds_ = [sample(GAS, rng) for _ in range(40_000)]
    for x in GAS.names:
        assert np.mean([w[x] for w in worlds_]) == pytest.approx(query(GAS, x), abs=0.015)


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("method", [rejection_sampling, likelihood_weighting])
def test_sampling_approaches_the_exact_answer(method, seed):
    rng = np.random.default_rng(seed)
    net = random_network(rng, 5)
    evidence = dict(list(random_evidence(rng, net, "x0", 0.6).items())[:2])
    p, useful = method(net, "x0", evidence, 20_000, rng)
    assert abs(p - query(net, "x0", evidence)) < 4 * 0.5 / np.sqrt(useful)


def test_average_weight_is_the_probability_of_the_evidence():
    rng = np.random.default_rng(3)
    seen = np.mean([weighted_sample(GAS, SEEN, rng)[1] for _ in range(40_000)])
    exact = query(GAS, "llamada", {"alarma": True}) * query(GAS, "alarma")
    assert seen == pytest.approx(exact, rel=0.05)


def test_no_useful_samples():
    net = Network({"a": (), "b": ("a",)}, {"a": {(): 0.0}, "b": {(True,): 1.0, (False,): 0.0}})
    rng = np.random.default_rng(0)
    assert np.isnan(rejection_sampling(net, "a", {"b": True}, 50, rng)[0])
    assert np.isnan(likelihood_weighting(net, "a", {"b": True}, 50, rng)[0])
    with pytest.raises(ValueError):
        variable_elimination(net, "a", {"b": True})


def test_error_goes_down_with_more_samples():
    exact = variable_elimination(GAS, "fuga", SEEN)
    small, large = (rms(errors(likelihood_weighting, GAS, "fuga", SEEN, exact, n)) for n in (500, 8_000))
    assert large < small / 2


@pytest.mark.parametrize("seed", range(5))
def test_route(seed):
    rng = np.random.default_rng(seed)
    reports = [bool(rng.random() < 0.3) for _ in range(12)]
    evidence = {f"r{i}": r for i, r in enumerate(reports, 1)}
    p = variable_elimination(route_network(12), "a12", evidence, in_order(12), work := Work())
    assert p == pytest.approx(by_formula(reports)[0]) and work.biggest <= 16
    # Con cuatro tramos (13 variables) también se puede comparar con la conjunta.
    few = dict(list(evidence.items())[:4])
    assert variable_elimination(route_network(4), "a4", few, in_order(4)) == pytest.approx(query(route_network(4), "a4", few))
