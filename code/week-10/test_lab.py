"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from factors import variable_elimination
from gas import GAS, SEEN
from growth import chain, cost, grid, star
from network import Network, query
from route import by_formula, route_network
from test_inference import random_evidence, random_network

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "tools.py").exists() else "lab"


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_tools", HERE / folder / "tools.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)


def test_relevant_variables_by_hand():
    assert set(lab.relevant_variables(GAS, "fuga", {})) == {"replica", "rotura", "fuga"}
    assert set(lab.relevant_variables(GAS, "fuga", {"alarma": True})) == {"replica", "rotura", "fuga", "alarma"}
    assert set(lab.relevant_variables(GAS, "replica", {})) == {"replica"}


@pytest.mark.parametrize("seed", range(20))
def test_the_rest_does_not_change_the_answer(seed):
    rng = np.random.default_rng(seed)
    net = random_network(rng)
    evidence = random_evidence(rng, net, "x2", 0.2)
    keep = lab.relevant_variables(net, "x2", evidence)
    small = Network({v: net.parents[v] for v in net.names if v in keep}, net.cpt)
    assert variable_elimination(small, "x2", evidence) == pytest.approx(query(net, "x2", evidence))


@pytest.mark.parametrize("seed", range(20))
def test_greedy_order_is_valid(seed):
    rng = np.random.default_rng(seed)
    net = random_network(rng)
    evidence = random_evidence(rng, net, "x1")
    order = lab.greedy_order(net, "x1", evidence)
    assert sorted(order) == sorted(v for v in net.names if v != "x1" and v not in evidence)
    assert variable_elimination(net, "x1", evidence, order) == pytest.approx(query(net, "x1", evidence))


def test_greedy_order_keeps_factors_small():
    for net, x, limit in ((chain(12), "x11", 4), (star(12), "h1", 4), (grid(4), "c33", 2**5)):
        assert cost(net, x, lab.greedy_order(net, x, {})).biggest <= limit


def test_greedy_order_breaks_ties_by_name_order():
    # x0 y x3 mencionan dos variables; x1 y x2, tres.
    assert lab.greedy_order(chain(5), "x4", {})[0] == "x0"
    assert lab.greedy_order(GAS, "fuga", SEEN) == ["replica", "rotura"]


@pytest.mark.parametrize("seed", range(10))
def test_conditional(seed):
    rng = np.random.default_rng(seed)
    net = random_network(rng, 5)
    world = {v: bool(rng.random() < 0.5) for v in net.names}
    before = dict(world)
    for x in net.names:
        others = {v: value for v, value in world.items() if v != x}
        assert lab.conditional(net, x, world) == pytest.approx(query(net, x, others))
    assert world == before


@pytest.mark.parametrize("seed", range(5))
def test_gibbs_approaches_the_exact_answer(seed):
    rng = np.random.default_rng(seed)
    net = random_network(rng, 5)
    evidence = random_evidence(rng, net, "x0", 0.5)
    # Las muestras seguidas se parecen entre sí: el margen es amplio a propósito.
    assert abs(lab.gibbs(net, "x0", evidence, 4_000, rng) - query(net, "x0", evidence)) < 0.08


def test_gibbs_is_reproducible():
    a, b = (lab.gibbs(GAS, "fuga", SEEN, 200, np.random.default_rng(7)) for _ in range(2))
    assert a == b


def test_route_with_automatic_order():
    reports = [False, True, False, False, True, False, False, False]
    net = route_network(8)
    evidence = {f"r{i}": r for i, r in enumerate(reports, 1)}
    order = lab.greedy_order(net, "a8", evidence)
    assert variable_elimination(net, "a8", evidence, order) == pytest.approx(by_formula(reports)[0])


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
def test_starter_is_unfinished():
    with pytest.raises(NotImplementedError):
        load("lab").relevant_variables(GAS, "fuga", {})
