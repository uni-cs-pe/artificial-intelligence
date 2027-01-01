"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from gas import GAS
from network import joint_table, query
from structures import COMMON_EFFECT
from test_network import random_network

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "inference.py").exists() else "lab"
sys.path.insert(0, str(HERE / "lab"))

from building import BUILDING, DiscreteNetwork, from_binary  # noqa: E402


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_inference", HERE / folder / "inference.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)
# Con dos variables se puede comprobar en papel.
SMALL = DiscreteNetwork({"a": (1, 2, 3), "b": ("x", "y")}, {"a": (), "b": ("a",)},
                        {"a": {(): (0.5, 0.3, 0.2)}, "b": {(1,): (0.1, 0.9), (2,): (1.0, 0.0), (3,): (0.5, 0.5)}})


def test_worlds_by_hand():
    worlds = [(w["a"], w["b"], round(p, 9)) for w, p in lab.enumerate_worlds(SMALL, {})]
    assert sorted(worlds) == [(1, "x", 0.05), (1, "y", 0.45), (2, "x", 0.3), (3, "x", 0.1), (3, "y", 0.1)]
    assert sorted(w["a"] for w, _ in lab.enumerate_worlds(SMALL, {"b": "y"})) == [1, 3]


def test_worlds_are_generated_one_by_one():
    worlds = lab.enumerate_worlds(BUILDING, {})
    assert iter(worlds) is worlds, "debe ser un generador, con yield"
    first, second = next(worlds)[0], next(worlds)[0]
    assert first is not second and first != second and set(first) == set(BUILDING.names)


def test_building_sums_to_one_and_skips_impossible_worlds():
    worlds = list(lab.enumerate_worlds(BUILDING, {}))
    assert sum(p for _, p in worlds) == pytest.approx(1) and all(p > 0 for _, p in worlds)
    assert not any(w["luz"] == "no" and w["alarma"] == "sí" for w, _ in worlds)


def test_query_by_hand():
    assert lab.enumerate_query(SMALL, ["a"], {"b": "y"}) == pytest.approx({(1,): 0.45 / 0.55, (2,): 0, (3,): 0.1 / 0.55})
    both = lab.enumerate_query(SMALL, ["b", "a"])
    assert len(both) == 6 and both[("x", 2)] == pytest.approx(0.3) and both[("y", 2)] == 0


@pytest.mark.parametrize("seed", range(15))
def test_query_on_binary_networks(seed):
    rng = np.random.default_rng(seed)
    net = random_network(rng)
    evidence = {x: bool(rng.random() < 0.5) for x in net.names[1:] if rng.random() < 0.4}
    answer = lab.enumerate_query(from_binary(net), ["x0"], evidence)
    assert answer[(True,)] == pytest.approx(query(net, "x0", evidence))
    assert sum(answer.values()) == pytest.approx(1)


def test_joint_query_follows_the_chain_rule():
    evidence = {"olor": "sí"}
    both = lab.enumerate_query(BUILDING, ["daño", "luz"], evidence)
    damage = lab.enumerate_query(BUILDING, ["daño"], evidence)
    for (d, l), p in both.items():
        given = lab.enumerate_query(BUILDING, ["luz"], evidence | {"daño": d})
        assert p == pytest.approx(damage[(d,)] * given[(l,)])


def test_impossible_evidence():
    with pytest.raises(ValueError):
        lab.enumerate_query(BUILDING, ["daño"], {"luz": "no", "alarma": "sí"})


@pytest.mark.parametrize("seed", range(10))
def test_most_probable_world(seed):
    net = random_network(np.random.default_rng(seed))
    world, p = lab.most_probable_world(from_binary(net))
    table = joint_table(net)
    assert p == pytest.approx(max(q for _, q in table))
    assert dict(world) in [w for w, q in table if q == pytest.approx(p)]


def test_most_probable_world_is_normalized():
    world, p = lab.most_probable_world(SMALL, {"b": "x"})
    assert world == {"a": 2, "b": "x"} and p == pytest.approx(0.3 / 0.45)


def test_explaining_away():
    values = lab.explaining_away(from_binary(COMMON_EFFECT), ("fuga", True), ("replica", True), ("alarma", True))
    assert [round(v, 3) for v in values] == [0.05, 0.464, 0.114]
    a, b, c = lab.explaining_away(from_binary(GAS), ("fuga", True), ("replica", True), ("alarma", True))
    assert a < c < b


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
def test_starter_is_unfinished():
    with pytest.raises(NotImplementedError):
        load("lab").enumerate_query(SMALL, ["a"])
