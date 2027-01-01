"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from attention import attention
from mundo import generate_city
from ngram import END, Bigram

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "minimal.py").exists() else "lab"


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_minimal", HERE / folder / "minimal.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)
SOME = ["ana", "anta", "nana", "tana"]


def small():
    return Bigram([lab.spell(n) for n in SOME], sorted({END, *"ant"}))


def test_split_has_no_repeated_names():
    names = [f"n{i}" for i in range(100)] + ["n1"] * 50
    parts = lab.split_names(names, np.random.default_rng(0))
    assert [len(p) for p in parts] == [60, 20, 20]
    assert sorted(n for p in parts for n in p) == sorted(set(names))
    assert sorted(parts[0]) != sorted(set(names))[:60], "al azar"


def test_mixed():
    b = small()
    text = "".join(n + END for n in SOME)
    alone = np.array([text.count(c) / len(text) for c in b.words])
    assert np.allclose(lab.mixed(b, 1.0), b.P)
    assert np.allclose(lab.mixed(b, 0.0), alone)
    assert np.allclose(lab.mixed(b, 0.3), 0.3 * b.P + 0.7 * alone)


def test_measure_counts_start_and_end():
    b = small()
    P = lab.mixed(b, 0.5)
    i = b.index
    p = [P[i[END], i["a"]], P[i["a"], i["t"]], P[i["t"], i[END]], P[i[END], i["n"]], P[i["n"], i[END]]]
    assert lab.measure(b, P, ["at", "n"]) == pytest.approx(np.prod(p) ** (-1 / 5))


def test_choose_weight_by_validation():
    b = small()
    weights = [0.0, 0.25, 0.5, 0.75, 1.0]
    for valid in (["tta", "aat"], ["ana", "nana"]):
        best = lab.choose_weight(b, valid, weights)
        values = [lab.measure(b, lab.mixed(b, w), valid) for w in weights]
        assert values[weights.index(best)] == min(values)


def test_one_head_is_plain_attention():
    X, Q, K, V = np.random.default_rng(1).normal(size=(4, 6, 6))
    assert np.allclose(lab.multi_head(X, Q, K, V, np.eye(6), 1), attention(X @ Q, X @ K, X @ V)[0])


@pytest.mark.parametrize("heads", [2, 3])
def test_heads_are_independent(heads):
    X, Q, K, V, O = np.random.default_rng(2).normal(size=(5, 6, 6))
    out = lab.multi_head(X, Q, K, V, np.eye(6), heads)
    size = 6 // heads
    for h in range(heads):
        c = slice(h * size, (h + 1) * size)
        assert np.allclose(out[:, c], attention(X @ Q[:, c], X @ K[:, c], X @ V[:, c])[0])
    assert np.allclose(lab.multi_head(X, Q, K, V, O, heads), out @ O)


def test_looks_ahead():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(5, 4))
    assert not lab.looks_ahead(lambda X: attention(X, X, X)[0], X)
    assert lab.looks_ahead(lambda X: attention(X, X, X, causal=False)[0], X)
    assert not lab.looks_ahead(lambda X: np.cumsum(X, axis=0), X)

    def only_the_last(X):  # solo la penúltima fila mira a la última
        out = X.copy()
        out[-2] += X[-1]
        return out

    kept = X.copy()
    assert lab.looks_ahead(only_the_last, X)
    assert np.array_equal(X, kept), "no debe modificar X"


def test_verify_route():
    city = generate_city(5, 5, 5, damage=0.2)
    route = [0]
    while len(route) < 5:
        route.append(next(n for n, _ in city.neighbors(route[-1]) if n not in route))
    time = city.route_time(route)
    check = lab.verify_route
    assert check(city, 0, route[-1], route, time) == []
    assert check(city, 0, route[-1], route, time + 0.5) == []
    assert check(city, 0, route[-1], route, time - 2)
    assert check(city, 1, route[-1], route, time)
    assert check(city, 0, 24, route, time)
    assert check(city, 0, 24, [0, 24], 1.0)
    assert check(city, 0, 0, [0], 0.0) == []
    assert check(city, 0, 24, [], 0.0)
    assert check(city, 0, 24, [0, 999, 24], 1.0)
    assert check(city, 0, 24, [0, -1, 24], 1.0)


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución a la vista")
def test_starter_is_incomplete():
    starter = load("lab")
    with pytest.raises(NotImplementedError):
        starter.split_names(SOME, np.random.default_rng(0))
