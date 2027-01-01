"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "digits.py").exists() else "lab"


def load(folder):
    name = f"{folder}_digits"
    spec = importlib.util.spec_from_file_location(name, HERE / folder / "digits.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclass lo busca ahí
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)


def test_split():
    X = np.arange(100.0)[:, None] * np.ones(64)
    parts = lab.split(X, np.arange(100), np.random.default_rng(0))
    assert [len(y) for _, y in parts] == [60, 20, 20]
    assert all((A[:, 0] == a).all() for A, a in parts), "cada dibujo con su etiqueta"
    everyone = np.concatenate([a for _, a in parts])
    assert sorted(everyone) == list(range(100)) and list(everyone) != list(range(100))


def test_forward():
    rng = np.random.default_rng(1)
    net, X = lab.new_net(5, rng), rng.normal(size=(7, 64))
    H, P = lab.forward(net, X)
    assert H.shape == (7, 5) and P.shape == (7, 10)
    assert np.allclose(H, np.tanh(X @ net.W + net.c)) and np.allclose(P.sum(axis=1), 1)
    out = H @ net.V + net.b
    assert np.allclose(np.log(P[:, 3] / P[:, 8]), out[:, 3] - out[:, 8])


def test_forward_does_not_overflow():
    net = lab.new_net(5, np.random.default_rng(1))
    net.b[:] = np.arange(10) * 1000
    with np.errstate(all="raise", under="ignore"):
        P = lab.forward(net, np.zeros((2, 64)))[1]
    assert np.allclose(P[:, 9], 1)


def test_loss():
    P = np.full((4, 10), 0.1)
    assert lab.loss(P, np.array([0, 3, 3, 9])) == pytest.approx(np.log(10))
    P = np.array([[0.5, 0.5] + [0] * 8, [0.25, 0.75] + [0] * 8])
    assert lab.loss(P, np.array([0, 0])) == pytest.approx((np.log(2) + np.log(4)) / 2)


def test_given_gradient_matches_finite_differences():
    rng = np.random.default_rng(2)
    net, X, y = lab.new_net(4, rng), rng.normal(size=(5, 64)), rng.integers(10, size=5)
    g, step = lab.gradients(net, X, y), 1e-6
    for name in ("W", "c", "V", "b"):
        value, slope = getattr(net, name), getattr(g, name)
        for _ in range(6):
            index = tuple(int(rng.integers(n)) for n in value.shape)
            old, sides = value[index], []
            for sign in (1, -1):
                value[index] = old + sign * step
                sides.append(lab.loss(lab.forward(net, X)[1], y))
            value[index] = old
            assert slope[index] == pytest.approx((sides[0] - sides[1]) / (2 * step), abs=1e-6)


def test_one_step_of_training():
    """Un solo grupo con todos los ejemplos: el orden no importa y el paso es exacto."""
    rng = np.random.default_rng(3)
    net, data = lab.new_net(6, rng), lab.make_digits(30, rng)
    g, before = lab.gradients(net, *data), net.copy()
    out, a, b = lab.train(net, data, data, eta=0.1, epochs=1, batch=30, rng=rng)
    for name in ("W", "c", "V", "b"):
        assert np.allclose(getattr(out, name), getattr(before, name) - 0.1 * getattr(g, name))
        assert (getattr(net, name) == getattr(before, name)).all(), "no debe cambiar la red recibida"
    assert len(a) == len(b) == 1 and a[0] == pytest.approx(lab.loss(lab.forward(out, data[0])[1], data[1]))


def test_training_learns_and_keeps_the_best():
    rng = np.random.default_rng(4)
    parts = lab.split(*lab.make_digits(2000, rng), rng)
    net, a, b = lab.train(lab.new_net(20, rng), parts[0], parts[1], eta=0.3, epochs=30, batch=32, rng=rng)
    assert a[-1] < a[0] / 3 and len(a) == len(b) == 30
    assert lab.loss(lab.forward(net, parts[1][0])[1], parts[1][1]) == pytest.approx(min(b))
    C = lab.confusion_matrix(net, *parts[2])
    assert C.shape == (10, 10) and C.sum() == 400 and np.trace(C) / 400 > 0.55
    assert (C.sum(axis=1) == np.bincount(parts[2][1], minlength=10)).all(), "las filas son los dígitos verdaderos"


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
def test_starter_is_unfinished():
    with pytest.raises(NotImplementedError):
        load("lab").loss(np.full((1, 10), 0.1), np.array([0]))
