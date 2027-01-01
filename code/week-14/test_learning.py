import numpy as np
import pytest

from graph import backward, forward
from network import Net, accuracy, gradients, new_net, predict, train
from neuron import X, Y, fit, log_loss, sigmoid
from overfit import experiment
from rare import calls, confusion, rates
from selection import best_guesser
from soil import buildings


def test_neuron_first_step():
    w, b, history = fit(X, Y, 0.5, 1)
    assert np.allclose(w, [0, 0.25]) and b == 0 and history[0] == pytest.approx(np.log(2))
    history = fit(X, Y, 0.5, 300)[2]
    assert (np.diff(history) < 0).all()


@pytest.mark.parametrize("seed", range(10))
def test_chain_backprop(seed):
    u, v, x = np.random.default_rng(seed).normal(size=3)
    y, step = seed % 2, 1e-6
    d = backward(u, v, x, y)
    assert d["u"] == pytest.approx((forward(u + step, v, x, y)["L"] - forward(u - step, v, x, y)["L"]) / (2 * step), abs=1e-6)
    assert d["v"] == pytest.approx((forward(u, v + step, x, y)["L"] - forward(u, v - step, x, y)["L"]) / (2 * step), abs=1e-6)


@pytest.mark.parametrize("seed", range(5))
def test_network_gradients_match_finite_differences(seed):
    rng = np.random.default_rng(seed)
    net, points, y = new_net(3, 4, rng), rng.normal(size=(6, 3)), rng.integers(2, size=6)
    g, step = gradients(net, points, y), 1e-6
    for name in ("W", "c", "v", "b"):
        value = np.asarray(getattr(net, name), dtype=float)
        for index in np.ndindex(value.shape):
            sides = []
            for sign in (1, -1):
                moved = value.copy()
                moved[index] += sign * step
                parts = {"W": net.W, "c": net.c, "v": net.v, "b": net.b} | {name: moved}
                sides.append(log_loss(predict(Net(**parts), points), y))
            assert np.asarray(getattr(g, name))[index] == pytest.approx((sides[0] - sides[1]) / (2 * step), abs=1e-6)


def test_a_hidden_layer_beats_the_line():
    rng = np.random.default_rng(14)
    (A, a), (B, b) = buildings(200, rng), buildings(1000, rng)
    w, c, _ = fit(A, a, 0.5, 1000)
    net = train(new_net(2, 8, np.random.default_rng(0)), A, a, 0.5, 4000)[0]
    assert accuracy(sigmoid(B @ w + c), b) < 0.65 and accuracy(predict(net, B), b) > 0.85


def test_equal_weights_stay_equal():
    net = Net(np.ones((2, 3)), np.zeros(3), np.ones(3), 0.0)
    A, a = buildings(50, np.random.default_rng(0))
    out = train(net, A, a, 0.5, 100)[0]
    assert np.allclose(out.W, out.W[:, :1]) and np.allclose(out.v, out.v[0])


def test_overfitting():
    last, best, train_loss, valid_loss, _, _ = experiment(0)
    assert train_loss[-1] < 0.05 < 1 < valid_loss[-1]
    assert np.argmin(valid_loss) < 500


def test_choosing_among_guessers_and_rare_class():
    chosen, fresh = best_guesser(1000, 50, np.random.default_rng(0))
    assert chosen > 0.65 and abs(fresh - 0.5) < 0.03
    score, y = calls(5000, np.random.default_rng(0))
    tp, fp, fn, tn = confusion(score >= 0.5, y)
    assert tp + fp + fn + tn == 5000 and tp + fn == y.sum()
    assert rates(*confusion(np.zeros(5000), y))[0] > 0.97
