"""Comprueba lo que afirman las secciones que amplían el capítulo."""

import numpy as np
import pytest

import branch
import wrong
from band import layers
from baseline import constant_loss
from capacity import SIZES, curves
from costs import cheapest, cost, logit
from filters import EDGE, MOVED, WALL, slide
from groups import noise
from lines import band, best_line, corner
from memory import snapshots
from network import accuracy, new_net, predict, train
from neuron import X as TOWN, Y as SENT, fit, log_loss, sigmoid
from onestep import best, curvature, loss, path, slope
from rare import calls
from soil import buildings
from triangle import net as triangle


def test_second_step_of_the_four_districts():
    w, b, _ = fit(TOWN, SENT, 0.5, 2)
    assert np.allclose(w, [-0.0827, 0.3944], atol=1e-4) and b == pytest.approx(-0.0455, abs=1e-4)


def test_step_size():
    w = best()
    assert slope(w) == pytest.approx(0, abs=1e-9) and loss(w) < min(loss(w - 0.1), loss(w + 0.1))
    limit = 2 / curvature(w)
    assert abs(path(0.9 * limit, 500, w + 0.01)[-1] - w) < 1e-6
    assert abs(path(1.1 * limit, 500, w + 0.01)[-1] - w) > 0.1
    step = 1e-4
    assert curvature(0.3) == pytest.approx((slope(0.3 + step) - slope(0.3 - step)) / (2 * step), abs=1e-6)


def test_lines_and_bands():
    hit, angle, cut = best_line()
    assert hit == pytest.approx(2 / 3, abs=0.005) and angle in (45, 135)
    assert band(-2 / 3, 2 / 3) == pytest.approx(5 / 6, abs=0.005)
    X, y = buildings(200, np.random.default_rng(14))
    w, b, history = fit(X, y, 0.5, 2000)
    assert accuracy(corner(X, 1), y) > accuracy(sigmoid(X @ w + b), y) and log_loss(corner(X, 1), y) > history[-1]


def test_one_hidden_neuron_is_still_a_line():
    X, y = buildings(200, np.random.default_rng(14))
    net = train(new_net(2, 1, np.random.default_rng(0)), X, y, 0.5, 1000)[0]
    grid = np.random.default_rng(1).uniform(-1, 1, size=(5000, 2))
    yes, side = predict(net, grid) >= 0.5, grid @ net.W[:, 0]
    low, high = sorted((side[yes], side[~yes]), key=np.min)
    assert low.max() < high.min()


def test_band_network():
    assert layers(4.0)[3] > 0.9 and layers(1.0)[3] < 0.1 and layers(7.0)[3] < 0.1
    assert layers(2.0)[3] == pytest.approx(0.5, abs=1e-3) and layers(6.0)[3] == pytest.approx(0.5, abs=1e-3)


def test_branch_adds_both_paths():
    step, d = 1e-6, branch.backward(branch.U)
    slope_u = (branch.forward(branch.U + step)["L"] - branch.forward(branch.U - step)["L"]) / (2 * step)
    assert d["u"] == pytest.approx(slope_u, abs=1e-6) and d["h"] == d["via1"] + d["via2"] and d["via1"] < 0 < d["via2"]


def test_wrong_gradients_are_caught():
    net = new_net(2, 3, np.random.default_rng(5))
    net.W *= 3
    X, y = buildings(6, np.random.default_rng(3))
    for bug, clean in (("ninguno", "Wcvb"), ("sin la derivada de tanh", "vb"), ("sin promediar", ""), ("entrada equivocada", "Wcb")):
        g = wrong.broken(net, X, y, bug)
        for name in "Wcvb":
            assert (abs(wrong.ratio(net, g, X, y, name) - 1) < 1e-4) == (name in clean), (bug, name)


def test_noise_halves_with_four_times_the_examples():
    errors = [noise(size, 1000)[0] for size in (4, 16, 64)]
    assert errors[0] / errors[1] == pytest.approx(2, abs=0.25) and errors[1] / errors[2] == pytest.approx(2, abs=0.25)


def test_choosing_the_size():
    rows, nets, valid, test = curves(0)
    k = int(np.argmin(rows[:, 1]))
    assert SIZES[k] == 4 and (np.diff(rows[:, 0]) < 0).all()
    assert log_loss(predict(nets[k], test[0]), test[1]) > rows[k, 1]


def test_memory_learns_the_wrong_labels_last():
    (X, y), flipped, _, nets = snapshots()
    hits = [((predict(n, X) >= 0.5) == y) for n in nets]
    assert flipped.sum() == 8 and hits[1][flipped].sum() <= 4 and hits[1][~flipped].sum() >= 27 and hits[3].all()


def test_costs_and_repaired_score():
    (score, y), (fresh, truth) = calls(10000, np.random.default_rng(14)), calls(10000, np.random.default_rng(15))
    assert cheapest(score, y, 5) > cheapest(score, y, 50) > cheapest(score, y, 500)
    w, b, _ = fit(logit(score)[:, None], y, 0.3, 5000)
    fixed = sigmoid(logit(fresh) * w[0] + b)
    assert log_loss(fixed, truth) < log_loss(np.full(len(truth), y.mean()), truth) < log_loss(fresh, truth)
    assert cost(fixed, truth, 1 / 51, 50) < cost(fresh, truth, 0.5, 50) < cost(fresh, truth, 1 / 51, 50)


def test_filters():
    out, moved = slide(WALL, EDGE), slide(MOVED, EDGE)
    assert out[0].tolist() == [3, 3, 0, 0] and (moved[:, 1:] == out[:, :-1]).all() and not slide(WALL, EDGE.T).any()


def test_triangle_and_baseline():
    said = predict(triangle(3), np.array([[1, 1], [3, 3], [-1, 2], [0.1, 0.1]], dtype=float)) >= 0.5
    assert said.tolist() == [True, False, False, False]
    q = np.linspace(0.001, 0.999, 999)
    assert q[np.argmin([constant_loss(v, 0.02) for v in q])] == pytest.approx(0.02, abs=1e-3)
