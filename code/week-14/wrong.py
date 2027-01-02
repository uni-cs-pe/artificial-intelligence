"""Gradientes mal escritos: la red igual aprende algo, y una comprobación los delata."""

import numpy as np

from network import Net, accuracy, gradients, new_net, predict
from neuron import log_loss, sigmoid
from soil import buildings


def broken(net: Net, X, y, bug: str) -> Net:
    """El gradiente de network.py con un error a propósito."""
    H = np.tanh(X @ net.W + net.c)
    d_out = sigmoid(H @ net.v + net.b) - y
    if bug != "sin promediar":
        d_out = d_out / len(y)
    d_hidden = np.outer(d_out, net.v)
    if bug != "sin la derivada de tanh":
        d_hidden = d_hidden * (1 - H**2)
    d_v = (X[:, :1] if bug == "entrada equivocada" else H).T @ d_out
    return Net(X.T @ d_hidden, d_hidden.sum(axis=0), d_v * np.ones(len(net.v)), float(d_out.sum()))


BUGS = ("ninguno", "sin la derivada de tanh", "sin promediar", "entrada equivocada")


def ratio(net: Net, g: Net, X, y, name: str, step: float = 1e-5) -> float:
    """Lo que dice `g` dividido entre lo medido, para el primer número de un parámetro."""
    sides = []
    for sign in (1, -1):
        moved = net.copy()
        if name == "b":
            moved.b += sign * step
        else:
            getattr(moved, name).flat[0] += sign * step
        sides.append(log_loss(predict(moved, X), y))
    said = g.b if name == "b" else getattr(g, name).flat[0]
    return float(said / ((sides[0] - sides[1]) / (2 * step)))


def learn(bug: str, seed: int, X, y, eta: float = 0.5, epochs: int = 4000) -> Net:
    net = new_net(2, 8, np.random.default_rng(seed))
    for _ in range(epochs):
        g = broken(net, X, y, bug)
        net = Net(net.W - eta * g.W, net.c - eta * g.c, net.v - eta * g.v, net.b - eta * g.b)
    return net


def main() -> None:
    rng = np.random.default_rng(14)
    (X, y), (Xt, yt) = buildings(200, rng), buildings(1000, rng)
    print("20 inicios, 8 ocultas: accuracy en prueba")
    for bug in (BUGS[0], BUGS[3], BUGS[1]):
        s = [accuracy(predict(learn(bug, seed, X, y), Xt), yt) for seed in range(20)]
        print(f"  error: {bug:24} mediana {np.median(s):.3f}, peor {min(s):.3f}, mejor {max(s):.3f}")
    net, few, labels = new_net(2, 3, np.random.default_rng(5)), X[:6], y[:6]
    net.W *= 3  # lejos de 0, donde la derivada de tanh ya no es casi 1
    print("Lo calculado entre lo medido, red de 3 ocultas y 6 ejemplos")
    print(f"{'error':26}" + "".join(f"{n:>8}" for n in ("W", "c", "v", "b")))
    for bug in BUGS:
        g = broken(net, few, labels, bug)
        print(f"{bug:26}" + "".join(f"{ratio(net, g, few, labels, n):8.2f}" for n in ("W", "c", "v", "b")))


if __name__ == "__main__":
    main()
