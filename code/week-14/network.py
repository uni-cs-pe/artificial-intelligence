"""Una red con una capa oculta para decidir entre dos clases."""

from dataclasses import dataclass

import numpy as np

from neuron import log_loss, sigmoid


@dataclass
class Net:
    """W: entradas x ocultas; c: sesgos ocultos; v: ocultas; b: sesgo de salida."""

    W: np.ndarray
    c: np.ndarray
    v: np.ndarray
    b: float

    def copy(self) -> "Net":
        return Net(self.W.copy(), self.c.copy(), self.v.copy(), self.b)


def new_net(inputs: int, hidden: int, rng: np.random.Generator) -> Net:
    """Pesos al azar: si empezaran iguales, todas las neuronas ocultas aprenderían lo mismo."""
    return Net(rng.normal(size=(inputs, hidden)) / np.sqrt(inputs), np.zeros(hidden),
               rng.normal(size=hidden) / np.sqrt(hidden), 0.0)


def predict(net: Net, X: np.ndarray) -> np.ndarray:
    return sigmoid(np.tanh(X @ net.W + net.c) @ net.v + net.b)


def gradients(net: Net, X: np.ndarray, y: np.ndarray) -> Net:
    """Backprop: el error viaja de la salida a los pesos de entrada."""
    H = np.tanh(X @ net.W + net.c)                  # hacia adelante
    p = sigmoid(H @ net.v + net.b)
    d_out = (p - y) / len(y)                        # hacia atrás
    d_hidden = np.outer(d_out, net.v) * (1 - H**2)
    return Net(X.T @ d_hidden, d_hidden.sum(axis=0), H.T @ d_out, float(d_out.sum()))


def train(net: Net, X, y, eta: float, epochs: int, valid=None) -> tuple[Net, Net, list[float], list[float]]:
    """Devuelve la última red, la de menor pérdida en `valid` y las dos curvas de pérdida."""
    net = net.copy()
    best, train_loss, valid_loss = net.copy(), [], []
    for epoch in range(epochs + 1):
        train_loss.append(log_loss(predict(net, X), y))
        if valid is not None:
            valid_loss.append(log_loss(predict(net, valid[0]), valid[1]))
            if valid_loss[-1] == min(valid_loss):
                best = net.copy()
        if epoch < epochs:
            g = gradients(net, X, y)
            net.W -= eta * g.W
            net.c -= eta * g.c
            net.v -= eta * g.v
            net.b -= eta * g.b
    return net, best, train_loss, valid_loss


def accuracy(p: np.ndarray, y: np.ndarray) -> float:
    return float(((p >= 0.5) == y).mean())
