"""Laboratorio 14: una red que reconoce dígitos de 8 x 8, con diez salidas.

En los apuntes la salida es una probabilidad. Aquí son diez, una por dígito, y
suman 1. Los dibujos y el gradiente vienen dados; lo demás se completa.
"""

from dataclasses import dataclass

import numpy as np

from shapes import DIGITS


@dataclass
class Net:
    """W: 64 x ocultas; c: ocultas; V: ocultas x 10; b: 10."""

    W: np.ndarray
    c: np.ndarray
    V: np.ndarray
    b: np.ndarray

    def copy(self) -> "Net":
        return Net(*(a.copy() for a in (self.W, self.c, self.V, self.b)))


def new_net(hidden: int, rng: np.random.Generator) -> Net:
    return Net(rng.normal(size=(64, hidden)) / 8, np.zeros(hidden),
               rng.normal(size=(hidden, 10)) / np.sqrt(hidden), np.zeros(10))


def make_digits(n: int, rng: np.random.Generator, noise: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """n dibujos de 64 píxeles, corridos hasta un píxel en cada sentido y con ruido."""
    y = rng.integers(10, size=n)
    shifts = rng.integers(-1, 2, size=(n, 2))
    X = np.array([np.roll(DIGITS[d], tuple(move), axis=(0, 1)).ravel() for d, move in zip(y, shifts)])
    return X + rng.normal(scale=noise, size=X.shape), y


def split(X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """[entrenamiento, validación, prueba], con 60, 20 y 20 % de los ejemplos, al azar.

    Cada ejemplo queda en un solo conjunto y con su etiqueta.
    """
    # TODO 1
    raise NotImplementedError


def forward(net: Net, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(H, P): H = tanh(X W + c), de n x ocultas; P, de n x 10, con filas que suman 1.

    Si la fila de salidas es o = H V + b, la probabilidad del dígito k es
    exp(o_k) dividido entre la suma de exp(o_j) para los diez dígitos.
    """
    # TODO 2: con o = 1000, exp(o) desborda. Restar a cada fila su máximo antes
    # de exponenciar no cambia el resultado. ¿Por qué?
    raise NotImplementedError


def loss(P: np.ndarray, y: np.ndarray) -> float:
    """Promedio de -log de la probabilidad que se le dio al dígito correcto."""
    # TODO 3
    raise NotImplementedError


def gradients(net: Net, X: np.ndarray, y: np.ndarray) -> Net:
    """Dado. La derivada respecto de las salidas vuelve a ser "lo que dije menos lo que era"."""
    H, P = forward(net, X)
    d_out = P.copy()
    d_out[np.arange(len(y)), y] -= 1
    d_out /= len(y)
    d_hidden = d_out @ net.V.T * (1 - H**2)
    return Net(X.T @ d_hidden, d_hidden.sum(axis=0), H.T @ d_out, d_out.sum(axis=0))


def train(net: Net, train_set, valid_set, eta: float, epochs: int, batch: int, rng: np.random.Generator):
    """Descenso de gradiente por grupos. Devuelve (red elegida, curva de entrenamiento, curva de validación).

    Cada época baraja los ejemplos y da un paso por cada grupo de `batch`; el
    último puede ser más chico. Las dos curvas tienen la pérdida después de cada
    época, y la red elegida es la de menor pérdida de validación. No cambia la
    red recibida.
    """
    # TODO 4
    raise NotImplementedError


def confusion_matrix(net: Net, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """C[i, j]: cuántos dibujos del dígito i la red llamó j."""
    # TODO 5
    raise NotImplementedError
