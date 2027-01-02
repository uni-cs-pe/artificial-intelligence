"""Tres neuronas ocultas, una por lado: la red dice sí solo dentro de un triángulo."""

import numpy as np

from network import Net, predict

POINTS = ((1, 1), (3, 3), (-1, 2), (0.1, 0.1))


def net(k: float) -> Net:
    """Lados x1 > 0, x2 > 0 y x1 + x2 < 4. Con k grande, cada tanh se acerca a un escalón."""
    return Net(k * np.array([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]]), k * np.array([0.0, 0.0, 4.0]), np.array([5.0, 5.0, 5.0]), -10.0)


if __name__ == "__main__":
    for k in (3, 30):
        print(f"k = {k}:", "  ".join(f"{p} {predict(net(k), np.array([p], dtype=float))[0]:.3f}" for p in POINTS))
