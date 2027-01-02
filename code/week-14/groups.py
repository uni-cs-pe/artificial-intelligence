"""Cuánto se parece el gradiente de un grupo al azar al de los 200 edificios, después de 100 pasos."""

import numpy as np

from network import gradients, new_net, train
from soil import buildings


def flat(g) -> np.ndarray:
    return np.concatenate([g.W.ravel(), g.c, g.v, [g.b]])


def noise(size: int, repeats: int = 2000) -> tuple[float, float]:
    """(error típico relativo, fracción de grupos cuyo paso va cuesta abajo)."""
    X, y = buildings(200, np.random.default_rng(14))
    net, rng = train(new_net(2, 8, np.random.default_rng(0)), X, y, 0.5, 100)[0], np.random.default_rng(1)
    full = flat(gradients(net, X, y))
    some = []
    for _ in range(repeats):
        i = rng.integers(len(y), size=size)
        some.append(flat(gradients(net, X[i], y[i])))
    some = np.array(some)
    error = np.sqrt(((some - full) ** 2).sum(axis=1).mean()) / np.linalg.norm(full)
    return float(error), float((some @ full > 0).mean())


if __name__ == "__main__":
    print("ejemplos por grupo  error relativo  va cuesta abajo")
    for size in (1, 4, 16, 64):
        e, down = noise(size)
        print(f"{size:18} {e:15.2f} {down:15.1%}")
