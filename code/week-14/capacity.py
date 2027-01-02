"""Elegir cuántas neuronas ocultas: se entrena con unos datos, se elige con otros y se mide con otros."""

import numpy as np

from network import accuracy, new_net, predict, train
from neuron import log_loss
from soil import buildings

SIZES = (1, 2, 4, 8, 16, 32)


def curves(seed: int, epochs: int = 4000):
    """Pérdidas de entrenamiento y validación, y las redes, para cada tamaño."""
    rng = np.random.default_rng(seed)
    small, valid, test = (buildings(n, rng, noise=0.15) for n in (150, 150, 2000))
    nets = [train(new_net(2, h, np.random.default_rng(seed)), *small, 1.0, epochs)[0] for h in SIZES]
    rows = [[log_loss(predict(n, A), a) for A, a in (small, valid)] for n in nets]
    return np.array(rows), nets, valid, test


def main() -> None:
    rows, nets, valid, test = curves(0)
    print("ocultas  entrenamiento  validación")
    for h, (a, b) in zip(SIZES, rows):
        print(f"{h:7} {a:14.3f} {b:11.3f}")
    k = int(np.argmin(rows[:, 1]))
    print(f"Se elige {SIZES[k]}. Recién ahora se mide con la prueba:")
    for name, (X, y) in (("validación", valid), ("prueba", test)):
        p = predict(nets[k], X)
        print(f"  {name:11} pérdida {log_loss(p, y):.3f}, accuracy {accuracy(p, y):.3f}")


if __name__ == "__main__":
    main()
