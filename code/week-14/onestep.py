"""Un solo peso: la curva de la pérdida y tres tamaños de paso."""

import numpy as np

from neuron import log_loss, sigmoid

# Seis barrios. La feature: cuántas llamadas sobre lo habitual. Ninguna frontera acierta los seis.
CALLS = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0])
NEEDED = np.array([0, 0, 1, 0, 1, 1])


def loss(w: float) -> float:
    return log_loss(sigmoid(w * CALLS), NEEDED)


def slope(w: float) -> float:
    return float(((sigmoid(w * CALLS) - NEEDED) * CALLS).mean())


def curvature(w: float) -> float:
    p = sigmoid(w * CALLS)
    return float((p * (1 - p) * CALLS**2).mean())


def path(eta: float, steps: int, w: float = 0.0) -> list[float]:
    out = [w]
    for _ in range(steps):
        out.append(out[-1] - eta * slope(out[-1]))
    return out


def best() -> float:
    return path(0.5, 2000)[-1]


def main() -> None:
    w = best()
    print(f"Mínimo en w = {w:.4f}, pérdida {loss(w):.4f}, curvatura {curvature(w):.4f}, límite del paso {2 / curvature(w):.2f}")
    print("   eta   w después de 1, 2, 3, 4, 5 y 200 pasos                    pérdida al final")
    for eta in (0.05, 0.5, 4.0):
        p = path(eta, 200)
        print(f"{eta:6}  " + "".join(f"{p[i]:9.4f}" for i in (1, 2, 3, 4, 5, 200)) + f"{loss(p[-1]):14.4f}")


if __name__ == "__main__":
    main()
