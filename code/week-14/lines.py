"""Hasta dónde llega una recta con los edificios, y por qué una neurona ni siquiera llega ahí."""

from collections import Counter

import numpy as np

from network import accuracy, new_net, predict, train
from neuron import fit, log_loss, sigmoid
from soil import buildings


def squares(side: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """El cuadrado entero en celdas iguales, con la regla sin etiquetas al revés."""
    axis = (np.arange(side) + 0.5) * 2 / side - 1
    G = np.array([[a, b] for a in axis for b in axis])
    return G, (G[:, 0] * G[:, 1] > 0).astype(int)


def best_line() -> tuple[float, int, float]:
    """(accuracy, ángulo, corte) de la mejor recta, probando ángulos y cortes."""
    G, y = squares(200)
    top = (0.0, 0, 0.0)
    for angle in range(0, 180, 5):
        side = G @ np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        for cut in np.linspace(-1.4, 1.4, 281):
            hit = ((side > cut) == y).mean()
            top = max(top, (float(max(hit, 1 - hit)), angle, float(cut)))
    return top


def band(a: float, b: float) -> float:
    """Dice daño fuera de la franja a < x1 + x2 < b."""
    G, y = squares()
    s = G.sum(axis=1)
    return float((((s < a) | (s > b)) == y).mean())


def corner(X: np.ndarray, scale: float) -> np.ndarray:
    """La neurona que corta una esquina, x1 + x2 > 2/3, con pesos cada vez más grandes."""
    return sigmoid(scale * (X.sum(axis=1) - 2 / 3))


def main() -> None:
    hit, angle, cut = best_line()
    print(f"Sin etiquetas al revés: la mejor recta acierta {hit:.3f}; una franja diagonal, {band(-2 / 3, 2 / 3):.3f}")
    rng = np.random.default_rng(14)
    (X, y), (Xt, yt) = buildings(200, rng), buildings(1000, rng)
    w, b, _ = fit(X, y, 0.5, 2000)
    one = train(new_net(2, 1, np.random.default_rng(0)), X, y, 0.5, 4000)[0]
    low, high = sorted(float(v) for v in sigmoid(np.array([-1, 1]) * one.v[0] + one.b))
    print("                                 pérdida  accuracy en prueba")
    rows = [("la neurona entrenada", sigmoid(X @ w + b), sigmoid(Xt @ w + b))]
    rows += [(f"cortar la esquina, pesos {s}", corner(X, s), corner(Xt, s)) for s in (1, 4)]
    rows += [("una red con 1 oculta", predict(one, X), predict(one, Xt))]
    for name, p, pt in rows:
        print(f"{name:32} {log_loss(p, y):7.3f} {accuracy(pt, yt):11.3f}")
    print(f"Lo que puede decir la red con 1 oculta: entre {low:.2f} y {high:.2f}")
    ends = [(round(log_loss(predict(n, X), y), 3), round(accuracy(predict(n, Xt), yt), 3))
            for n in (train(new_net(2, 2, np.random.default_rng(seed)), X, y, 0.5, 4000)[0] for seed in range(20))]
    print("Con 2 ocultas, dónde terminan 20 inicios")
    for end, times in sorted(Counter(ends).items()):
        print(f"  pérdida {end[0]:.3f}, accuracy en prueba {end[1]:.3f}: {times}")


if __name__ == "__main__":
    main()
