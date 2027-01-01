"""Datos simulados que una recta no separa: tipo de suelo y altura del edificio."""

import numpy as np

from network import accuracy, new_net, predict, train
from neuron import fit, sigmoid


def buildings(n: int, rng: np.random.Generator, noise: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Dos features en [-1, 1]: suelo (de firme a blando) y altura (de bajo a alto).

    Regla inventada y simplificada: sufre daño el alto en suelo blando y el bajo
    en suelo firme. Una fracción `noise` de las etiquetas está al revés.
    """
    X = rng.uniform(-1, 1, size=(n, 2))
    y = (X[:, 0] * X[:, 1] > 0).astype(int)
    return X, np.where(rng.random(n) < noise, 1 - y, y)


def main() -> None:
    rng = np.random.default_rng(14)
    (X, y), (Xt, yt) = buildings(200, rng), buildings(1000, rng)
    w, b, history = fit(X, y, 0.5, 2000)
    print(f"Una neurona: accuracy {accuracy(sigmoid(X @ w + b), y):.3f} en entrenamiento, {accuracy(sigmoid(Xt @ w + b), yt):.3f} en prueba")
    print("Una capa oculta, 20 inicios al azar: accuracy en prueba")
    for hidden in (1, 2, 4, 8):
        scores = [accuracy(predict(train(new_net(2, hidden, np.random.default_rng(seed)), X, y, 0.5, 4000)[0], Xt), yt)
                  for seed in range(20)]
        print(f"  {hidden} ocultas: mediana {np.median(scores):.3f}, peor {min(scores):.3f}, mejor {max(scores):.3f}")


if __name__ == "__main__":
    main()
