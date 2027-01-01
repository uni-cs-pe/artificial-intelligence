"""Pocos datos, etiquetas con ruido y una red grande: aprender de memoria."""

import numpy as np

from network import accuracy, new_net, predict, train
from soil import buildings

ETA, EPOCHS, HIDDEN = 1.0, 5000, 40


def experiment(seed: int):
    rng = np.random.default_rng(seed)
    small, valid, test = (buildings(n, rng, noise=0.15) for n in (40, 200, 2000))
    net = new_net(2, HIDDEN, rng)
    last, best, train_loss, valid_loss = train(net, *small, ETA, EPOCHS, valid)
    return last, best, train_loss, valid_loss, small, test


def main() -> None:
    last, best, train_loss, valid_loss, small, test = experiment(0)
    print("  época  entrenamiento  validación")
    for epoch in (0, 100, 300, 1000, 3000, EPOCHS):
        print(f"{epoch:7} {train_loss[epoch]:14.3f} {valid_loss[epoch]:11.3f}")
    print("Menor pérdida de validación en la época", int(np.argmin(valid_loss)))
    rows = []
    for seed in range(10):
        last, best, _, _, small, test = experiment(seed)
        rows.append([accuracy(predict(net, X), y) for net in (last, best) for X, y in (small, test)])
    a = np.median(rows, axis=0)
    print("Accuracy, mediana de 10 corridas   entrenamiento  prueba")
    print(f"  la red de la última época        {a[0]:13.3f} {a[1]:7.3f}")
    print(f"  la mejor en validación           {a[2]:13.3f} {a[3]:7.3f}")


if __name__ == "__main__":
    main()
