"""Qué va aprendiendo la red de overfit.py: primero la regla, después las etiquetas equivocadas."""

import numpy as np

from network import accuracy, new_net, predict, train
from overfit import ETA, HIDDEN
from soil import buildings

EPOCHS = (0, 69, 1000, 5000)


def snapshots():
    """Los 40 ejemplos, cuáles están al revés, la prueba y la red en cada época. Repite experiment(0)."""
    rng = np.random.default_rng(0)
    small, _, test = (buildings(n, rng, noise=0.15) for n in (40, 200, 2000))
    wrong = (small[0][:, 0] * small[0][:, 1] > 0).astype(int) != small[1]
    start = new_net(2, HIDDEN, rng)
    return small, wrong, test, [train(start, *small, ETA, e)[0] for e in EPOCHS]


def main() -> None:
    (X, y), wrong, (Xt, yt), nets = snapshots()
    print(f"{wrong.sum()} de {len(y)} etiquetas están al revés")
    print(" época  acierta las buenas  repite las equivocadas  accuracy en prueba  seguridad al fallar")
    for epoch, net in zip(EPOCHS, nets):
        hit, pt = (predict(net, X) >= 0.5) == y, predict(net, Xt)
        sure = np.maximum(pt, 1 - pt)[(pt >= 0.5) != yt]
        print(f"{epoch:6} {hit[~wrong].sum():13} de {(~wrong).sum()} {hit[wrong].sum():17} de {wrong.sum()} {accuracy(pt, yt):19.3f} {np.median(sure):20.4f}")


if __name__ == "__main__":
    main()
