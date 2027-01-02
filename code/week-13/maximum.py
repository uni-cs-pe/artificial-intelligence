"""El máximo de varias estimaciones con ruido sale alto, aunque cada una sea justa."""

import numpy as np


def biased_maximum(actions: int, half: int, trials: int, rng: np.random.Generator) -> tuple[float, float]:
    """Todas las acciones valen 0 y cada muestra es -1 o +1. Hay 2 * half por acción.

    Devuelve la media del máximo de los promedios, y la media cuando una mitad de
    las muestras elige la acción y la otra mitad dice cuánto vale.
    """
    means = rng.choice((-1.0, 1.0), size=(trials, 2, half, actions)).mean(axis=2)
    best = means[:, 0].argmax(axis=1)
    return float(means.mean(axis=1).max(axis=1).mean()), float(means[np.arange(trials), 1, best].mean())


def main() -> None:
    rng = np.random.default_rng(0)
    print("Todas las acciones valen 0. Media de 20000 repeticiones")
    print(f"{'acciones':>8} {'muestras':>9} {'máximo':>8} {'elegir y medir aparte':>22}")
    for actions, samples in ((2, 10), (4, 10), (16, 10), (4, 100), (16, 100)):
        one, two = biased_maximum(actions, samples // 2, 20000, rng)
        print(f"{actions:8} {samples:9} {one:8.2f} {round(two, 2) + 0.0:22.2f}")


if __name__ == "__main__":
    main()
