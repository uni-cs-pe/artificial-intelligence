"""Un solo número que se estima con muestras ruidosas: qué hace cada learning rate."""

import numpy as np

TRUE, NOISE = 7.0, 4.0  # cada muestra es 3 u 11, con la misma probabilidad
RATES = {"fijo en 0.2": lambda n: 0.2, "n^-0.7": lambda n: n ** -0.7, "1/(n+1)^2": lambda n: (n + 1.0) ** -2}


def estimates(rate, samples: int, rng: np.random.Generator) -> np.ndarray:
    """La estimación después de cada muestra, empezando en 0."""
    v, history = 0.0, []
    for n in range(1, samples + 1):
        v += rate(n) * (TRUE + NOISE * rng.choice((-1, 1)) - v)
        history.append(v)
    return np.array(history)


def main() -> None:
    print(f"Muestras de 3 u 11; el valor verdadero es {TRUE:.0f}. Error típico en 500 semillas")
    print(f"{'muestras':>8} " + " ".join(f"{name:>12}" for name in RATES))
    runs = {name: np.array([estimates(rate, 2000, np.random.default_rng(seed)) for seed in range(500)])
            for name, rate in RATES.items()}
    for n in (1, 10, 100, 1000, 2000):
        print(f"{n:8} " + " ".join(f"{np.sqrt(np.mean((run[:, n - 1] - TRUE) ** 2)):12.2f}" for run in runs.values()))


if __name__ == "__main__":
    main()
