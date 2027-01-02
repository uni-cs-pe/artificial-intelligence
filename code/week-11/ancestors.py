"""Remuestrear también gasta: con pesos iguales, cuántas de las primeras siguen teniendo copias."""

import numpy as np


def survivors(n: int, rounds: int, rng: np.random.Generator) -> list[int]:
    """De n números distintos, cuántos quedan después de sortear n con reemplazo, una y otra vez."""
    kept, out = np.arange(n), []
    for _ in range(rounds):
        kept = kept[rng.integers(n, size=n)]
        out.append(len(np.unique(kept)))
    return out


def main() -> None:
    runs = np.mean([survivors(1000, 100, np.random.default_rng(s)) for s in range(50)], axis=0)
    print("1000 al comienzo; promedio de 50 semillas")
    for t in (1, 2, 5, 10, 30, 100):
        print(f"después de {t:3} sorteos quedan {runs[t - 1]:5.0f} distintas")


if __name__ == "__main__":
    main()
