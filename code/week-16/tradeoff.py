"""Tres definiciones de equidad que no se cumplen a la vez.

Dos grupos con distinta proporción de casos y una puntuación calibrada: entre
los que reciben s, una fracción s es un caso, en los dos grupos.
"""

import numpy as np

from rates import Rates, by_group, show


def fpr_from(prevalence: float, precision: float, fnr: float) -> float:
    """La tasa de falsos positivos que obligan las otras tres cantidades."""
    return prevalence / (1 - prevalence) * (1 - precision) / precision * (1 - fnr)


def calibrated(n: int, a: float, b: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Puntuaciones con media a / (a + b), y casos que ocurren con esa probabilidad."""
    score = rng.beta(a, b, n)
    return score, rng.random(n) < score


def threshold_for(score: np.ndarray, needs: np.ndarray, fnr: float) -> float:
    """El umbral que deja fuera a esa fracción de los casos."""
    return float(np.quantile(score[needs], fnr))


def main() -> None:
    rng = np.random.default_rng(16)
    groups = {"A": calibrated(50000, 2, 3, rng), "B": calibrated(50000, 1, 4, rng)}

    def table(thresholds: dict[str, float]) -> dict[str, Rates]:
        return {g: by_group(s >= thresholds[g], y, np.full(len(s), g))[g] for g, (s, y) in groups.items()}

    print("El mismo umbral, 0.5, para los dos grupos")
    same = table({"A": 0.5, "B": 0.5})
    show(same)
    print("Un umbral por grupo, para que queden fuera por igual")
    show(table({g: threshold_for(s, y, 0.4) for g, (s, y) in groups.items()}))
    print("Si los dos tuvieran precision 0.7 y dejaran fuera al 40 %, entrarían sin necesitarlo:")
    for g, r in same.items():
        print(f"  {g}: {fpr_from(r.prevalence, 0.7, 0.4):.3f}")


if __name__ == "__main__":
    main()
