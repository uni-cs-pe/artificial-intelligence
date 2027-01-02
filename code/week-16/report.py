"""Las cuentas de los ejercicios resueltos."""

import numpy as np

from small import margin
from tradeoff import fpr_from


def coin_survey(truth: float, n: int, rng: np.random.Generator) -> float:
    """Cara: la persona dice la verdad. Sello: lanza otra vez y dice sí si sale cara. Devuelve la estimación."""
    honest, second = rng.random((2, n)) < 0.5
    says_yes = np.where(honest, rng.random(n) < truth, second)
    return float((says_yes.mean() - 0.25) / 0.5)


CELLS = {("cerca", "de día"): (5, 50), ("cerca", "de noche"): (25, 50), ("lejos", "de día"): (25, 50), ("lejos", "de noche"): (5, 50)}


def rate(label: str) -> float:
    """Qué parte queda fuera entre todos los que tienen esa etiqueta."""
    rows = [v for key, v in CELLS.items() if label in key]
    return sum(f for f, _ in rows) / sum(n for _, n in rows)


def main() -> None:
    print("El folleto: precision 0.8 y FNR 0.1. FPR con prevalencia 0.1: {:.3f}; con 0.3: {:.3f}".format(fpr_from(0.1, 0.8, 0.1), fpr_from(0.3, 0.8, 0.1)))
    yes = 420 / 1200
    print(f"La encuesta: {yes:.3f} dice que sí, estimación {(yes - 0.25) / 0.5:.3f}, margen {2 * margin(yes, 1200):.3f}; "
          f"preguntando directo, margen {margin(0.2, 1200):.3f}")
    runs = [coin_survey(0.2, 1200, np.random.default_rng(s)) for s in range(4000)]
    print(f"  4000 encuestas con 0.2 de verdad: promedio {np.mean(runs):.3f}, 1.96 desviaciones {1.96 * np.std(runs):.3f}")
    print("  P(es verdad | dice sí) = {:.3f}".format(0.2 * 0.75 / yes))
    print("Los cruces: " + ", ".join(f"{g} {rate(g):.2f}" for g in ("cerca", "lejos", "de día", "de noche")))
    print("  " + ", ".join(f"{a} {b} {f / n:.2f} ± {margin(f / n, n):.2f}" for (a, b), (f, n) in CELLS.items()))


if __name__ == "__main__":
    main()
