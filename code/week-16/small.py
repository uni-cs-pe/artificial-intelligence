"""Cuánto se puede creer una tasa medida en pocos casos."""

import math

import numpy as np

TRUE = 0.3  # la misma tasa verdadera en los veinte distritos
CASES = (10, 20, 50, 200, 1000)


def margin(rate: float, n: int) -> float:
    """El margen de 95 % de la semana 10."""
    return 1.96 * math.sqrt(rate * (1 - rate) / n)


def largest_hidden(n: int) -> float:
    """La mayor tasa que todavía deja 0 casos en n con probabilidad 0.05."""
    return 1 - 0.05 ** (1 / n)


def districts(n: int, rng: np.random.Generator, groups: int = 20) -> np.ndarray:
    """La tasa observada en cada distrito, con n casos en cada uno."""
    return rng.binomial(n, TRUE, groups) / n


def main() -> None:
    print("Una tasa de 0.5, según cuántos casos hay")
    for n in (4, 20, 50, 100, 400):
        print(f"  {n:4} casos: margen {margin(0.5, n):.2f}")
    print("Veinte distritos iguales, con tasa verdadera 0.3. Medianas de 2000 repeticiones")
    print("  casos por distrito   el mejor  el peor  diferencia")
    rng = np.random.default_rng(16)
    for n in CASES:
        runs = np.array([districts(n, rng) for _ in range(2000)])
        low, high = np.median(runs.min(axis=1)), np.median(runs.max(axis=1))
        print(f"  {n:18} {low:10.2f} {high:8.2f} {np.median(runs.max(axis=1) - runs.min(axis=1)):11.2f}")
    print("Ningún caso encontrado: hasta dónde podría llegar la tasa")
    for n in (5, 30, 100):
        print(f"  0 de {n:3}: {largest_hidden(n):.3f}   3/n = {3 / n:.3f}")


if __name__ == "__main__":
    main()
