"""Cuánto trabaja DPLL con fórmulas al azar de tres literales por cláusula."""

import statistics

import numpy as np

from sat import Stats, dpll

REPEATS = 30


def random_formula(n: int, m: int, rng: np.random.Generator) -> list[frozenset[str]]:
    """m cláusulas, cada una con 3 símbolos distintos de n y signos al azar."""
    clauses = []
    for _ in range(m):
        chosen = rng.choice(n, size=3, replace=False)
        signs = rng.random(3) < 0.5
        clauses.append(frozenset(("" if s else "-") + f"x{int(i):02}" for i, s in zip(chosen, signs)))
    return clauses


def measure(n: int, m: int, simplify: bool = True, repeats: int = REPEATS) -> tuple[int, float]:
    """(cuántas tienen modelo, mediana de llamadas) en `repeats` fórmulas, semillas 0, 1, ..."""
    satisfiable, calls = 0, []
    for seed in range(repeats):
        stats = Stats()
        found = dpll(random_formula(n, m, np.random.default_rng(seed)), simplify, stats)
        satisfiable += found is not None
        calls.append(stats.calls)
    return satisfiable, statistics.median(calls)


def main() -> None:
    print(f"Mediana de llamadas en {REPEATS} fórmulas con 4.3 cláusulas por símbolo")
    print(f"{'símbolos':>8} {'tabla de verdad':>16} {'solo dividir':>13} {'DPLL':>6}")
    for n in (8, 12, 16, 20):
        m = round(4.3 * n)
        print(f"{n:8} {2 ** n:16,} {measure(n, m, False)[1]:13.0f} {measure(n, m)[1]:6.0f}")
    print(f"\n40 símbolos, {REPEATS} fórmulas por fila")
    print(f"{'cláusulas/símbolo':>17} {'con modelo':>11} {'llamadas':>9}")
    for ratio in (2, 3, 4, 4.5, 5, 6, 8):
        sat, calls = measure(40, round(40 * ratio))
        print(f"{ratio:17} {sat:11} {calls:9.0f}")


if __name__ == "__main__":
    main()
