"""Los números de los ejercicios resueltos."""

import math
from itertools import combinations

LOADS = (9, 4, 3, 7, 6, 5)
START = (9, 4, 3)
LUMPY = (10, 2, 2, 2, 2, 2)


def gap(first, loads) -> int:
    """Diferencia entre los dos camiones si `first` son las cargas del primero."""
    return abs(2 * sum(first) - sum(loads))


def moves(first, loads) -> dict[tuple, int]:
    """Pasar una carga al otro camión."""
    rest = [x for x in loads if x not in first]  # las cargas son distintas
    out = {(x, None): gap([y for y in first if y != x], loads) for x in first}
    return out | {(None, x): gap([*first, x], loads) for x in rest}


def swaps(first, loads) -> dict[tuple, int]:
    """Cambiar una carga de un camión por una del otro."""
    rest = [x for x in loads if x not in first]
    return {(x, y): gap([z for z in first if z != x] + [y], loads) for x in first for y in rest}


def within(p: float, cost: int, budget: int) -> float:
    """Probabilidad de acertar con los descensos completos que entran en el presupuesto."""
    return 1 - (1 - p) ** (budget // cost)


def three(temperature: float) -> tuple[float, float]:
    """Estados con costos 1, 3 y 0 en fila: fracción del tiempo en el último y pasos para llegar a él desde el primero."""
    w = [math.exp(-c / temperature) for c in (1, 3, 0)]
    return w[2] / sum(w), 4 * math.exp(2 / temperature) + 2


if __name__ == "__main__":
    print("Resuelto 1. diferencia", gap(START, LOADS), "| mover una:", moves(START, LOADS))
    print("  intercambiar:", swaps(START, LOADS))
    print("  10 2 2 2 2 2, tres y tres:", sorted({gap(c, LUMPY) for c in combinations(LUMPY, 3)}), "| 10 contra el resto:", gap((10,), LUMPY))
    print("Resuelto 2. presupuesto, A, B")
    for budget in (900, 1000, 1500, 3000):
        print(f"  {budget:5} {within(0.2, 300, budget):.2f} {within(0.6, 1000, budget):.2f}")
    print("Resuelto 3. T, tiempo en el mejor, pasos para llegar")
    for t in (2, 1, 0.45, 0.25):
        share, steps = three(t)
        print(f"  {t:<5} {share:.2f} {steps:10,.0f}")
