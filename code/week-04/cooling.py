"""El paisaje de 12 estados sin sortear nada: la probabilidad exacta de estar en cada estado, paso por paso."""

import math

import numpy as np

from landscape import COSTS, boltzmann

N, BEST = len(COSTS), COSTS.index(0)
HOT, COLD = 4.0, 0.25


def transition(temperature: float) -> np.ndarray:
    """Entrada [s, t]: probabilidad de pasar de s a t en un paso. Las mismas reglas que `landscape.visits`."""
    p = np.zeros((N, N))
    for s in range(N):
        for t in (s - 1, s + 1):
            if 0 <= t < N:
                p[s, t] = 0.5 * min(1.0, math.exp(-(COSTS[t] - COSTS[s]) / temperature))
        p[s, s] = 1 - p[s].sum()
    return p


def waiting(temperature: float, start: int = 6) -> float:
    """Pasos que tarda, en promedio, en llegar al mínimo global. Resuelve h(s) = 1 + promedio de h en el paso siguiente."""
    others = [s for s in range(N) if s != BEST]
    p = transition(temperature)[np.ix_(others, others)]
    return float(np.linalg.solve(np.eye(N - 1) - p, np.ones(N - 1))[others.index(start)])


def cool(steps: int, schedule, record=()) -> tuple[np.ndarray, list]:
    """Reparto final si se parte de un estado al azar. `schedule(k)` da la temperatura del paso k = 1, 2, ..."""
    p, seen = np.full(N, 1 / N), []
    for k in range(1, steps + 1):
        p = p @ transition(schedule(k))
        if k in record:
            seen.append((k, p.copy()))
    return p, seen


def geometric(steps: int):
    return lambda k: HOT * (COLD / HOT) ** (k / steps)


def logarithmic(c: float):
    return lambda k: c / math.log(1 + k)


def main() -> None:
    print("T      tiempo en el 10   pasos para llegar del 6 al 10")
    for t in (4, 2, 1, 0.5, 0.25):
        print(f"{t:<6} {boltzmann(t)[BEST]:15.2f} {waiting(t):31,.0f}")
    print(f"\nEnfriar de {HOT:g} a {COLD:g}: probabilidad de terminar en cada estado")
    print("pasos       1     6    10   otros")
    for steps in (10, 30, 100, 1000, 10_000):
        p, _ = cool(steps, geometric(steps))
        print(f"{steps:6} {p[1]:6.2f}{p[6]:6.2f}{p[BEST]:6.2f}{1 - p[1] - p[6] - p[BEST]:8.2f}")
    marks = (100, 1000, 10_000)
    print("\nT = c / ln(1 + k): probabilidad de estar en el 10 después de k pasos")
    print("c    " + " ".join(f"{k:>7,}" for k in marks))
    for c in (1, 2, 3, 4):
        print(f"{c:<4} " + " ".join(f"{p[BEST]:7.2f}" for _, p in cool(marks[-1], logarithmic(c), marks)[1]))


if __name__ == "__main__":
    main()
