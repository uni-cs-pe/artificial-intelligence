"""Las 16 historias posibles de la bomba en cuatro horas, con las señales ya vistas."""

from itertools import product

import numpy as np

from hmm import HMM
from pump import PUMP, SEEN


def histories(hmm: HMM = PUMP, seen=SEEN) -> list[tuple[tuple[int, ...], float]]:
    """(historia, P(historia, señales)), de la más a la menos probable. Solo sirve con pocos pasos."""
    rows = []
    for path in product(range(len(hmm.states)), repeat=len(seen)):
        p = hmm.start[path[0]] * hmm.sense[path[0], seen[0]]
        for a, b, e in zip(path, path[1:], seen[1:]):
            p *= hmm.move[a, b] * hmm.sense[b, e]
        rows.append((path, float(p)))
    return sorted(rows, key=lambda r: -r[1])


def main() -> None:
    rows = histories()
    total = sum(p for _, p in rows)
    print("Las historias más probables (B = bien, F = falla)")
    for path, p in rows[:5]:
        print(f"  {' '.join('BF'[s] for s in path)}   {p:.6f}   {p / total:6.1%}")
    print(f"Suma de las 16: {total:.6f}")
    for t in (2, 3):
        print(f"Parte con F en la hora {t + 1}: {sum(p for path, p in rows if path[t]) / total:.4f}")


if __name__ == "__main__":
    main()
