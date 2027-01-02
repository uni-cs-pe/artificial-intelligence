"""Qué pasa si se corrige y nunca se predice: el modelo de una bomba que no cambia."""

from dataclasses import replace

import numpy as np

from hmm import filter_beliefs
from pump import LOW, NORMAL, PUMP

FROZEN = replace(PUMP, move=np.eye(2))             # quien está bien sigue bien para siempre
STATES = [0] * 30 + [1] * 15 + [0] * 15            # falla de la hora 31 a la 45
SEED = 3


def readings(seed: int = SEED) -> list[int]:
    rng = np.random.default_rng(seed)
    return [int(rng.random() < PUMP.sense[s, LOW]) for s in STATES]


def main() -> None:
    seen = readings()
    moving, frozen = (filter_beliefs(m, seen)[0][:, 1] for m in (PUMP, FROZEN))
    print("La bomba falla de la hora 31 a la 45. P(falla):")
    print("hora  lectura  con predecir  sin predecir")
    for t in (1, 30, 31, 32, 33, 34, 35, 40, 45, 46, 48, 50, 60):
        print(f"{t:4} {PUMP.signals[seen[t - 1]]:>8} {moving[t - 1]:13.4f} {frozen[t - 1]:13.1e}")
    print("Lecturas bajas en las primeras 30 horas:", sum(seen[:30]), " de la 31 a la 45:", sum(seen[30:45]))

    print("\nSolo lecturas bajas. P(falla):")
    print("lecturas      1       2       3       5      10      30")
    for name, m in (("predice", PUMP), ("no predice", FROZEN)):
        b = filter_beliefs(m, [LOW] * 30)[0][:, 1]
        print(f"{name:10}", " ".join(f"{b[t - 1]:7.4f}" for t in (1, 2, 3, 5, 10, 30)))

    print("\nDos bajas y dos normales, en distinto orden. P(falla) al final:")
    for name, seen in (("bajas primero", [LOW, LOW, NORMAL, NORMAL]), ("bajas al final", [NORMAL, NORMAL, LOW, LOW])):
        print(f"{name:15} predice {filter_beliefs(PUMP, seen)[0][-1, 1]:.4f}   no predice {filter_beliefs(FROZEN, seen)[0][-1, 1]:.4f}")


if __name__ == "__main__":
    main()
