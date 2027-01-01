"""Un paisaje de 12 estados en fila: dónde se queda el descenso y qué hace la temperatura."""

import math

import numpy as np

COSTS = [6, 4, 5, 5, 5, 3, 1, 2, 4, 2, 0, 3]


def descent(state: int) -> int:
    """Baja a la vecina de menor costo mientras mejore. Entre iguales, la de la izquierda."""
    while True:
        around = [s for s in (state - 1, state + 1) if 0 <= s < len(COSTS)]
        lowest = min(around, key=lambda s: COSTS[s])
        if COSTS[lowest] >= COSTS[state]:
            return state
        state = lowest


def boltzmann(temperature: float) -> np.ndarray:
    weights = np.exp(-np.array(COSTS) / temperature)
    return weights / weights.sum()


def visits(temperature: float, steps: int, seed: int) -> np.ndarray:
    """Fracción del tiempo en cada estado, aceptando empeoramientos a temperatura fija."""
    rng = np.random.default_rng(seed)
    state, count = 0, np.zeros(len(COSTS))
    for _ in range(steps):
        candidate = state + (1 if rng.random() < 0.5 else -1)
        if 0 <= candidate < len(COSTS):  # si se sale de la fila, se queda donde está
            change = COSTS[candidate] - COSTS[state]
            if change <= 0 or rng.random() < math.exp(-change / temperature):
                state = candidate
        count[state] += 1
    return count / steps


if __name__ == "__main__":
    print("estado      " + " ".join(f"{s:4}" for s in range(len(COSTS))))
    print("costo       " + " ".join(f"{c:4}" for c in COSTS))
    print("termina en  " + " ".join(f"{descent(s):4}" for s in range(len(COSTS))))
    for t in (4, 1, 0.5):
        print(f"\nTemperatura {t}: fracción del tiempo en cada estado")
        print("fórmula     " + " ".join(f"{p:4.2f}" for p in boltzmann(t)))
        print("medido      " + " ".join(f"{p:4.2f}" for p in visits(t, 200_000, seed=4)))
