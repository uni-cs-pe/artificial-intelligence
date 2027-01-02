"""8 reinas: un descenso paso a paso, dónde se quedan mil descensos, y mirar todas las vecinas o parar en la primera buena."""

from collections import Counter
from statistics import mean

import numpy as np

import numpy as np

from local import Meter, Stop, descend, run
from queens import STARTS, Queens

SEED = 51


def first_improvement(problem, meter, rng):
    """Prueba las vecinas en un orden al azar y pasa a la primera que mejore."""
    state = problem.random(rng)
    value = meter(state)
    improved = True
    while improved:
        improved = False
        options = problem.neighbors(state)
        for i in rng.permutation(len(options)):
            new = meter(options[i])
            if new < value:
                state, value, improved = options[i], new, True
                break


def walk(problem, seed: int, sideways: int) -> list[tuple]:
    """Las soluciones por las que pasa `descend`: la solución, su costo y el costo de cada vecina."""
    path = []

    class Spy:
        """El mismo problema, que además anota cada solución cuyas vecinas se piden."""

        def __getattr__(self, name):
            return getattr(problem, name)

        def neighbors(self, state):
            path.append((state, problem.cost(state), {s: problem.cost(s) for s in problem.neighbors(state)}))
            return problem.neighbors(state)

    meter = run(descend, Spy(), 100_000, seed, goal=0, sideways=sideways)
    if meter.best_cost == 0:  # la corrida se corta al evaluar la solución, sin pedir sus vecinas
        path.append((meter.best, 0, {s: problem.cost(s) for s in problem.neighbors(meter.best)}))
    return path


def final(problem, seed: int):
    """Dónde termina `descend`. No es siempre `meter.best`: entre vecinas iguales, `best` es la primera y el paso se sortea."""
    meter = Meter(problem, 100_000, goal=0)
    try:
        return descend(problem, meter, np.random.default_rng(seed))[0]
    except Stop:
        return meter.best


def kind(value, around) -> str:
    """Cómo termina un descenso, según el costo de las vecinas del final."""
    return "resuelto" if value == 0 else "meseta" if min(around) == value else "mínimo estricto"


def main() -> None:
    print(f"Un descenso con pasos a los lados, semilla {SEED}")
    for state, value, around in walk(Queens(8), SEED, 100):
        lowest = min(around.values())
        ties = sum(v == lowest for v in around.values())
        print(f"filas {' '.join(map(str, state))}   costo {value:2}   mejor vecina {lowest} ({ties} de {len(around)})")
    runs = {"la mejor vecina": [run(descend, Queens(8), 100_000, seed, goal=0) for seed in range(STARTS)],
            "la primera que mejore": [run(first_improvement, Queens(8), 100_000, seed, goal=0) for seed in range(STARTS)]}
    queens, ends = Queens(8), Counter()
    for seed in range(STARTS):
        state = final(queens, seed)
        ends[kind(queens.cost(state), map(queens.cost, queens.neighbors(state)))] += 1
    print(f"\nDónde terminan {STARTS} descensos sin pasos a los lados:", dict(ends))
    print(f"\n{'pasa a':25} {'resueltos':>9} {'evaluaciones':>13} {'por acierto':>12}")
    for name, meters in runs.items():
        p, used = mean(m.best_cost == 0 for m in meters), mean(m.used for m in meters)
        print(f"{name:25} {100 * p:8.1f}% {used:13.0f} {used / p:12.0f}")


if __name__ == "__main__":
    main()
