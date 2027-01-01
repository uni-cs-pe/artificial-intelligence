"""N reinas: ninguna debe atacar a otra. Una solución da la fila de la reina de cada columna."""

import statistics
from collections import Counter

from local import anneal, descend, genetic, random_search, restarts, run

STARTS, SIZE, BUDGET, SEEDS = 1000, 12, 6_000, 30


class Queens:
    """Vecina: mover una reina dentro de su columna."""

    def __init__(self, n: int):
        self.n = n

    def random(self, rng):
        return tuple(int(r) for r in rng.integers(self.n, size=self.n))

    def cost(self, rows) -> int:
        """Pares de reinas que se atacan: comparten fila o diagonal."""
        lines = (Counter(rows), Counter(r + c for c, r in enumerate(rows)), Counter(r - c for c, r in enumerate(rows)))
        return sum(k * (k - 1) // 2 for line in lines for k in line.values() if k > 1)

    def neighbors(self, rows):
        return [rows[:c] + (r,) + rows[c + 1:] for c in range(self.n) for r in range(self.n) if r != rows[c]]

    def random_neighbor(self, rows, rng):
        c = int(rng.integers(self.n))
        r = (rows[c] + 1 + int(rng.integers(self.n - 1))) % self.n
        return rows[:c] + (r,) + rows[c + 1:]

    def cross(self, a, b, rng):
        """Las primeras columnas de una y las últimas de la otra."""
        cut = int(rng.integers(1, self.n))
        return a[:cut] + b[cut:]


class Swaps(Queens):
    """Otra vecindad: siempre una reina por fila, y se intercambian las filas de dos columnas."""

    def random(self, rng):
        return tuple(int(r) for r in rng.permutation(self.n))

    def neighbors(self, rows):
        out = []
        for a in range(self.n):
            for b in range(a + 1, self.n):
                new = list(rows)
                new[a], new[b] = new[b], new[a]
                out.append(tuple(new))
        return out

    def random_neighbor(self, rows, rng):
        a, b = (int(c) for c in rng.choice(self.n, size=2, replace=False))
        new = list(rows)
        new[a], new[b] = new[b], new[a]
        return tuple(new)


def starts_table() -> None:
    print(f"8 reinas: un descenso desde cada uno de {STARTS} inicios al azar")
    print(f"{'vecindad':22} {'vecinas':>8} {'pasos a los lados':>18} {'resueltos':>10} {'evaluaciones':>13}")
    for name, problem in (("mover en la columna", Queens(8)), ("intercambiar columnas", Swaps(8))):
        size = len(problem.neighbors(tuple(range(8))))
        for sideways in (0, 100):
            runs = [run(descend, problem, 100_000, seed, goal=0, sideways=sideways) for seed in range(STARTS)]
            solved = sum(m.best_cost == 0 for m in runs)
            print(f"{name:22} {size:8} {sideways:18} {100 * solved / STARTS:9.0f}% {statistics.mean(m.used for m in runs):13.0f}")


METHODS = {
    "Al azar": (random_search, {}),
    "Descenso con reinicios": (restarts, {}),
    "  y pasos a los lados": (restarts, {"sideways": 20}),
    "Recocido simulado": (anneal, {"hot": 1.0, "cold": 0.1}),
    "Genético": (genetic, {}),
    "Genético sin cruce": (genetic, {"crossover": False}),
}


def methods_table() -> None:
    print(f"\n{SIZE} reinas, {BUDGET} evaluaciones como máximo, {SEEDS} semillas")
    print(f"{'método':23} {'resueltos':>10} {'evaluaciones, mediana':>22} {'conflictos, peor':>17}")
    for name, (method, options) in METHODS.items():
        runs = [run(method, Queens(SIZE), BUDGET, seed, goal=0, **options) for seed in range(SEEDS)]
        solved = sum(m.best_cost == 0 for m in runs)
        print(f"{name:23} {solved:7} de {SEEDS} {statistics.median(m.used for m in runs):19.0f} {max(m.best_cost for m in runs):17}")


if __name__ == "__main__":
    starts_table()
    methods_table()
