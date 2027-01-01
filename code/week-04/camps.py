"""Dónde poner cuatro campamentos en Pisco para que la gente camine poco.

Una solución son cuatro esquinas. El costo es el promedio, sobre todas las
esquinas de la ciudad, de los metros en línea recta hasta el campamento más
cercano. Supone que en cada esquina vive la misma cantidad de gente.
"""

import numpy as np

from local import anneal, random_search, restarts, run
from mundo import City, load_pisco

CAMPS, BUDGET, SEEDS = 4, 3_000, 30


class Camps:
    """Vecina: mover un campamento a una esquina unida por una calle."""

    def __init__(self, city: City, count: int = CAMPS):
        p = np.array(city.positions)
        self.meters = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1])
        around = [set(row) for row in city.streets]
        for a, row in enumerate(city.streets):
            for b in row:
                around[b].add(a)  # a pie no importa el sentido de la calle
        self.around = [sorted(s) for s in around]
        self.count = count

    def random(self, rng):
        return tuple(int(n) for n in rng.integers(len(self.meters), size=self.count))

    def cost(self, camps) -> float:
        return float(self.meters[list(camps)].min(axis=0).mean())

    def neighbors(self, camps):
        return [camps[:i] + (n,) + camps[i + 1:] for i, c in enumerate(camps) for n in self.around[c]]

    def random_neighbor(self, camps, rng):
        options = self.neighbors(camps)
        return options[int(rng.integers(len(options)))]


METHODS = {
    "Al azar": (random_search, {}),
    "Descenso con reinicios": (restarts, {}),
    "Recocido, frío siempre": (anneal, {"hot": 0.01, "cold": 0.01}),
    "Recocido, caliente siempre": (anneal, {"hot": 50.0, "cold": 50.0}),
    "Recocido, de 50 a 0.5": (anneal, {"hot": 50.0, "cold": 0.5}),
}


def experiment(problem: Camps) -> dict[str, list[float]]:
    return {name: [run(method, problem, BUDGET, seed, **options).best_cost for seed in range(SEEDS)]
            for name, (method, options) in METHODS.items()}


def main() -> None:
    problem = Camps(load_pisco())
    print(f"{CAMPS} campamentos en {len(problem.meters)} esquinas. {BUDGET} evaluaciones por corrida, {SEEDS} semillas")
    print(f"{'metros hasta el más cercano':28} {'mejor':>7} {'mediana':>8} {'peor':>7}")
    results = experiment(problem)
    for name, values in results.items():
        print(f"{name:28} {min(values):7.1f} {np.median(values):8.1f} {max(values):7.1f}")
    a, b = results["Descenso con reinicios"], results["Recocido, de 50 a 0.5"]
    print(f"Semilla por semilla, el recocido gana al descenso en {sum(y < x for x, y in zip(a, b))} de {SEEDS}")


if __name__ == "__main__":
    main()
