"""Cuándo ayuda el cruce: seis grupos de cuatro interruptores que solo sirven completos.

Un grupo completo cuesta 0. Si no, cuesta 1 más el número de interruptores
encendidos: a medio hacer es peor que apagado. Apagar uno siempre parece mejorar.
"""

from operator import itemgetter
from statistics import median

import numpy as np

from local import genetic, run

GROUPS, WIDTH, BUDGET, SEEDS = 6, 4, 6_000, 30


class Blocks:
    """`order[i*WIDTH : (i+1)*WIDTH]` son las posiciones del grupo i dentro de la solución."""

    def __init__(self, order=None):
        self.n = GROUPS * WIDTH
        order = list(range(self.n)) if order is None else order
        self.groups = [itemgetter(*order[i:i + WIDTH]) for i in range(0, self.n, WIDTH)]  # g(bits): los cuatro del grupo

    def random(self, rng):
        return tuple(int(x) for x in rng.integers(2, size=self.n))

    def cost(self, bits) -> int:
        on = [sum(g(bits)) for g in self.groups]
        return sum(1 + k for k in on if k < WIDTH)

    def random_neighbor(self, bits, rng):
        i = int(rng.integers(self.n))
        return bits[:i] + (1 - bits[i],) + bits[i + 1:]

    def cross(self, a, b, rng):
        cut = int(rng.integers(1, self.n))
        return a[:cut] + b[cut:]


SCATTERED = [int(i) for i in np.random.default_rng(0).permutation(GROUPS * WIDTH)]


def main() -> None:
    print(f"{GROUPS} grupos de {WIDTH}, población de 100, {BUDGET} evaluaciones, {SEEDS} semillas. Toda hija muta")
    print(f"{'posiciones del grupo':22} {'cruce':>6} {'resueltos':>10} {'costo final, mediana':>21}")
    for name, order in (("juntas", None), ("repartidas", SCATTERED)):
        for crossover in (True, False):
            runs = [run(genetic, Blocks(order), BUDGET, seed, goal=0, size=100, mutation=1.0, crossover=crossover)
                    for seed in range(SEEDS)]
            print(f"{name:22} {'sí' if crossover else 'no':>6} {sum(m.best_cost == 0 for m in runs):4} de {SEEDS} "
                  f"{median(m.best_cost for m in runs):21g}")


if __name__ == "__main__":
    main()
