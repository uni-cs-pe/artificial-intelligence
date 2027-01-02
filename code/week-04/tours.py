"""Ordenar 12 visitas que vuelven al inicio: dos vecindades, con los mismos puntos y los mismos inicios al azar."""

from statistics import mean

import numpy as np

from local import descend, run

VISITS, MAPS, STARTS = 12, 10, 20


class Tours:
    def __init__(self, seed: int, reverse: bool, n: int = VISITS):
        p = np.random.default_rng(seed).uniform(0, 1000, size=(n, 2))
        self.dist = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1]).tolist()
        self.reverse = reverse

    def random(self, rng):
        return tuple(int(x) for x in rng.permutation(len(self.dist)))

    def cost(self, order) -> float:
        """El recorrido entero, sumado cada vez."""
        return sum(self.dist[a][b] for a, b in zip(order, order[1:] + order[:1]))

    def change(self, order, i, j):
        if self.reverse:
            return order[:i] + order[i:j + 1][::-1] + order[j + 1:]
        new = list(order)
        new[i], new[j] = new[j], new[i]
        return tuple(new)

    def neighbors(self, order):
        return [self.change(order, i, j) for i in range(len(order)) for j in range(i + 1, len(order))]

    def random_neighbor(self, order, rng):
        i, j = sorted(int(x) for x in rng.choice(len(order), size=2, replace=False))
        return self.change(order, i, j)


def measure() -> dict[str, dict]:
    changes, lengths = {}, {}
    for name, reverse in (("intercambiar", False), ("invertir", True)):
        sizes, found = [], []
        for seed in range(MAPS):
            problem, rng = Tours(seed, reverse), np.random.default_rng(seed)
            for _ in range(200):
                order = problem.random(rng)
                sizes.append(abs(problem.cost(problem.random_neighbor(order, rng)) - problem.cost(order)))
            found.append([run(descend, problem, 10**6, s).best_cost for s in range(STARTS)])
        changes[name], lengths[name] = mean(sizes), found
    best = [min(min(lengths[name][m]) for name in lengths) for m in range(MAPS)]
    extra = {name: [100 * (x / best[m] - 1) for m in range(MAPS) for x in lengths[name][m]] for name in lengths}
    return {name: {"change": changes[name], "hits": sum(e < 1e-6 for e in extra[name]), "worst": max(extra[name])}
            for name in lengths}


if __name__ == "__main__":
    print(f"{VISITS} visitas, {MAPS} mapas al azar, {STARTS} descensos en cada uno")
    print(f"{'vecindad':13} {'cambio medio del largo':>23} {'llegan al mejor visto':>22} {'el peor lo excede en':>21}")
    for name, r in measure().items():
        print(f"{name:13} {r['change']:21.0f} m {r['hits']:15} de {MAPS * STARTS} {r['worst']:19.0f} %")
