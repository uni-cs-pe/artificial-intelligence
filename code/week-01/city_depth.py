"""Dos preguntas más sobre Pisco: cuánto depende DFS del orden y cómo avanza costo uniforme."""

import statistics

import numpy as np

from city_search import SEED, endpoints
from mundo import City, load_pisco, shake
from search import dfs, uniform_cost

ORDERS = 30


def dfs_minutes(city: City, seed: int) -> float:
    """La ruta de DFS si cada esquina lista sus sucesores en un orden al azar."""
    rng = np.random.default_rng(seed)
    order = {a: [row[int(i)] for i in rng.permutation(len(row))]
             for a in range(len(city)) for row in [city.neighbors(a)]}
    start, goal = endpoints(city)
    return dfs(start, lambda s: s == goal, order.get).cost / 60


def expansion_costs(city: City) -> tuple[list[int], list[float]]:
    """Las esquinas que expande costo uniforme, en orden, y el costo con que salió cada una."""
    start, goal = endpoints(city)
    expanded = uniform_cost(start, lambda s: s == goal, city.neighbors).expanded
    g = {start: 0.0}
    for a in expanded:
        for b, step in city.neighbors(a):
            g[b] = min(g.get(b, float("inf")), g[a] + step)
    return expanded, [round(g[a], 1) for a in expanded]  # los tramos vienen en décimas de segundo


def main() -> None:
    city = shake(load_pisco(), SEED)
    times = [dfs_minutes(city, seed) for seed in range(ORDERS)]
    print(f"DFS con {ORDERS} órdenes al azar, en minutos: mínimo {min(times):.1f}, "
          f"mediana {statistics.median(times):.1f}, máximo {max(times):.1f}")
    _, costs = expansion_costs(city)
    print("Costo uniforme: ¿los costos salen de menor a mayor?", costs == sorted(costs))
    print("Esquinas expandidas hasta cada minuto:",
          ", ".join(f"{m}: {sum(c <= 60 * m for c in costs)}" for m in (1, 2, 3, 4)), f"; al sacar la meta: {len(costs)}")


if __name__ == "__main__":
    main()
