"""Otra relajación en Pisco: hacer como si el sismo no hubiera ocurrido.

Sin escombros hay más calles y ninguna es más lenta, así que lo que se tardaba
ayer nunca sobreestima lo que se tarda hoy.
"""

import statistics
import time

from astar import Heuristic, Result, astar
from city_astar import SEED, endpoints, straight_line
from many_quakes import QUAKES
from mundo import City, load_pisco, shake


def yesterday(before: City, goal: int) -> Heuristic:
    """El costo exacto hasta la meta en la ciudad sin daños. Se calcula al pedirlo y se recuerda."""
    line, known = straight_line(before, goal), {}

    def h(node: int) -> float:
        if node not in known:
            known[node] = astar(node, lambda s: s == goal, before.neighbors, line).cost
        return known[node]
    return h


def timed(city: City, h: Heuristic) -> tuple[Result, float]:
    start, goal = endpoints(city)
    clock = time.perf_counter()
    result = astar(start, lambda s: s == goal, city.neighbors, h)
    return result, 1000 * (time.perf_counter() - clock)


def many(before: City) -> list[tuple[int, int]]:
    """Esquinas expandidas con la línea recta y con la ciudad de ayer, en los sismos con ruta."""
    start, goal = endpoints(before)
    h, line, out = yesterday(before, goal), straight_line(before, goal), []
    for seed in range(QUAKES):
        city = shake(before, seed)
        a, b = (astar(start, lambda s: s == goal, city.neighbors, f) for f in (line, h))
        if a.path:
            out.append((len(a.expanded), len(b.expanded)))
    return out


def main() -> None:
    before = load_pisco()
    city = shake(before, SEED)
    start, goal = endpoints(city)
    line = straight_line(city, goal)
    runs = []
    for _ in range(5):
        h = yesterday(before, goal)
        runs.append([timed(city, line), timed(city, h), timed(city, h)])  # la tercera ya tiene todo calculado
    h = yesterday(before, goal)
    names = ("Línea recta", "Ayer, al pedirlo", "Ayer, ya calculado")
    print(f"{'h':19} {'h al inicio':>12} {'expandidas':>11} {'minutos':>8} {'milisegundos':>13}")
    for i, name in enumerate(names):
        r, guess = runs[0][i][0], (line if i == 0 else h)(start) / 60
        print(f"{name:19} {guess:12.1f} {len(r.expanded):11} {r.cost / 60:8.1f} {statistics.median(x[i][1] for x in runs):13.1f}")
    a, b = zip(*many(before))
    print(f"{len(a)} sismos con ruta. Expandidas, mediana: {statistics.median(a)} con la línea recta, {statistics.median(b)} con ayer")


if __name__ == "__main__":
    main()
