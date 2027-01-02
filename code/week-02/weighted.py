"""A* ponderado en un grafo de cinco esquinas, y cuánto se puede asegurar de su respuesta."""

import statistics

from astar import Result, astar, zero
from city_astar import endpoints, straight_line
from many_quakes import QUAKES
from mundo import load_pisco, shake
from astar_trace import show, steps

GRAPH = {"S": [("A", 2), ("C", 5)], "A": [("B", 3)], "B": [("G", 4)], "C": [("G", 6)], "G": []}
H = {"S": 7, "A": 6, "B": 3, "C": 4, "G": 0}


def lower_bound(result: Result, start, successors, h) -> float:
    """El menor g + h, sin peso, entre lo que quedó en la frontera y la respuesta misma."""
    g, last = {start: 0.0}, {}
    for state in result.expanded[:-1]:  # se repite la corrida: lo que mejora después de salir vuelve a esperar
        last[state] = g[state]
        for child, step in successors(state):
            g[child] = min(g.get(child, float("inf")), g[state] + step)
    waiting = [g[s] + h(s) for s in g if last.get(s) != g[s]]
    return min([result.cost, *waiting])


def certificates() -> list[tuple[float, float]]:
    """En los sismos con ruta y w = 2: (exceso que se puede asegurar, exceso real)."""
    out = []
    for seed in range(QUAKES):
        city = shake(load_pisco(), seed)
        start, goal = endpoints(city)
        h = straight_line(city, goal)
        problem = (start, lambda s: s == goal, city.neighbors)
        r = astar(*problem, h, weight=2)
        if r.path:
            out.append((r.cost / lower_bound(r, start, city.neighbors, h) - 1, r.cost / astar(*problem, h).cost - 1))
    return out


def reopened() -> int:
    """Cuántas esquinas se expandieron más de una vez con w = 2, en los 30 sismos."""
    total = 0
    for seed in range(QUAKES):
        city = shake(load_pisco(), seed)
        start, goal = endpoints(city)
        r = astar(start, lambda s: s == goal, city.neighbors, straight_line(city, goal), weight=2)
        total += len(r.expanded) - len(set(r.expanded))
    return total


if __name__ == "__main__":
    for weight in (1, 2):
        r = astar("S", lambda s: s == "G", GRAPH.get, H.get, weight=weight)
        print(f"w = {weight}: camino {'-'.join(r.path)}, costo {r.cost:g}, cota {lower_bound(r, 'S', GRAPH.get, H.get):g}")
        show(steps(GRAPH, H, weight=weight))
    sure, real = zip(*certificates())
    print(f"Pisco, {len(sure)} sismos con ruta, w = 2")
    print(f"Exceso asegurado: mediana {100 * statistics.median(sure):.0f} %, peor {100 * max(sure):.0f} %")
    print(f"Exceso real:      mediana {100 * statistics.median(real):.0f} %, peor {100 * max(real):.0f} %")
    print("Esquinas que se reabrieron en los 30 sismos:", reopened())
