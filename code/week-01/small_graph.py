"""El grafo de siete esquinas que se sigue a mano en el capítulo."""

from search import bfs, dfs, iterative_deepening, uniform_cost

GRAPH = {
    "S": [("A", 2), ("B", 6)],
    "A": [("C", 2), ("D", 7)],
    "B": [("G", 6)],
    "C": [("D", 1), ("E", 2)],
    "D": [("G", 6)],
    "E": [("G", 3)],
    "G": [],
}


def early_goal(start: str, goal: str) -> tuple[list, float]:
    """Costo uniforme con el error clásico: declara la meta al generarla."""
    import heapq

    frontier, best = [(0, [start])], {start: 0}
    while frontier:
        cost, path = heapq.heappop(frontier)
        for child, step in GRAPH[path[-1]]:
            if child == goal:
                return path + [child], cost + step
            if cost + step < best.get(child, float("inf")):
                best[child] = cost + step
                heapq.heappush(frontier, (cost + step, path + [child]))
    return [], float("inf")


if __name__ == "__main__":
    for name, method in (("BFS", bfs), ("DFS", dfs), ("Costo uniforme", uniform_cost),
                         ("Profundización", iterative_deepening)):
        r = method("S", lambda s: s == "G", GRAPH.get)
        print(f"{name:15} camino {'-'.join(r.path):10} costo {r.cost:2}  expande {' '.join(r.expanded)}")
    path, cost = early_goal("S", "G")
    print(f"{'Con el error':15} camino {'-'.join(path):10} costo {cost:2}")
