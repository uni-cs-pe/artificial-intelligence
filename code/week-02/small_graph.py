"""El grafo de siete esquinas de la semana 1, ahora con una estimación de lo que falta."""

from astar import astar, greedy, zero

GRAPH = {
    "S": [("A", 2), ("B", 6)],
    "A": [("C", 2), ("D", 7)],
    "B": [("G", 6)],
    "C": [("D", 1), ("E", 2)],
    "D": [("G", 6)],
    "E": [("G", 3)],
    "G": [],
}
H = {"S": 7, "A": 6, "B": 5, "C": 4, "D": 5, "E": 3, "G": 0}


def consistent(graph: dict, h: dict) -> bool:
    return all(h[a] <= step + h[b] for a in graph for b, step in graph[a])


if __name__ == "__main__":
    goal = lambda s: s == "G"
    runs = {
        "Costo uniforme": astar("S", goal, GRAPH.get, zero),
        "Voraz": greedy("S", goal, GRAPH.get, H.get),
        "A*": astar("S", goal, GRAPH.get, H.get),
    }
    print("¿Consistente?", consistent(GRAPH, H))
    for name, r in runs.items():
        print(f"{name:15} camino {'-'.join(r.path):10} costo {r.cost:4}  expande {' '.join(r.expanded)}")
