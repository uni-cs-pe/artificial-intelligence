"""Una heurística admisible que no es consistente: sin reabrir, A* se equivoca."""

from astar import astar

GRAPH = {"S": [("A", 1), ("B", 3)], "A": [("B", 1)], "B": [("G", 3)], "G": []}
H = {"S": 0, "A": 4, "B": 0, "G": 0}

if __name__ == "__main__":
    for a in GRAPH:
        exact = astar(a, lambda s: s == "G", GRAPH.get, lambda s: 0).cost
        print(f"{a}: h = {H[a]}, costo real {exact:.0f}")
    for a in GRAPH:
        for b, step in GRAPH[a]:
            if H[a] > step + H[b]:
                print(f"No es consistente en {a}->{b}: {H[a]} > {step} + {H[b]}")
    for reopen in (False, True):
        r = astar("S", lambda s: s == "G", GRAPH.get, H.get, reopen=reopen)
        name = "Reabriendo" if reopen else "Sin reabrir"
        print(f"{name:12} camino {'-'.join(r.path):8} costo {r.cost:.0f}  expande {' '.join(r.expanded)}")
