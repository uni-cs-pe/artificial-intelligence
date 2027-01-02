"""Una h solo admisible puede obligar a A* a expandir el mismo estado muchísimas veces.

Cada tramo i ofrece dos formas de ir de v_i a v_(i-1): una directa que cuesta
2^(i-1) y un desvío gratis por u_i, cuya estimación es tan alta que sale después.
"""

from astar import astar, zero


def chain(k: int) -> tuple[dict, dict]:
    """Devuelve (grafo, h) con 2k + 2 estados. El último tramo, de v0 a la meta, cuesta 2^(k+1)."""
    graph, h = {("v", 0): [("meta", 2 ** (k + 1))], "meta": []}, {("v", 0): 0, "meta": 0}
    for i in range(1, k + 1):
        graph["v", i] = [(("v", i - 1), 2 ** (i - 1)), (("u", i), 0)]
        graph["u", i] = [(("v", i - 1), 0)]
        h["v", i], h["u", i] = 0, 2 ** (i + 1)
    return graph, h


def count(k: int) -> tuple[int, int, int, int]:
    """Estados, expansiones de costo uniforme, expansiones de A* y veces que salió v0."""
    graph, h = chain(k)
    problem = (("v", k), lambda s: s == "meta", graph.get)
    blind, informed = astar(*problem, zero), astar(*problem, h.get)
    assert blind.cost == informed.cost
    return len(graph), len(blind.expanded), len(informed.expanded), informed.expanded.count(("v", 0))


if __name__ == "__main__":
    print(f"{'estados':>7} {'c.u. expande':>13} {'A* expande':>11} {'veces que sale v0':>18}")
    for k in (2, 4, 6, 8, 10):
        print("{:7} {:13} {:11} {:18}".format(*count(k)))
