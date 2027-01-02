"""Tres espacios sin borde donde una garantía se pierde o sale cara."""

from search import bfs, dfs, uniform_cost
from tree import grid


class Enough(Exception):
    """Se llegó al tope de expansiones que pusimos para no esperar para siempre."""


def capped(successors, limit):
    """La misma función de sucesores, que se detiene después de `limit` llamadas."""
    seen = []

    def wrapped(state):
        if len(seen) == limit:
            raise Enough
        seen.append(state)
        return successors(state)

    return wrapped, seen


def double_or_minus_one(n):
    return [(2 * n, 1), (n - 1, 1)]


def halves(state):
    """Del inicio sale un tramo de costo 1 a la meta y un camino de tramos 1/2, 1/4, 1/8..."""
    if state == "meta":
        return []
    short = [(state + 1, 0.5 ** (state + 1))]
    return [("meta", 1.0)] + short if state == 0 else short


def one_avenue(state):
    """La cuadrícula con calles de 1 minuto y una avenida directa a la meta, de 12."""
    if state == "meta":
        return []
    return grid(state) + ([("meta", 12)] if state == (0, 0) else [])


def main() -> None:
    r = bfs(1, lambda n: n == 11, double_or_minus_one)
    print("De 1 a 11 con BFS:", " -> ".join(map(str, r.path)))
    successors, seen = capped(double_or_minus_one, 1000)
    try:
        dfs(1, lambda n: n == 11, successors)
    except Enough:
        print(f"Con DFS: {len(seen)} expansiones y va por un número de {len(str(seen[-1]))} cifras")

    successors, seen = capped(halves, 40)
    try:
        uniform_cost(0, lambda s: s == "meta", successors)
    except Enough:
        spent = sum(0.5 ** (i + 1) for i in range(seen[-1]))
        print(f"Tramos cada vez más baratos: {len(seen)} expansiones, le falta {1 - spent:.0e} para gastar 1; la meta, a 1, no sale")

    for name, method in (("BFS", bfs), ("Costo uniforme", uniform_cost)):
        r = method((0, 0), lambda s: s == "meta", one_avenue)
        print(f"Avenida de 12 minutos, {name}: {len(r.expanded)} expansiones, ruta de {r.cost:.0f}")


if __name__ == "__main__":
    main()
