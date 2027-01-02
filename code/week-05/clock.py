"""Cuánto cuesta repetir: una búsqueda a profundidad 1, 2, 3... contra la última sola."""

from connect4 import CENTER_FIRST, ConnectFour, center
from games import Count, search
from growth import MOVES, POSITIONS, positions
from trees import leaves_seen, ordered, random_tree

GAME = ConnectFour(CENTER_FIRST)


def each(depth: int) -> list[int]:
    """Nodos de una búsqueda con esa profundidad en cada posición de growth.py."""
    out = []
    for state in positions(POSITIONS, MOVES):
        count = Count()
        search(GAME, state, depth, center, count)
        out.append(count.nodes)
    return out


def costs(deepest: int = 8) -> list[float]:
    """Nodos en promedio de cada profundidad, desde 1, en las posiciones de growth.py."""
    return [sum(each(depth)) / POSITIONS for depth in range(1, deepest + 1)]


def finished(row: list[float], budget: float) -> tuple[int, float]:
    """Última profundidad que se completa con ese presupuesto, y lo gastado hasta ahí."""
    spent = 0.0
    for depth, cost in enumerate(row, 1):
        if spent + cost > budget:
            return depth - 1, spent
        spent += cost
    return len(row), spent


if __name__ == "__main__":
    import numpy as np

    row = costs()
    print("Conecta 4 desde el centro: nodos en promedio, 10 posiciones")
    print("profundidad    nodos   veces la anterior   todas las anteriores   respecto de esta")
    for d, cost in enumerate(row, 1):
        before = sum(row[:d - 1])
        ratio = f"{cost / row[d - 2]:.1f}" if d > 1 else "-"
        print(f"{d:11} {cost:8,.0f} {ratio:>19} {before:22,.0f} {before / cost:17.0%}")
    print("\nUna sola búsqueda con la profundidad fija, 20 000 nodos como máximo")
    for d in (8, 9):
        nodes = each(d)
        print(f"profundidad {d}: de {min(nodes):,} a {max(nodes):,} nodos, {sum(nodes) / POSITIONS:,.0f} en promedio; "
              f"termina en {sum(n <= 20_000 for n in nodes)} de {POSITIONS} posiciones")
    print("\nHojas con orden perfecto, b = 4")
    tree = lambda d: ordered(random_tree(np.random.default_rng(0), 4, d), True)[1]
    seen = [leaves_seen(tree(d)) for d in range(1, 8)]
    print("profundidad        " + "".join(f"{d:6}" for d in range(1, 8)))
    print("hojas              " + "".join(f"{n:6}" for n in seen))
    print("veces la anterior       -" + "".join(f"{b / a:6.1f}" for a, b in zip(seen, seen[1:])))
