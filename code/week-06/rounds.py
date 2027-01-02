"""Las vueltas 7 a 10 de los palitos, con los dos UCB1 de cada bajada, y las respuestas de MIN a un error."""

import math
import random

from mcts import grow
from trace import SEED, Sticks, steps


def scores(tree: dict, name: str) -> dict[str, tuple[float, float]]:
    """Promedio y bonificación de cada hijo de `name` en un árbol de `steps`."""
    total = tree[name][1]
    return {child: (w / n, math.sqrt(2 * math.log(total) / n))
            for child, (w, n) in sorted(tree.items()) if len(child) == len(name) + 1 and child.startswith(name)}


def descent(run: list[dict], i: int) -> list[tuple[str, dict]]:
    """En la vuelta i (desde 0), cada nodo donde decide UCB1 y lo que vale cada hijo."""
    before, path = run[i - 1]["tree"], "".join(map(str, run[i]["select"]))
    return [(path[:k], scores(before, path[:k])) for k in range(len(path))]


def replies(simulations: int) -> dict[int, tuple[float, int]]:
    """Victorias y visitas de las respuestas de MIN a quitar 2, y en 0, las del propio quitar 2."""
    game = Sticks()
    root = grow(game, game.start(), simulations, random.Random(SEED))
    error = next(c for c in root.children if c.action == 2)
    return {0: (error.wins, error.visits)} | {c.action: (c.wins, c.visits) for c in error.children}


if __name__ == "__main__":
    run = steps(10, SEED)
    print("Cada nodo donde decide UCB1: promedio + bonificación de sus hijos")
    for i in range(6, 10):
        for name, options in descent(run, i):
            cells = "   ".join(f"{child}: {a:.2f} + {b:.2f} = {a + b:.2f}" for child, (a, b) in options.items())
            print(f"{i + 1:2}. en {name or 'raíz':5} {cells}")
        leaf = "".join(map(str, run[i]["leaf"]))
        print(f"    llega a {leaf}, gana {'MAX' if run[i]['utility'] > 0 else 'MIN'}:  "
              + "  ".join(f"{n or 'raíz'} {w:g}/{v}" for n, (w, v) in sorted(run[i]["tree"].items()) if leaf.startswith(n)))
    print("\nMAX quitó 2. Qué responde MIN dentro del árbol")
    print("vueltas   quitar 2   MIN quita 1   MIN quita 2")
    for n in (10, 100, 1000, 10_000):
        row = replies(n)
        print(f"{n:7,}" + "".join(f"{f'{w:g}/{v}':>{k}}" for (w, v), k in zip((row[0], row[1], row[2]), (11, 14, 14))))
