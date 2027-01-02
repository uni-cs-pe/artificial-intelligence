"""Una trampa de Conecta 4 por dentro: cómo una respuesta que gana se pierde en el promedio."""

import random

from blunders import GAME, losing, traps
from connect4 import show
from mcts import best, grow

STATE = traps(23)[22][0]  # le toca a X y solo una columna tapa la amenaza de O
BUDGETS = (100, 200, 400, 800, 1600)


def watch(column: int, budgets=BUDGETS, seed: int = 0) -> list[dict]:
    """Con cada presupuesto: qué se elige, la cuenta de `column` y la de cada respuesta del rival."""
    out = []
    for n in budgets:
        root = grow(GAME, STATE, n, random.Random(seed))
        node = next(c for c in root.children if c.action == column)
        out.append({"n": n, "best": best(root), "node": [node.wins, node.visits],
                    "columns": {c.action: [c.wins, c.visits] for c in sorted(root.children, key=lambda c: c.action)},
                    "replies": {c.action: [c.wins, c.visits] for c in sorted(node.children, key=lambda c: c.action)}})
    return out


def falls(budget: int, seeds: int = 20) -> int:
    """En cuántas semillas se elige una columna que pierde."""
    bad = losing(STATE)
    return sum(best(grow(GAME, STATE, budget, random.Random(s))) in bad for s in range(seeds))


if __name__ == "__main__":
    print(show(STATE))
    print("\nColumnas que pierden a la fuerza:", sorted(losing(STATE)))
    print("\nX juega 4. Victorias de O / visitas según su respuesta")
    print("simulaciones   elige   X con la 4" + "".join(f"{f'O {c}':>7}" for c in range(7)))
    for row in watch(4):
        w, v = row["node"]
        cells = "".join(f"{f'{a:g}/{b}':>7}" for a, b in row["replies"].values())
        print(f"{row['n']:12} {row['best']:7} {f'{w:g}/{v}':>12}{cells}")
    print("\nDe 20 semillas, cuántas caen:", {n: falls(n) for n in BUDGETS})
