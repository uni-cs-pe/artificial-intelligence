"""Cuántos nodos visita cada búsqueda en Conecta 4, desde posiciones al azar."""

import numpy as np

from connect4 import CENTER_FIRST, ConnectFour, center
from games import Count, search

POSITIONS, MOVES = 10, 6


def positions(count: int, moves: int) -> list:
    """Posiciones sin terminar, después de `moves` jugadas al azar."""
    game, out, seed = ConnectFour(), [], 0
    while len(out) < count:
        rng = np.random.default_rng(seed)
        state = game.start()
        for _ in range(moves):
            options = game.actions(state)
            state = game.result(state, options[int(rng.integers(len(options)))])
            if game.over(state):
                break
        else:
            out.append(state)
        seed += 1
    return out


def measure(deepest: int = 8, full: int = 5) -> dict[str, dict[int, float]]:
    variants = {
        "minimax": (ConnectFour(), False, full),
        "alfa-beta": (ConnectFour(), True, deepest),
        "desde el centro": (ConnectFour(CENTER_FIRST), True, deepest),
    }
    table = {name: {} for name in variants}
    for name, (game, prune, limit) in variants.items():
        for depth in range(1, limit + 1):
            total = Count()
            for state in positions(POSITIONS, MOVES):
                search(game, state, depth, center, total, prune=prune)
            table[name][depth] = total.nodes / POSITIONS
    return table


if __name__ == "__main__":
    table = measure()
    print(f"Conecta 4: nodos en promedio, {POSITIONS} posiciones tras {MOVES} jugadas al azar")
    print(f"{'profundidad':>11}" + "".join(f"{name:>17}" for name in table))
    for depth in table["alfa-beta"]:
        print(f"{depth:11}" + "".join(f"{row[depth]:17,.0f}" if depth in row else f"{'-':>17}" for row in table.values()))
