"""Demorar: una derrota que la búsqueda cree evitar, y una victoria que deja para después."""

import math

import numpy as np

from connect4 import CENTER_FIRST, ConnectFour, center, play, show
from games import MAX, WIN, Count, search
from horizon import MOVES as HORIZON

GAME = ConnectFour(CENTER_FIRST)
LOST = [5, 6, 6, 1, 0, 2, 4, 4, 4, 1, 0, 2, 2, 4, 4, 6]  # le toca a X, y ya perdió


def by_column(state, depth: int) -> dict[int, float]:
    """El valor exacto de cada columna con ese corte."""
    return {c: search(GAME, GAME.result(state, c), depth - 1, center, Count())[0] for c in sorted(GAME.actions(state))}


def flat(state, depth: int, alpha=-math.inf, beta=math.inf):
    """Como `search`, pero toda victoria vale WIN, sin importar cuándo llega."""
    if GAME.over(state):
        return GAME.utility(state) * WIN, None
    if depth == 0:
        return center(state), None
    maximizing = GAME.player(state) == MAX
    best, choice = -math.inf if maximizing else math.inf, None
    for column in GAME.actions(state):
        value, _ = flat(GAME.result(state, column), depth - 1, alpha, beta)
        if value > best if maximizing else value < best:
            best, choice = value, column
        if maximizing:
            alpha = max(alpha, best)
        else:
            beta = min(beta, best)
        if alpha >= beta:
            break
    return best, choice


def finish(state, chooser) -> tuple[int, int]:
    """X elige con `chooser` y O mira 2 jugadas. Devuelve (jugadas hasta el final, resultado)."""
    moves = 0
    while not GAME.over(state):
        column = chooser(state) if GAME.player(state) == MAX else search(GAME, state, 2, center, Count())[1]
        state, moves = GAME.result(state, column), moves + 1
    return moves, GAME.utility(state)


def one_from_winning(tries: int = 300) -> list:
    """Posiciones al azar donde X puede ganar en la siguiente jugada."""
    out = []
    for seed in range(tries):
        rng, state = np.random.default_rng(seed), GAME.start()
        for _ in range(2 * int(rng.integers(5, 9))):
            if GAME.over(state):
                break
            options = GAME.actions(state)
            state = GAME.result(state, options[int(rng.integers(len(options)))])
        if not GAME.over(state) and search(GAME, state, 1, center, Count())[0] >= WIN:
            out.append(state)
    return out


def last_line(state) -> list[int]:
    """X elige mirando 5 jugadas; después los dos miran 6."""
    line, depth = [], 5
    while not GAME.over(state):
        line.append(search(GAME, state, depth, center, Count())[1])
        state, depth = GAME.result(state, line[-1]), 6
    return line


if __name__ == "__main__":
    for title, moves, depths in (("La posición de horizon.py", HORIZON, range(3, 8)), ("Otra, donde X ya perdió", LOST, range(2, 8))):
        state = play(moves)
        print(title)
        if moves is LOST:
            print(show(state))
        print("profundidad  " + "".join(f"{f'col {c}':>7}" for c in range(7)))
        for depth in depths:
            print(f"{depth:11}  " + "".join(f"{v:7}" for v in by_column(state, depth).values()))
        print()
    print(f"Partida desde ahí: {last_line(play(LOST))}")
    states = one_from_winning()
    for name, method in (("WIN + depth", lambda s: search(GAME, s, 5, center, Count())[1]), ("WIN a secas", lambda s: flat(s, 5)[1])):
        ends = [finish(s, method) for s in states]
        slow = [m for m, _ in ends if m > 1]
        print(f"{name}: {len(ends)} posiciones con victoria en 1. Demora en {len(slow)}, hasta {max(m for m, _ in ends)} jugadas; "
              f"gana {sum(u == 1 for _, u in ends)}")
