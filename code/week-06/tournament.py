"""Torneo de Conecta 4: MCTS contra alfa-beta, con margen de error."""

import math

import numpy as np

from connect4 import CENTER_FIRST, ConnectFour, center
from games import MAX, Count, search
from mcts import player

GAME = ConnectFour(CENTER_FIRST)


def opening(seed: int, moves: int = 4):
    rng = np.random.default_rng(seed)
    state = GAME.start()
    for _ in range(moves):
        options = GAME.actions(state)
        state = GAME.result(state, options[int(rng.integers(len(options)))])
    return state


def alphabeta_player(depth: int):
    return lambda state: search(GAME, state, depth, center, Count())[1]


def game(first, second, state) -> float:
    """1, 0.5 o 0 para `first`, que mueve las fichas de MAX."""
    while not GAME.over(state):
        mover = first if GAME.player(state) == MAX else second
        state = GAME.result(state, mover(state))
    return (1 + GAME.utility(state)) / 2


def match(a, b, openings: int) -> list[float]:
    """Cada apertura dos veces, con los colores cambiados. Los puntos de `a` en cada partida."""
    points = []
    for seed in range(openings):
        state = opening(seed)
        points += [game(a, b, state), 1 - game(b, a, state)]
    return points


def margin(points) -> float:
    """1.96 errores estándar: un intervalo de cerca de 95 % para el puntaje medio."""
    return 1.96 * float(np.std(points, ddof=1)) / math.sqrt(len(points))


if __name__ == "__main__":
    print("MCTS contra alfa-beta de profundidad 4, 20 aperturas con los dos colores")
    print("simulaciones   gana  empata  pierde   puntaje   margen")
    for simulations in (50, 200, 800):
        points = match(player(GAME, simulations, 0), alphabeta_player(4), 20)
        print(f"{simulations:12} {points.count(1):6} {points.count(0.5):7} {points.count(0):7}"
              f"{np.mean(points):10.2f}{margin(points):9.2f}", flush=True)
