"""¿Cuántas simulaciones hacen falta para no caer en una trampa de Conecta 4?"""

import random

import numpy as np

from connect4 import CENTER_FIRST, ConnectFour, center
from games import WIN, Count, search
from mcts import mcts

GAME = ConnectFour(CENTER_FIRST)
REPLIES = 3  # la trampa: el rival gana a la fuerza en tres jugadas o menos


def losing(state) -> set[int]:
    """Columnas con las que quien mueve pierde a la fuerza dentro de REPLIES jugadas."""
    sign = 1 if GAME.player(state) == 0 else -1
    return {c for c in GAME.actions(state)
            if sign * search(GAME, GAME.result(state, c), REPLIES, center, Count())[0] <= -WIN}


def traps(count: int, moves: int = 12) -> list:
    """Posiciones al azar, sin victoria inmediata, donde al menos dos columnas pierden y otra no."""
    out, seed = [], 0
    while len(out) < count:
        rng = np.random.default_rng(seed)
        seed += 1
        state = GAME.start()
        for _ in range(moves):
            options = GAME.actions(state)
            state = GAME.result(state, options[int(rng.integers(len(options)))])
            if GAME.over(state):
                break
        else:
            bad, options = losing(state), GAME.actions(state)
            wins = any(GAME.over(GAME.result(state, c)) for c in options)
            if not wins and 2 <= len(bad) < len(options):
                out.append((state, bad))
    return out


def measure(budgets=(25, 50, 100, 200, 400, 800), count: int = 60) -> dict[int, int]:
    positions = traps(count)
    return {n: sum(mcts(GAME, state, n, random.Random(i)) in bad for i, (state, bad) in enumerate(positions))
            for n in budgets}


if __name__ == "__main__":
    positions = traps(60)
    share = np.mean([len(bad) / len(GAME.actions(state)) for state, bad in positions])
    print(f"60 posiciones con trampa. Jugando al azar se cae en {share:.0%}")
    print("simulaciones   cae en")
    for n, falls in measure().items():
        print(f"{n:12} {falls:5} de 60")
