"""¿Mirar más lejos gana partidas? Torneo de alfa-beta contra sí mismo, con distinta profundidad."""

import numpy as np

from connect4 import CENTER_FIRST, ConnectFour, center
from games import MAX, Count, search

GAME = ConnectFour(CENTER_FIRST)


def opening(seed: int, moves: int = 4):
    """Una posición sin terminar tras unas jugadas al azar: sin esto, todas las partidas serían la misma."""
    rng = np.random.default_rng(seed)
    state = GAME.start()
    for _ in range(moves):
        options = GAME.actions(state)
        state = GAME.result(state, options[int(rng.integers(len(options)))])
    return state


def fixed(depth: int, evaluate=center):
    """Un jugador: recibe un estado y devuelve una columna."""
    return lambda state: search(GAME, state, depth, evaluate, Count())[1]


def game(first, second, state) -> int:
    """Juega hasta el final. `first` mueve las fichas de MAX. Devuelve 1, 0 o -1, visto por `first`."""
    while not GAME.over(state):
        mover = first if GAME.player(state) == MAX else second
        state = GAME.result(state, mover(state))
    return GAME.utility(state)


def match(a, b, openings) -> tuple[int, int, int]:
    """Cada apertura se juega dos veces, con los colores cambiados. Devuelve ganadas, empatadas y perdidas de `a`."""
    results = []
    for state in openings:
        results += [game(a, b, state), -game(b, a, state)]
    return results.count(1), results.count(0), results.count(-1)


if __name__ == "__main__":
    openings = [opening(seed) for seed in range(20)]
    print("Conecta 4: 20 aperturas al azar, cada una con los dos colores (40 partidas)")
    print("duelo                      gana  empata  pierde")
    for deep, shallow in ((2, 1), (4, 2), (6, 4), (5, 4)):
        won, drawn, lost = match(fixed(deep), fixed(shallow), openings)
        print(f"profundidad {deep} contra {shallow}   {won:7} {drawn:7} {lost:7}")
