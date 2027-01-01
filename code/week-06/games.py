"""Copia de la semana 5.

Juegos de dos jugadores, por turnos, con información completa y suma cero.

Un juego tiene cinco funciones: `start()`, `player(s)` (0 es MAX y 1 es MIN),
`actions(s)` en un orden fijo, `result(s, a)` y `over(s)`. Cuando terminó,
`utility(s)` da el resultado visto por MAX: 1 si ganó, 0 si empató, -1 si perdió.
"""

import math
from dataclasses import dataclass

MAX, MIN = 0, 1
WIN = 1000  # mayor que cualquier evaluación


@dataclass
class Count:
    """Cuántos nodos se visitaron."""

    nodes: int = 0


def minimax(game, state, count: Count) -> tuple[float, object]:
    """Valor exacto y primera acción que lo alcanza. Recorre el juego completo."""
    count.nodes += 1
    if game.over(state):
        return game.utility(state), None
    sign = 1 if game.player(state) == MAX else -1
    best, choice = -math.inf, None
    for action in game.actions(state):
        value = sign * minimax(game, game.result(state, action), count)[0]
        if value > best:
            best, choice = value, action
    return sign * best, choice


def alphabeta(game, state, count: Count, alpha: float = -math.inf, beta: float = math.inf) -> tuple[float, object]:
    """El mismo valor y la misma acción en la raíz, sin recorrerlo todo."""
    count.nodes += 1
    if game.over(state):
        return game.utility(state), None
    choice = None
    if game.player(state) == MAX:
        best = -math.inf
        for action in game.actions(state):
            value, _ = alphabeta(game, game.result(state, action), count, alpha, beta)
            if value > best:
                best, choice = value, action
            alpha = max(alpha, best)
            if alpha >= beta:
                break  # MIN ya tiene algo mejor en otra rama: no dejará llegar aquí
    else:
        best = math.inf
        for action in game.actions(state):
            value, _ = alphabeta(game, game.result(state, action), count, alpha, beta)
            if value < best:
                best, choice = value, action
            beta = min(beta, best)
            if alpha >= beta:
                break
    return best, choice


def search(game, state, depth: int, evaluate, count: Count, alpha: float = -math.inf, beta: float = math.inf,
           prune: bool = True) -> tuple[float, object]:
    """Alfa-beta que mira `depth` jugadas y estima lo demás con `evaluate(s)`, visto por MAX.

    Una victoria vale WIN más la profundidad que sobra: así se prefiere ganar
    antes y perder después. Con `prune=False` es minimax con el mismo corte.
    """
    count.nodes += 1
    if game.over(state):
        return game.utility(state) * (WIN + depth), None
    if depth == 0:
        return evaluate(state), None
    maximizing = game.player(state) == MAX
    best, choice = -math.inf if maximizing else math.inf, None
    for action in game.actions(state):
        value, _ = search(game, game.result(state, action), depth - 1, evaluate, count, alpha, beta, prune)
        if value > best if maximizing else value < best:
            best, choice = value, action
        if maximizing:
            alpha = max(alpha, best)
        else:
            beta = min(beta, best)
        if prune and alpha >= beta:
            break
    return best, choice
