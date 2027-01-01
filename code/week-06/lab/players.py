"""Laboratorio de la semana 6: un MCTS mejor para Conecta 4, y cómo saber si es mejor.

Completen las seis funciones marcadas con TODO, en este orden. `make test`
las comprueba una por una y `make lab` juega los torneos.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from connect4 import CENTER_FIRST, ConnectFour, four
from mcts import Node, backpropagate, best, expand, select

GAME = ConnectFour(CENTER_FIRST)


def drop(state, column: int, who: int):
    """El tablero si `who` (0 es MAX, 1 es MIN) pone una ficha en la columna, le toque o no."""
    taken = state[0] | state[1]
    base = 1 << (7 * column)
    stone = (taken + base) & ~taken & (63 * base)
    return (state[0] | stone, state[1]) if who == 0 else (state[0], state[1] | stone)


def winning_columns(state, who: int) -> list[int]:
    """Columnas jugables donde `who` completaría cuatro en línea con una ficha."""
    raise NotImplementedError("TODO 1")


def careful(game, state, rng) -> int:
    """Como `simulate`, pero quien mueve gana si puede; si no, tapa una victoria
    inmediata del rival; y si no hay ninguna, juega al azar. Devuelve la utilidad."""
    raise NotImplementedError("TODO 2")


def focus(node: Node) -> None:
    """Deja en `node.untried` solo las jugadas urgentes: las que ganan ya; si no hay,
    las que tapan una victoria inmediata. Sin urgencias, no cambia nada.
    Se llama con un nodo recién creado. Si el juego terminó, `untried` sigue vacía."""
    raise NotImplementedError("TODO 3")


def find(root: Node, state) -> Node | None:
    """El nodo de `state` si es la raíz, un hijo o un nieto de `root`; si no está, None."""
    raise NotImplementedError("TODO 4")


class TreePlayer:
    """Un jugador que conserva el árbol entre sus jugadas."""

    def __init__(self, simulations: int, seed: int, rollout=careful, focused: bool = True):
        self.simulations, self.rollout, self.focused = simulations, rollout, focused
        self.rng = random.Random(seed)
        self.root = None

    def __call__(self, state) -> int:
        """1. Buscar `state` en el árbol anterior con `find`. Si está, ese nodo pasa a
           ser la raíz: se le quita el padre. Si no, crear un nodo nuevo.
        2. Hacer `self.simulations` iteraciones más, con las cuatro fases de mcts.py y
           c = raíz de 2. Si `self.focused`, llamar a `focus` con cada nodo recién creado.
        3. Guardar la raíz en `self.root` y devolver la acción más visitada.
        """
        raise NotImplementedError("TODO 5")


def paired_interval(points) -> tuple[float, float]:
    """Puntaje medio y margen de cerca de 95 %, con la APERTURA como unidad.

    `points` viene de `tournament.match`: las partidas 0 y 1 son de la primera
    apertura, la 2 y la 3 de la segunda... Promedien cada pareja y calculen
    1.96 errores estándar de esos promedios (desviación con n - 1).
    """
    raise NotImplementedError("TODO 6")
