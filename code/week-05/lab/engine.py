"""Laboratorio de la semana 5: un motor de Conecta 4.

Completen las cinco funciones marcadas con TODO, en este orden. `make test`
las comprueba una por una y `make lab` mide cuánto gana el motor.

Todos los valores son vistos por MAX, como en games.py.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from connect4 import CENTER_FIRST, COLUMNS, ROWS, ConnectFour
from games import MAX, WIN

GAME = ConnectFour(CENTER_FIRST)

# Las 69 líneas de cuatro casillas del tablero, cada una como un entero con cuatro bits.
WINDOWS = [
    sum(1 << (7 * (c + i * dc) + r + i * dr) for i in range(4))
    for c in range(COLUMNS) for r in range(ROWS) for dc, dr in ((0, 1), (1, 0), (1, 1), (1, -1))
    if c + 3 * dc < COLUMNS and 0 <= r + 3 * dr < ROWS
]

EXACT, LOWER, UPPER = "exacto", "cota inferior", "cota superior"


class Stop(Exception):
    """Se acabó el presupuesto de nodos."""


def evaluate(state) -> int:
    """Suma sobre WINDOWS. Una línea donde solo hay fichas de MAX vale 1 si tiene
    dos y 5 si tiene tres; con fichas de MIN, lo mismo en negativo. Las líneas con
    fichas de los dos, o con menos de dos, valen 0."""
    raise NotImplementedError("TODO 1")


def ordered(state, hint=None) -> list[int]:
    """Las columnas posibles, desde el centro, pero con `hint` al principio si se puede jugar."""
    raise NotImplementedError("TODO 2")


class Engine:
    """Alfa-beta con tabla de transposición y profundización iterativa."""

    def __init__(self, evaluate=evaluate, use_table: bool = True):
        self.evaluate = evaluate
        self.use_table = use_table
        self.table = {}  # (estado, profundidad) -> (valor, tipo, columna)
        self.hints = {}  # estado -> la última columna que resultó mejor
        self.nodes = 0
        self.budget = math.inf

    def store(self, state, depth: int, value, column, alpha, beta) -> None:
        """Guarda un resultado con su tipo. `alpha` y `beta` son los que tenía el nodo AL ENTRAR.

        Si value <= alpha, lo que se sabe es una cota superior; si value >= beta,
        una cota inferior; y entre los dos, el valor exacto.
        """
        raise NotImplementedError("TODO 3")

    def search(self, state, depth: int, alpha=-math.inf, beta=math.inf):
        """Lo mismo que `games.search`, con la tabla y el orden. Devuelve (valor, columna).

        1. Contar el nodo, y lanzar Stop si se pasa de `self.budget`.
        2. Resolver los casos terminado y depth == 0 como en games.search.
        3. Si `self.use_table` y la clave está en la tabla, devolver lo guardado
           solo si es exacto o si su cota basta para cortar.
        4. Recorrer `ordered(state, self.hints.get(state))` con alfa-beta.
        5. Guardar la mejor columna en `self.hints` y, si se usa, el resultado en la tabla.
        """
        raise NotImplementedError("TODO 4")

    def choose(self, state, budget: int):
        """Profundización iterativa: busca a profundidad 1, 2, 3... y devuelve
        (columna, profundidad) de la última búsqueda que TERMINÓ antes de gastar
        `budget` nodos. Para también si ya sabe quién gana o no quedan casillas.

        Al empezar, vacía `table` y `hints` y pone `nodes` en 0.
        """
        raise NotImplementedError("TODO 5")
