"""Copia de la semana 5.

Conecta 4: siete columnas, seis filas, y gana quien alinea cuatro fichas.

El tablero se guarda en dos enteros, uno por jugador. La casilla de la columna
c y la fila r (0 es la de abajo) es el bit 7 * c + r. Cada columna usa 7 bits: el
séptimo queda siempre en 0 y separa una columna de la siguiente.
"""

COLUMNS, ROWS = 7, 6
BOTTOM = [1 << (7 * c) for c in range(COLUMNS)]
TOP = [1 << (7 * c + ROWS - 1) for c in range(COLUMNS)]
FULL = sum(((1 << ROWS) - 1) << (7 * c) for c in range(COLUMNS))
CENTER_FIRST = [3, 2, 4, 1, 5, 0, 6]


def four(stones: int) -> bool:
    """¿Hay cuatro seguidas? Los saltos 1, 7, 6 y 8 son vertical, horizontal y las dos diagonales."""
    for step in (1, 7, 6, 8):
        pairs = stones & (stones >> step)
        if pairs & (pairs >> (2 * step)):
            return True
    return False


class ConnectFour:
    """Un estado es (fichas de MAX, fichas de MIN). `order` es el orden en que se prueban las columnas."""

    def __init__(self, order=range(COLUMNS)):
        self.order = list(order)

    def start(self):
        return 0, 0

    def player(self, state):
        return (state[0] | state[1]).bit_count() & 1

    def actions(self, state):
        taken = state[0] | state[1]
        return [c for c in self.order if not taken & TOP[c]]

    def result(self, state, column):
        mine, other = state
        taken = mine | other
        # Sumar 1 en la base de la columna enciende su primera casilla libre.
        stone = (taken + BOTTOM[column]) & ~taken & (((1 << ROWS) - 1) << (7 * column))
        return (mine, other | stone) if taken.bit_count() & 1 else (mine | stone, other)

    def over(self, state):
        # Solo pudo ganar quien acaba de jugar.
        last = state[1 - self.player(state)]
        return (state[0] | state[1]) == FULL or four(last)

    def utility(self, state):
        return 1 if four(state[0]) else -1 if four(state[1]) else 0


COLUMN_VALUE = [0, 1, 2, 3, 2, 1, 0]
COLUMN_MASK = [((1 << ROWS) - 1) << (7 * c) for c in range(COLUMNS)]


def center(state) -> int:
    """Una evaluación mínima: cada ficha vale más cuanto más cerca del centro. No mira líneas."""
    mine, other = state
    return sum(v * ((mine & m).bit_count() - (other & m).bit_count()) for v, m in zip(COLUMN_VALUE, COLUMN_MASK))


def play(moves, game=None):
    """El estado después de una lista de columnas."""
    game = game or ConnectFour()
    state = game.start()
    for column in moves:
        if game.over(state) or column not in game.actions(state):
            raise ValueError(f"jugada imposible: {column}")
        state = game.result(state, column)
    return state


def show(state) -> str:
    """El tablero como texto: X es MAX y O es MIN."""
    cell = lambda c, r: "X" if state[0] >> (7 * c + r) & 1 else "O" if state[1] >> (7 * c + r) & 1 else "."
    rows = [" ".join(cell(c, r) for c in range(COLUMNS)) for r in reversed(range(ROWS))]
    return "\n".join(rows + [" ".join(map(str, range(COLUMNS)))])
