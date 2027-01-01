"""Laboratorio 2: el rompecabezas de 8 piezas.

Un tablero es una tupla de 9 números leída por filas; el 0 es el hueco. Un
movimiento desliza al hueco una pieza vecina y cuesta 1. A* ya está hecho en
astar.py: aquí se escriben el problema y sus heurísticas.
"""

GOAL = (1, 2, 3,
        4, 5, 6,
        7, 8, 0)


def successors(board):
    """Lista de (tablero, 1). El orden es el de la pieza que se mueve: arriba, izquierda, derecha, abajo del hueco."""
    # TODO 1: ¿dónde está el hueco? ¿Qué casillas vecinas existen de verdad?
    # Cuidado con los bordes: las casillas 2 y 3 son seguidas en la tupla y no
    # son vecinas en el tablero.
    raise NotImplementedError


def misplaced(board):
    """Cuántas piezas están fuera de su lugar. ¿Se cuenta el hueco?"""
    # TODO 2
    raise NotImplementedError


def manhattan(board):
    """Suma, por cada pieza, de las filas y columnas que la separan de su lugar."""
    # TODO 3
    raise NotImplementedError


def linear_conflict(board):
    """Manhattan más 2 por cada pieza que tendrá que salir de su línea.

    Miren una fila y, en ella, solo las piezas cuyo lugar está en ESA fila. Si
    dos están en orden invertido, una tiene que salir de la fila para dejar
    pasar a la otra y después volver: 2 movimientos que Manhattan no cuenta.
    Con 3 2 1 no basta con que salga una. Hay que sumar 2 por el MENOR número
    de piezas que, al quitarlas, deja a las demás en orden. Igual por columnas.
    """
    # TODO 4: si suman de más, la heurística deja de ser admisible.
    raise NotImplementedError
