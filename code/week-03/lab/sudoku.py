"""Laboratorio 3: sudoku, propagando DENTRO de la búsqueda.

Las casillas se numeran de 0 a 80 por filas. Un sudoku es un texto de 81
caracteres, con "." en las vacías. `domains[c]` es la lista de dígitos que
todavía sirven en la casilla c.

En los apuntes AC-3 se corre una vez, antes de buscar. Aquí se propaga después
de cada asignación, y eso obliga a poder deshacerlo.
"""

UNITS = (
    [[9 * r + c for c in range(9)] for r in range(9)]
    + [[9 * r + c for r in range(9)] for c in range(9)]
    + [[9 * (3 * a + i) + 3 * b + j for i in range(3) for j in range(3)] for a in range(3) for b in range(3)]
)


def start_domains(text):
    return [list(range(1, 10)) if ch == "." else [int(ch)] for ch in text]


def peers(cell):
    """Las casillas que comparten fila, columna o bloque con `cell`: sin ella, sin repetir y en orden."""
    # TODO 1: ¿cuántas son? ¿Cuántas restricciones de a dos tiene un sudoku?
    raise NotImplementedError


def propagate(domains, cells, saved):
    """Quita el valor de cada casilla ya decidida de `cells` a sus vecinas, y sigue con las que se decidan.

    Antes de cambiar un dominio agrega (casilla, dominio anterior) a `saved`, y
    pone una lista NUEVA en domains[casilla]. Devuelve False apenas un dominio
    quede vacío, y True si no.
    """
    # TODO 2: es AC-3 con una idea más: en "distintos", ¿cuándo pierde apoyo un valor?
    raise NotImplementedError


def undo(domains, saved):
    """Deja `domains` como estaba antes de los cambios anotados en `saved`."""
    # TODO 3: ¿importa el orden, si una casilla cambió dos veces?
    raise NotImplementedError


def only_place(domains, saved):
    """Si en una fila, columna o bloque un dígito cabe en una sola casilla, va ahí. Repite hasta que nada cambie.

    Cada casilla que se decide así se propaga con `propagate`. Devuelve False si
    un dígito no cabe en ninguna casilla de su unidad o si `propagate` falla.
    """
    # TODO 4
    raise NotImplementedError


def solutions(text, limit=1, hidden=True):
    """Hasta `limit` soluciones, como textos, y cuántas asignaciones hicieron falta.

    Propaga al empezar y después de cada asignación (con `only_place` si
    `hidden`). Elige la casilla sin decidir con menos valores; entre iguales, la
    primera. Una asignación es cada valor que se prueba en una casilla sin decidir.
    """
    # TODO 5: con limit=2 sirve para saber si un sudoku está bien hecho.
    raise NotImplementedError
