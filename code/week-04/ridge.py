"""Una cresta: dos vehículos avanzan juntos por una avenida de seis cuadras, cada uno en una cuadra de 0 a 5.

Cada cuadra que le falta a uno cuesta 1. Cada cuadra que los separa cuesta 3.
"""

from itertools import product

SIZE, GAP = 6, 3
ONE = ((1, 0), (-1, 0), (0, 1), (0, -1))  # se mueve uno
BOTH = ONE + ((1, 1), (-1, -1))  # o los dos a la vez, en el mismo sentido


def cost(a: int, b: int) -> int:
    return (SIZE - 1 - a) + (SIZE - 1 - b) + GAP * abs(a - b)


def descent(state: tuple[int, int], moves) -> list[tuple[int, int]]:
    """El camino del descenso. Entre iguales, el primer movimiento de la lista."""
    path = [state]
    while True:
        a, b = path[-1]
        around = [(a + x, b + y) for x, y in moves if 0 <= a + x < SIZE and 0 <= b + y < SIZE]
        best = min(around, key=lambda s: cost(*s))
        if cost(*best) >= cost(a, b):
            return path
        path.append(best)


def ends(moves) -> dict[tuple[int, int], tuple[int, int]]:
    return {s: descent(s, moves)[-1] for s in product(range(SIZE), repeat=2)}


if __name__ == "__main__":
    print("desde (2, 2), costo", cost(2, 2), "| avanza uno:", cost(3, 2), "| avanzan los dos:", cost(3, 3))
    for name, moves in (("se mueve uno", ONE), ("uno o los dos", BOTH)):
        final = ends(moves)
        print(f"{name:14} mínimos locales: {len(set(final.values()))}   inicios que llegan a (5, 5): "
              f"{sum(s == (5, 5) for s in final.values())} de {len(final)}")
    print("desde (3, 0), moviendo uno:", descent((3, 0), ONE))
