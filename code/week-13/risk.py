"""Cuántas veces cae al entrenar quien ya aprendió la ruta del borde o la de arriba."""

import numpy as np

from cliff import ravine
from world import MOVES, World

EPSILON = 0.1


def route_policy(world: World, row: int) -> np.ndarray:
    """Sube hasta `row`, avanza por esa fila y baja en la última columna."""
    last = len(world.rows[0]) - 1
    return np.array([2 if c == last else 0 if r > row else 2 if r < row else 1 for r, c in world.cells])


def fall_probability(world: World, policy: np.ndarray, epsilon: float = EPSILON) -> float:
    """Exacta: resuelve el sistema de la probabilidad de terminar en X desde cada celda."""
    n = len(world)
    A, b = np.eye(n), np.zeros(n)
    for s in range(n):
        r, c = world.cells[s]
        if world.ends[s]:
            b[s] = world.rows[r][c] == "X"
            continue
        for a in range(len(MOVES)):
            A[s, world.outcome(s, a)[0]] -= epsilon / 4 + (1 - epsilon) * (a == policy[s])
    return float(np.linalg.solve(A, b)[world.start])


def main() -> None:
    world = ravine()
    print(f"Siete ocasiones de caer, a {EPSILON / 4} cada una: {1 - (1 - EPSILON / 4) ** 7:.1%}")
    for name, row in (("borde", 2), ("una fila de por medio", 1), ("dos filas de por medio", 0)):
        print(f"{name:24} cae en {fall_probability(world, route_policy(world, row)):6.1%} de los episodios")


if __name__ == "__main__":
    main()
