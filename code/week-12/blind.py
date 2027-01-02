"""Un plan fijo contra una política: dónde está la brigada después de cada paso, sin sortear nada."""

import numpy as np

from grid import GAMMA, Grid, make_grid, table
from mdp import policy_iteration

PLAN = [0, 0, 0, 1, 1, 1]  # tres veces al norte y tres al este


def spread(grid: Grid, moves) -> list[np.ndarray]:
    """La distribución tras cada paso. Cada movimiento es una acción para todos o una por estado."""
    states = np.arange(len(grid.cells))
    where = [(states == grid.index("I")).astype(float)]
    for move in moves:
        where.append(where[-1] @ grid.mdp.P[move, states])
    return where


def main() -> None:
    grid = make_grid()
    policy = policy_iteration(grid.mdp, GAMMA)[0]
    plan, smart = spread(grid, PLAN), spread(grid, [policy] * 30)
    print("Dónde termina el plan fijo, en %")
    print(table(grid, 100 * plan[-1]))
    h, x = grid.index("H"), grid.index("X")
    print(f"plan, 6 pasos:       hospital {100 * plan[-1][h]:5.1f} %   derrumbe {100 * plan[-1][x]:4.1f} %")
    for k in (6, 10, 20, 30):
        print(f"política, {k:2} pasos:  hospital {100 * smart[k][h]:5.1f} %   derrumbe {100 * smart[k][x]:4.1f} %")


if __name__ == "__main__":
    main()
