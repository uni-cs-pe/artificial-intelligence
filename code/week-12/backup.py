"""Las cuatro acciones de una celda, sumando a sumando, y la regla del vecino de mayor valor."""

import numpy as np

from grid import ARROWS, GAMMA, MOVES, Grid, make_grid
from mdp import evaluate, policy_iteration, q_values
from rewards import arrival

CELL = (2, 3)  # la que está debajo del derrumbe


def parts(grid: Grid, V: np.ndarray, s: int, a: int) -> list[tuple[float, float, float, int]]:
    """Cada resultado posible: (probabilidad, recompensa, valor de la celda a la que se llega, celda)."""
    return [(float(p), float(grid.mdp.R[a, s, t]), float(V[t]), t) for t, p in enumerate(grid.mdp.P[a, s]) if p]


def best_neighbour(grid: Grid, V: np.ndarray) -> np.ndarray:
    """La regla equivocada: caminar hacia la celda de mayor V. Chocar cuenta como quedarse."""
    where = {cell: i for i, cell in enumerate(grid.cells)}
    return np.array([np.argmax([V[where.get((r + dr, c + dc), s)] for dr, dc in MOVES])
                     for s, (r, c) in enumerate(grid.cells)])


def main() -> None:
    grid = make_grid()
    policy, V, _ = policy_iteration(grid.mdp, GAMMA)
    s, Q = grid.cells.index(CELL), q_values(grid.mdp, V, GAMMA)
    for a in range(4):
        terms = " + ".join(f"{p:.1f}({r:.0f} + 0.95·{v + 0:.2f})" for p, r, v, _ in parts(grid, V, s, a))
        print(f"{ARROWS[a]} {Q[a, s]:7.2f} = {terms}")
    wrong, start = best_neighbour(grid, V), grid.index("I")
    for name, pi in (("la política óptima", policy), ("ir al vecino de mayor valor", wrong)):
        print(f"{name}: V(inicio) = {evaluate(grid.mdp, pi, GAMMA)[start]:.2f}, "
              f"llega {100 * arrival(grid.mdp, pi, start, grid.index('H')):.1f} %, "
              f"pasos en promedio {steps(grid, pi):.1f}")
    print(grid.draw(wrong))


def steps(grid: Grid, policy: np.ndarray) -> float:
    """Cuántos pasos se dan en promedio desde el inicio hasta terminar: otro sistema lineal."""
    going = np.array([s for s in range(len(policy)) if not grid.is_end(s)])
    P = grid.mdp.P[policy[going], going][:, going]
    return float(np.linalg.solve(np.eye(len(going)) - P, np.ones(len(going)))[list(going).index(grid.index("I"))])


if __name__ == "__main__":
    main()
