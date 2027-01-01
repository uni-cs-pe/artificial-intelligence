"""La misma cuadrícula con otras recompensas: qué comportamiento sale de cada una."""

import numpy as np

from grid import GAMMA, make_grid
from mdp import MDP, policy_iteration

TRAP = ("..PH",
        ".#..",
        "I...")


def arrival(mdp: MDP, policy: np.ndarray, start: int, end: int, steps: int = 1000) -> float:
    """Probabilidad de haber llegado a `end` en a lo más `steps` pasos."""
    states = np.arange(len(policy))
    where = np.zeros(len(policy))
    where[start] = 1
    for _ in range(steps):
        where = where @ mdp.P[policy, states]
    return where[end]


def main() -> None:
    for step in (-0.1, -1.0, -20.0, 1.5):
        grid = make_grid(step=step)
        policy, V, _ = policy_iteration(grid.mdp, GAMMA)
        start = grid.index("I")
        print(f"Cada paso vale {step}: llega al hospital {100 * arrival(grid.mdp, policy, start, grid.index('H')):.1f} %, "
              f"cae en el derrumbe {100 * arrival(grid.mdp, policy, start, grid.index('X')):.1f} %")
        print(grid.draw(policy))
    for bonus in (0, 1, 5):
        grid = make_grid(TRAP, bonus={"P": bonus})
        policy, V, _ = policy_iteration(grid.mdp, GAMMA)
        print(f"Premio de {bonus} por pasar por la posta P: en 1000 pasos llega "
              f"{100 * arrival(grid.mdp, policy, grid.index('I'), grid.index('H')):.1f} %")
        print(grid.draw(policy))


if __name__ == "__main__":
    main()
