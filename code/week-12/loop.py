"""La posta que se cobra varias veces: cuánto suma dar vueltas y cuánto se demora en llegar."""

import numpy as np

from backup import steps
from grid import GAMMA, make_grid
from mdp import policy_iteration
from rewards import TRAP, arrival


def totals(bonus: float, moves: int, leave: bool) -> list[float]:
    """Suma descontada sin desvíos. Tres pasos hasta la puerta de P, y después salir hacia H o dar vueltas."""
    rewards = [-1, -1, -1, bonus - 1]
    rewards += [19] if leave else [-1 if i % 2 == 0 else bonus - 1 for i in range(moves - 4)]
    return np.cumsum([GAMMA**i * r for i, r in enumerate(rewards)]).tolist()


def main() -> None:
    print("premio   llega en 20 pasos   en 1000   pasos en promedio")
    for bonus in (0, 1, 3, 4.5, 4.75, 5):
        grid = make_grid(TRAP, bonus={"P": bonus})
        policy = policy_iteration(grid.mdp, GAMMA)[0]
        few, many = (100 * arrival(grid.mdp, policy, grid.index("I"), grid.index("H"), n) for n in (20, 1000))
        print(f"{bonus:6} {few:17.1f} % {many:7.1f} % {steps(grid, policy):15.1f}")
    print(f"Sin desvíos y con premio 5: ir directo suma {totals(5, 5, True)[-1]:.2f}; "
          f"dar vueltas, {totals(5, 20, False)[-1]:.2f} en 20 pasos y {totals(5, 2000, False)[-1]:.2f} sin límite")


if __name__ == "__main__":
    main()
