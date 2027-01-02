"""Parar porque los valores casi no cambian: cuánto falta de verdad."""

import numpy as np

from grid import make_grid
from mdp import MDP, policy_iteration, q_values
from pump import pump


def stop_when_still(mdp: MDP, gamma: float, change: float = 0.01) -> tuple[int, float, float]:
    """Barridos hasta que nada cambie más de `change`, error que queda y lo que aseguraba la cota."""
    exact, V, k = policy_iteration(mdp, gamma)[1], np.zeros(mdp.P.shape[1]), 0
    while True:
        new, k = q_values(mdp, V, gamma).max(axis=0), k + 1
        last, V = np.abs(new - V).max(), new
        if last < change:
            return k, float(np.abs(V - exact).max()), float(gamma / (1 - gamma) * last)


if __name__ == "__main__":
    print("Parar cuando ningún valor cambia más de 0.01")
    print("               gamma  barridos  error real    cota")
    for name, mdp, gammas in (("bomba", pump(), (0.9, 0.99, 0.999)), ("cuadrícula", make_grid().mdp, (0.9, 0.95, 0.99))):
        for gamma in gammas:
            k, error, bound = stop_when_still(mdp, gamma)
            print(f"{name:12} {gamma:7} {k:9} {error:11.4f} {bound:7.3f}")
