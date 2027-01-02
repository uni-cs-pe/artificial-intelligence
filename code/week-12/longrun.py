"""Una política fija convierte el MDP en una cadena; y qué pasa si los números están mal."""

import numpy as np

from mdp import MDP, evaluate, policy_iteration
from pump import ACTIONS, GAMMA, pump

CARE = np.array([0, 1, 1])  # usar la buena y cuidar las otras


def share_of_days(mdp: MDP, policy: np.ndarray) -> np.ndarray:
    """La distribución estacionaria de la cadena: p = p P, y suma 1."""
    n = len(policy)
    P = mdp.P[policy, np.arange(n)]
    return np.linalg.lstsq(np.vstack([P.T - np.eye(n), np.ones(n)]), np.append(np.zeros(n), 1), rcond=None)[0]


def other_pump(wears: float = 0.3, breaks: float = 0.5) -> MDP:
    """La bomba, si la buena se gasta o la gastada se rompe con otra probabilidad."""
    mdp = pump()
    P = mdp.P.copy()
    P[0, 0], P[0, 1] = [1 - wears, wears, 0], [0, 1 - breaks, breaks]
    return MDP(P, mdp.R)


def main() -> None:
    mdp, p = pump(), share_of_days(pump(), CARE)
    daily = (mdp.P * mdp.R).sum(axis=2)[CARE, np.arange(3)]
    print("Parte de los días en cada estado:", " ".join(f"{abs(x):.4f}" for x in p), f"  recompensa por día: {p @ daily:.3f}")
    for gamma in (0.9, 0.99, 0.999):
        print(f"  gamma {gamma}: (1 - gamma) V =", " ".join(f"{x:.3f}" for x in (1 - gamma) * evaluate(mdp, CARE, gamma)))
    print("Valor con la bomba gastada si el manual se equivocó")
    print("se gasta  se rompe  cuidarla   lo mejor")
    for wears, breaks in ((0.3, 0.5), (0.3, 0.1), (0.3, 0.0), (0.6, 0.5), (0.9, 0.5), (0.9, 0.1)):
        mdp = other_pump(wears, breaks)
        best, V, _ = policy_iteration(mdp, GAMMA)
        print(f"{wears:8} {breaks:9} {evaluate(mdp, CARE, GAMMA)[1]:9.2f} {V[1]:10.2f}  {ACTIONS[best[1]]}")


if __name__ == "__main__":
    main()
