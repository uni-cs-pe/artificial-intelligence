"""Las cuentas de los ejercicios resueltos."""

import numpy as np

from mdp import MDP, policy_iteration, q_values
from pump import pump

OFFERS = ((0.5, 2.0), (0.3, 6.0), (0.2, 10.0))  # (probabilidad, miles de litros)


def medicine() -> MDP:
    """Pasillo de cuatro celdas: botica en la 0 y hospital en la 3. Estados 0-3 sin medicinas y 4-7 con ellas."""
    P, R = np.zeros((2, 8, 8)), np.full((2, 8, 8), -1.0)
    for s in range(8):
        cell, carrying = s % 4, s >= 4
        for a, move in enumerate((-1, 1)):
            t = min(max(cell + move, 0), 3)
            P[a, s, t + 4 * (carrying or t == 0)] = 1
    R[:, :, 7] = 19
    P[:, 7], R[:, 7] = np.eye(8)[7], 0
    return MDP(P, R)


def offers() -> MDP:
    """Estados: la oferta de hoy, y al final 'aceptada'. Acciones: aceptar y esperar."""
    P, R = np.zeros((2, 4, 4)), np.zeros((2, 4, 4))
    P[0, :, 3] = 1
    P[1, :3, :3] = [p for p, _ in OFFERS]
    P[1, 3, 3] = 1
    R[0, :3, 3] = [x for _, x in OFFERS]
    return MDP(P, R)


def residual(V: np.ndarray, gamma: float = 0.9) -> tuple[np.ndarray, float]:
    """Un barrido sobre la tabla de la bomba, y cuánto cambia el valor que más cambia."""
    new = q_values(pump(), V, gamma).max(axis=0)
    return new, float(np.abs(new - V).max())


def main() -> None:
    V = policy_iteration(medicine(), 0.9)[1]
    print("1. sin medicinas", " ".join(f"{x:.3f}" for x in V[:4]), "  con medicinas", " ".join(f"{x:.3f}" for x in V[4:7]))
    for gamma in (0.9, 0.85):
        policy, V, _ = policy_iteration(offers(), gamma)
        wait = gamma * sum(p * v for (p, _), v in zip(OFFERS, V))
        print(f"2. gamma {gamma}: esperar vale {wait:.3f}; se aceptan", [x for a, (_, x) in zip(policy, OFFERS) if a == 0])
    exact = policy_iteration(pump(), 0.9)[1]
    for name, V in (("A", [34.988, 10.909, 0.0]), ("B", [74.5, 65.0, 50.0])):
        new, change = residual(np.array(V))
        print(f"3. tabla {name}: un barrido da", " ".join(f"{x:.3f}" for x in new),
              f"  cambia {change:.3f}; error asegurado {change / 0.1:.1f}, real {np.abs(V - exact).max():.3f}")


if __name__ == "__main__":
    main()
