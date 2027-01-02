"""Repartir agua en dos zonas: un MDP de dos estados para seguir a mano."""

import numpy as np

from mdp import MDP, evaluate, policy_iteration, q_values

STATES = ["centro", "loma"]
ACTIONS = ["repartir", "subir"]
OTHER_START = np.array([30.0, -10.0])


def zones() -> MDP:
    P = np.array([[[1, 0], [0.5, 0.5]],   # repartir: en la loma, la mitad de las veces hay que bajar
                  [[0, 1], [0, 1]]])      # subir; estando en la loma solo hace perder el día
    R = np.array([[[4, 4], [8, 8]], [[-1, -1], [-1, -1]]])
    return MDP(P, R.astype(float))


def sweeps(start, gamma: float, n: int) -> list[np.ndarray]:
    out = [np.asarray(start, dtype=float)]
    for _ in range(n):
        out.append(q_values(zones(), out[-1], gamma).max(axis=0))
    return out


def main() -> None:
    exact = policy_iteration(zones(), 0.5)[1]
    print("gamma 0.5: dos comienzos distintos")
    print("barrido   desde (0, 0)     desde (30, -10)   distancia")
    a, b = sweeps([0, 0], 0.5, 6), sweeps(OTHER_START, 0.5, 6)
    for k, (u, w) in enumerate(zip(a, b)):
        print(f"{k:7}  {u[0]:6.3f} {u[1]:7.3f}   {w[0]:7.3f} {w[1]:8.3f}   {np.abs(u - w).max():9.3f}")
    print(f" exacto  {exact[0]:6.3f} {exact[1]:7.3f}")
    print("gamma 0.9: iteración de políticas")
    policy, V, steps = policy_iteration(zones(), 0.9)
    for pi in steps:
        v = evaluate(zones(), pi, 0.9)
        q = q_values(zones(), v, 0.9)
        print(f"  centro {ACTIONS[pi[0]]}, loma {ACTIONS[pi[1]]}: V = {v[0]:.3f}, {v[1]:.3f}"
              f"   en el centro, repartir {q[0, 0]:.3f} y subir {q[1, 0]:.3f}")


if __name__ == "__main__":
    main()
