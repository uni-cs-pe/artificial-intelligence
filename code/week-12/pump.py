"""La bomba de agua del albergue: tres estados, dos acciones, todo a mano."""

import numpy as np

from mdp import MDP, evaluate, policy_iteration, q_values, value_iteration

STATES = ["buena", "gastada", "rota"]
ACTIONS = ["usar", "cuidar"]
GAMMA = 0.9


def pump() -> MDP:
    P, R = np.zeros((2, 3, 3)), np.zeros((2, 3, 3))
    P[0] = [[0.7, 0.3, 0], [0, 0.5, 0.5], [0, 0, 1]]  # usar
    P[1] = [[1, 0, 0], [1, 0, 0], [1, 0, 0]]          # cuidar: queda buena
    R[0] = [[10, 10, 10], [6, 6, 6], [0, 0, 0]]       # miles de litros
    R[1] = [[-2, -2, -2], [-2, -2, -2], [-15, -15, -15]]
    return MDP(P, R)


def show(V) -> str:
    return "  ".join(f"{x:7.3f}" for x in V)


def main() -> None:
    mdp = pump()
    V, history = value_iteration(mdp, GAMMA)
    print("barrido  " + "  ".join(f"{s:>7}" for s in STATES) + "   mejor acción")
    for k in (0, 1, 2, 3, 4, 10, 50, len(history) - 1):
        best = q_values(mdp, history[k], GAMMA).argmax(axis=0)
        print(f"{k:7}  {show(history[k])}   " + ", ".join(ACTIONS[a] for a in best))
    print("Usar siempre  ", show(evaluate(mdp, np.array([0, 0, 0]), GAMMA)))
    policy, V, steps = policy_iteration(mdp, GAMMA)
    print("Políticas que visita la iteración de políticas")
    for p in steps:
        print("  " + ", ".join(ACTIONS[a] for a in p).ljust(24), show(evaluate(mdp, p, GAMMA)))
    print("Con otros descuentos")
    for gamma in (0.0, 0.3, 0.5, 0.7, 0.9, 0.99):
        policy, V, _ = policy_iteration(mdp, gamma)
        print(f"  {gamma:4}  " + ", ".join(ACTIONS[a] for a in policy).ljust(24), show(V))


if __name__ == "__main__":
    main()
