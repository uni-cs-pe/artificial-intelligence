"""Un camino corto al borde de una quebrada y uno largo y seguro: Q-learning y SARSA."""

import numpy as np

from learn import GAMMA, epsilon_greedy, q_learning, sarsa
from world import World, policy_value

RAVINE = ("........",
          "........",
          "........",
          "IXXXXXXH")


def ravine() -> World:
    """Sin desvíos: el único azar es el de quien explora."""
    return World(RAVINE, {"H": 20.0, "X": -50.0}, slip=0.0)


def path(world: World, policy) -> list[int]:
    """El recorrido sin explorar, hasta terminar o repetir una celda."""
    s, seen = world.start, []
    while s not in seen:
        seen.append(s)
        if world.ends[s]:
            break
        s, _ = world.outcome(s, policy[s])
    return seen


def main() -> None:
    world = ravine()
    print("30 semillas, 1000 episodios, epsilon 0.1, eta 0.2")
    print(f"{'':12} {'entrenando':>11} {'caídas':>8} {'sin explorar':>13} {'pasos':>6}")
    for name, method in (("Q-learning", q_learning), ("SARSA", sarsa)):
        online, falls, values, steps = [], [], [], []
        for seed in range(30):
            Q, returns = method(world, 1000, np.random.default_rng(seed))
            policy = Q.argmax(axis=1)
            online.append(np.mean(returns[-200:]))
            falls.append(100 * np.mean([x < -40 for x in returns[-200:]]))
            route = path(world, policy)
            values.append(policy_value(world, policy, GAMMA))
            steps.append(len(route) - 1 if world.rows[world.cells[route[-1]][0]][world.cells[route[-1]][1]] == "H" else np.inf)
        print(f"{name:12} {np.mean(online):11.1f} {np.mean(falls):7.1f}% {np.median(values):13.2f} {np.median(steps):6.0f}")
    print("entrenando: recompensa media por episodio en los últimos 200")
    for name, method in (("Q-learning", q_learning), ("SARSA", sarsa)):
        Q, _ = method(world, 1000, np.random.default_rng(0))
        print(f"{name}, semilla 0\n{world.draw(Q.argmax(axis=1))}")


if __name__ == "__main__":
    main()
