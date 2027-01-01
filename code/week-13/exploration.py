"""Una posta cercana y un hospital lejano: quien explora poco se queda con la posta."""

import numpy as np

from learn import GAMMA, q_learning
from world import World, exact_q, policy_value

ROWS = ("P.I..H",)
PRIZES = {"P": 5.0, "H": 30.0}
EPSILONS = (0.0, 0.05, 0.1, 0.2, 0.4)


def corridor() -> World:
    return World(ROWS, PRIZES, slip=0.0)


def success(world: World, epsilon: float, episodes: int, seeds: int = 30) -> float:
    """Fracción de semillas que aprende a ir al hospital."""
    best = policy_value(world, exact_q(world, GAMMA).argmax(axis=1), GAMMA)
    good = 0
    for seed in range(seeds):
        Q, _ = q_learning(world, episodes, np.random.default_rng(seed), epsilon=epsilon)
        good += policy_value(world, Q.argmax(axis=1), GAMMA) > best - 1e-6
    return good / seeds


def main() -> None:
    world = corridor()
    print("Semillas de 30 que aprenden a ir al hospital")
    print(f"{'epsilon':>8} {'50 episodios':>13} {'200 episodios':>14} {'1000 episodios':>15}")
    for epsilon in EPSILONS:
        row = [round(30 * success(world, epsilon, n)) for n in (50, 200, 1000)]
        print(f"{epsilon:8} {row[0]:13} {row[1]:14} {row[2]:15}")


if __name__ == "__main__":
    main()
