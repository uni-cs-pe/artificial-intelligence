"""Recompensas intermedias: un premio ingenuo y uno que sale de un potencial."""

from collections.abc import Callable

import numpy as np

from learn import GAMMA, MAX_STEPS, epsilon_greedy
from world import World, policy_value

ROWS = ("..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "..........",
        "I........H")
type Extra = Callable[[int, int, bool], float]


def field() -> World:
    """Un campo abierto sin costo por paso: hasta llegar, ninguna señal."""
    return World(ROWS, {"H": 20.0}, step=0.0)


def distance(world: World, s: int) -> int:
    r, c = world.cells[s]
    return (len(ROWS) - 1 - r) + (len(ROWS[0]) - 1 - c)


def no_bonus(world: World) -> Extra:
    return lambda s, t, finished: 0.0


def naive(world: World) -> Extra:
    """Tres puntos cada vez que el paso acerca al hospital. No castiga alejarse."""
    return lambda s, t, finished: 3.0 * (distance(world, t) < distance(world, s))


def potential(world: World) -> Extra:
    """gamma * F(t) - F(s), con F mayor cerca del hospital y 0 al terminar."""
    def F(s: int, finished: bool = False) -> float:
        return 0.0 if finished else -float(distance(world, s))

    return lambda s, t, finished: GAMMA * F(t, finished) - F(s)


def learn(world: World, extra: Extra, episodes: int, rng: np.random.Generator, eta: float = 0.2,
          epsilon: float = 0.1) -> np.ndarray:
    Q = np.zeros((len(world), 4))
    for _ in range(episodes):
        s = world.restart()
        for _ in range(MAX_STEPS):
            a = epsilon_greedy(Q[s], epsilon, rng)
            reward, finished = world.act(a, rng)
            t = world.state
            reward += extra(s, t, finished)
            Q[s, a] += eta * (reward + (0 if finished else GAMMA * Q[t].max()) - Q[s, a])
            s = t
            if finished:
                break
    return Q


def main() -> None:
    world = field()
    print("Valor desde el inicio, con la recompensa ORIGINAL (mediana de 10 semillas)")
    print(f"{'episodios':>9} {'sin premio':>11} {'ingenuo':>9} {'potencial':>10}")
    for episodes in (20, 100, 300):
        row = []
        for make in (no_bonus, naive, potential):
            extra = make(world)
            row.append(np.median([policy_value(world, learn(world, extra, episodes, np.random.default_rng(seed)).argmax(axis=1), GAMMA)
                                  for seed in range(10)]))
        print(f"{episodes:9} {row[0]:11.2f} {row[1]:9.2f} {row[2]:10.2f}")


if __name__ == "__main__":
    main()
