"""Aprender del episodio completo o de un paso: dos maneras de evaluar una política fija."""

import numpy as np

from learn import GAMMA, MAX_STEPS
from world import World, exact_q

CORRIDOR = ((1, -2.0), (2, -2.0), (3, 8.0))  # tres celdas: a dónde se llega y qué se recibe
ETAS = (0.02, 0.05, 0.1, 0.2, 0.5)

# Ocho registros: pares (lugar, recompensa al salir de ahí) hasta el final.
LOG = [[("loma", -1.0), ("cruce", -5.0)], [("cruce", -5.0)]] + [[("cruce", 10.0)]] * 6


def by_hand(episodes: int, eta: float = 0.5, gamma: float = 0.9) -> list[tuple]:
    """(episodio, retornos, V con retornos, objetivos TD, V con TD) en el pasillo de tres celdas."""
    full, td, rows = np.zeros(3), np.zeros(4), []
    for episode in range(1, episodes + 1):
        targets = []
        for s, (t, reward) in enumerate(CORRIDOR):
            targets.append(reward + gamma * td[t])  # td[3] es el final y vale 0
            td[s] += eta * (targets[-1] - td[s])
        G, returns = 0.0, [0.0] * 3
        for s in (2, 1, 0):  # el retorno se arma de atrás hacia adelante
            G = CORRIDOR[s][1] + gamma * G
            returns[s] = G
            full[s] += eta * (G - full[s])
        rows.append((episode, returns, full.tolist(), targets, td[:3].tolist()))
    return rows


def walk(world: World, policy, rng: np.random.Generator) -> list[tuple[int, float, int]]:
    """Un episodio siguiendo la política: lista de (estado, recompensa, estado siguiente)."""
    s, steps = world.restart(), []
    for _ in range(MAX_STEPS):
        reward, finished = world.act(policy[s], rng)
        steps.append((s, reward, world.state))
        s = world.state
        if finished:
            break
    return steps


def from_returns(world: World, policy, episodes: int, rng, eta: float, every: int = 0) -> np.ndarray:
    """Espera el final y mueve cada estado visitado hacia el retorno que le siguió."""
    V, history = np.zeros(len(world)), []
    for n in range(1, episodes + 1):
        G = 0.0
        for s, reward, _ in reversed(walk(world, policy, rng)):
            G = reward + GAMMA * G
            V[s] += eta * (G - V[s])
        if every and n % every == 0:
            history.append(V.copy())
    return np.array(history) if every else V


def from_steps(world: World, policy, episodes: int, rng, eta: float, every: int = 0) -> np.ndarray:
    """TD: mueve cada estado hacia r + gamma V(s'). Los terminales quedan en 0."""
    V, history = np.zeros(len(world)), []
    for n in range(1, episodes + 1):
        for s, reward, t in walk(world, policy, rng):
            V[s] += eta * (reward + GAMMA * V[t] - V[s])
        if every and n % every == 0:
            history.append(V.copy())
    return np.array(history) if every else V


def first_targets(world: World, policy, V: np.ndarray, episodes: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Desde el inicio: el retorno completo y r + gamma V(s'), una muestra por episodio."""
    full, step = [], []
    for _ in range(episodes):
        path = walk(world, policy, rng)
        full.append(sum(GAMMA ** i * reward for i, (_, reward, _) in enumerate(path)))
        step.append(path[0][1] + GAMMA * V[path[0][2]])
    return np.array(full), np.array(step)


def error(V: np.ndarray, exact: np.ndarray, used: np.ndarray) -> float:
    """Raíz del error cuadrático medio en las celdas por las que pasa la política."""
    return float(np.sqrt(np.mean((V[..., used] - exact[used]) ** 2)))


def used_cells(world: World, policy) -> np.ndarray:
    """Las celdas no terminales que la política visita en 500 episodios."""
    rng = np.random.default_rng(99)
    return np.array(sorted({s for _ in range(500) for s, _, _ in walk(world, policy, rng)}))


def replay(passes: int, eta: float = 0.1, gamma: float = 0.9) -> tuple[dict, dict]:
    """Los ocho registros, leídos muchas veces: valores con retornos y con TD.

    Cada lectura completa mueve cada valor una sola vez, hacia el promedio de
    sus objetivos. Así el orden de los registros no influye.
    """
    full, td = {"loma": 0.0, "cruce": 0.0}, {"loma": 0.0, "cruce": 0.0, None: 0.0}
    for _ in range(passes):
        returns, steps = {"loma": [], "cruce": []}, {"loma": [], "cruce": []}
        for episode in LOG:
            G, after = 0.0, None
            for place, reward in reversed(episode):
                G = reward + gamma * G
                returns[place].append(G)
                steps[place].append(reward + gamma * td[after])
                after = place
        for place in full:
            full[place] += eta * (np.mean(returns[place]) - full[place])
            td[place] += eta * (np.mean(steps[place]) - td[place])
    return full, td


def main() -> None:
    print("Pasillo de tres celdas, eta 0.5, gamma 0.9")
    print("episodio   con el retorno completo     con TD")
    for episode, _, full, _, td in by_hand(3):
        print(f"{episode:8} " + " ".join(f"{x:7.3f}" for x in full) + "    " + " ".join(f"{x:7.3f}" for x in td))
    world = World()
    Q = exact_q(world, GAMMA)
    policy, exact = Q.argmax(axis=1), np.where(world.ends, 0.0, Q.max(axis=1))
    print(f"Objetivos desde el inicio, 20000 episodios; el valor exacto es {exact[world.start]:.2f}")
    print(f"{'objetivo':34} {'media':>7} {'desviación':>11}")
    full, zero = first_targets(world, policy, np.zeros(len(world)), 20000, np.random.default_rng(0))
    _, good = first_targets(world, policy, exact, 20000, np.random.default_rng(0))
    for name, xs in (("retorno completo", full), ("un paso, con V = 0", zero), ("un paso, con V exacto", good)):
        print(f"{name:34} {xs.mean():7.2f} {xs.std():11.2f}")
    used = used_cells(world, policy)
    print("Error medio en las celdas visitadas (30 semillas)")
    print(f"{'episodios':>9} {'método':>10} " + " ".join(f"eta {eta:<5}" for eta in ETAS))
    for episodes in (20, 100, 500):
        for name, method in (("retorno", from_returns), ("TD", from_steps)):
            row = [np.mean([error(method(world, policy, episodes, np.random.default_rng(seed), eta), exact, used)
                            for seed in range(30)]) for eta in ETAS]
            print(f"{episodes:9} {name:>10} " + " ".join(f"{x:9.2f}" for x in row))
    full, td = replay(500)
    print("Ocho registros leídos 500 veces")
    print(f"  retorno completo: loma {full['loma']:6.3f}, cruce {full['cruce']:.3f}")
    print(f"  TD:               loma {td['loma']:6.3f}, cruce {td['cruce']:.3f}")


if __name__ == "__main__":
    main()
