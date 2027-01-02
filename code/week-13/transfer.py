"""Aprender en un mapa y actuar en otros: la tabla contra las features.

Las features dicen cuánto falta para el hospital y qué hay en las celdas vecinas.
Los pesos se ajustan por lotes: se juntan muestras de celdas y acciones al azar y se repite "calcular
los objetivos con los pesos actuales, buscar los pesos que mejor los explican".
"""

import numpy as np

from learn import GAMMA, q_learning
from world import MOVES, World

SIZE = 8
DANGER = slice(7, 11)  # dónde van las cuatro features de derrumbe


def make_map(rng: np.random.Generator, slides: int = 5) -> World:
    """I abajo a la izquierda, H arriba a la derecha y derrumbes X al azar.

    Dos derrumbes nunca se tocan, ni en diagonal, y no hay ninguno junto a I ni a H:
    siempre se puede llegar.
    """
    last = SIZE - 1
    allowed = [(r, c) for r in range(SIZE) for c in range(SIZE) if max(last - r, c) > 1 and max(r, last - c) > 1]
    while True:
        cells = [allowed[i] for i in rng.choice(len(allowed), slides, replace=False)]
        if min((max(abs(a - c), abs(b - d)) for i, (a, b) in enumerate(cells) for c, d in cells[:i]), default=2) > 1:
            break
    grid = [["."] * SIZE for _ in range(SIZE)]
    grid[-1][0], grid[0][-1] = "I", "H"
    for r, c in cells:
        grid[r][c] = "X"
    return World(tuple("".join(row) for row in grid), {"H": 20.0, "X": -20.0}, slip=0.0)


def describe(world: World, s: int) -> np.ndarray:
    """1, cuántas filas y columnas faltan y, por dirección, ¿hay borde? y ¿hay derrumbe?"""
    r, c = world.cells[s]
    around = [world.where.get((r + dr, c + dc)) for dr, dc in MOVES]
    edge = [t is None for t in around]
    slide = [t is not None and world.rows[world.cells[t][0]][world.cells[t][1]] == "X" for t in around]
    return np.array([1, r / SIZE, (SIZE - 1 - c) / SIZE, *edge, *slide], dtype=float)


def matrix(world: World, danger: bool = True) -> np.ndarray:
    """Las features de todas las celdas; sin `danger`, las de derrumbe valen siempre 0."""
    X = np.array([describe(world, s) for s in range(len(world))])
    if not danger:
        X[:, DANGER] = 0
    return X


def samples(world: World, steps: int, rng: np.random.Generator) -> list[tuple]:
    """Experiencia desde celdas al azar: (s, a, r, s', ¿terminó?)."""
    inside, data = [s for s in range(len(world)) if not world.ends[s]], []
    for _ in range(steps):
        s, a = world.restart(int(rng.choice(inside))), int(rng.integers(4))
        reward, finished = world.act(a, rng)
        data.append((s, a, reward, world.state, finished))
    return data


def fit(data: list[tuple], X: np.ndarray, rounds: int = 60) -> np.ndarray:
    """Los pesos W[a] que mejor explican, en mínimos cuadrados, los objetivos de las muestras."""
    s, a, reward, t, finished = (np.array(column) for column in zip(*data))
    W = np.zeros((4, X.shape[1]))
    for _ in range(rounds):
        target = reward + np.where(finished, 0.0, GAMMA * (X[t] @ W.T).max(axis=1))
        W = np.array([np.linalg.lstsq(X[s[a == b]], target[a == b], rcond=None)[0] for b in range(4)])
    return W


def follow(world: World, policy) -> tuple[str, list[int]]:
    """Sigue la política desde el inicio: cómo termina y por dónde pasó."""
    path = [world.start]
    for _ in range(len(world)):
        s, _ = world.outcome(path[-1], int(policy[path[-1]]))
        path.append(s)
        if world.ends[s]:
            r, c = world.cells[s]
            return ("hospital" if world.rows[r][c] == "H" else "derrumbe"), path
    return "no llega", path


def train(seed: int = 0, episodes: int = 2000, steps: int = 3000) -> tuple:
    """El mapa de entrenamiento, la política de la tabla y los pesos, con y sin ver derrumbes."""
    home = make_map(np.random.default_rng(100 + seed))
    table = q_learning(home, episodes, np.random.default_rng(seed), epsilon=0.3)[0].argmax(axis=1)
    data = samples(home, steps, np.random.default_rng(seed))
    return home, table, fit(data, matrix(home)), fit(data, matrix(home, False))


def main() -> None:
    maps = [make_map(np.random.default_rng(1000 + i)) for i in range(200)]
    seeing, blinded = [matrix(w) for w in maps], [matrix(w, False) for w in maps]
    rows, at_home, weights = {}, {}, []
    for seed in range(10):
        home, table, W, blind = train(seed)
        weights += [W[a, DANGER.start + a] for a in range(4)]
        for name, here, acts in (("tabla", table, [table] * 200),
                                 ("features", (matrix(home) @ W.T).argmax(axis=1), [(x @ W.T).argmax(axis=1) for x in seeing]),
                                 ("sin ver derrumbes", (matrix(home, False) @ blind.T).argmax(axis=1),
                                  [(x @ blind.T).argmax(axis=1) for x in blinded])):
            ends = [follow(w, policy)[0] for w, policy in zip(maps, acts)]
            rows.setdefault(name, []).append([ends.count(k) for k in ("hospital", "derrumbe", "no llega")])
            at_home[name] = at_home.get(name, 0) + (follow(home, here)[0] == "hospital")
    print(f"Una tabla de {4 * len(home)} números contra {W.size} pesos. Diez entrenamientos, cada uno en su mapa")
    print("De 200 mapas nuevos: mediana de los diez y, entre paréntesis, el menor y el mayor")
    print(f"{'política':18} {'llega en el suyo':>16} {'hospital':>15} {'derrumbe':>15} {'no llega':>15}")
    for name, counts in rows.items():
        low, high = np.min(counts, axis=0), np.max(counts, axis=0)
        print(f"{name:18} {at_home[name]:10} de 10 " + " ".join(
            f"{m:5.0f} {f'({a}-{b})':>9}" for m, a, b in zip(np.median(counts, axis=0), low, high)))
    print(f"Peso de 'hay un derrumbe hacia allá', en las cuatro direcciones: entre {min(weights):.1f} y {max(weights):.1f}")


if __name__ == "__main__":
    main()
