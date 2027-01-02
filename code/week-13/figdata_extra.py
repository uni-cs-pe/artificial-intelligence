"""Más datos de figuras: escribe extra.json y pesos.json en figures/week-13/data/.

pesos.json usa el paso del laboratorio: solo se escribe si está la solución.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np

from figdata import OUT
from instability import VARIANTS, weights
from learn import GAMMA, q_learning
from rates import RATES, estimates
from returns import by_hand, first_targets
from transfer import follow, make_map, matrix, train
from twotables import SCRIPT, updates
from world import World, exact_q, policy_value


def histogram(xs: np.ndarray, edges: np.ndarray) -> list[float]:
    return (np.histogram(xs, edges)[0] / len(xs)).round(4).tolist()


def seed_scores() -> list[dict]:
    """El valor de la política que aprende cada una de las 30 semillas."""
    world, rows = World(), []
    for episodes, eta in ((30, 0.2), (100, 0.2), (300, 0.2), (1000, 0.2), (3000, 0.2), (3000, None)):
        values = [policy_value(world, q_learning(world, episodes, np.random.default_rng(seed), eta)[0].argmax(axis=1), GAMMA)
                  for seed in range(30)]
        rows.append({"episodes": episodes, "fixed": eta is not None, "values": np.round(values, 3).tolist()})
    return rows


SOLUTION = Path(__file__).parent / "solution" / "generalize.py"
SMALL = ("....H", "...X.", ".X...", "I....")
EPISODES = ([(3, 0), (3, 1), (2, 1)], [(3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (2, 4), (1, 4), (0, 4)])


def small_features(r: int, c: int) -> np.ndarray:
    """1, distancia al hospital entre 7, ¿hay un derrumbe al lado?"""
    near = any(0 <= r + a < 4 and 0 <= c + b < 5 and SMALL[r + a][c + b] == "X" for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0)))
    return np.array([1, (r + 4 - c) / 7, float(near)])


def weight_trace() -> dict:
    """Los dos episodios que el capítulo sigue a mano con tres pesos."""
    spec = importlib.util.spec_from_file_location("lab_solution", SOLUTION)
    lab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lab)
    W, steps = np.zeros((1, 3)), []

    def values() -> list[list[float | None]]:
        return [[None if SMALL[r][c] in "XH" else round(float(W[0] @ small_features(r, c)), 3) for c in range(5)] for r in range(4)]

    start = values()
    for episode, path in enumerate(EPISODES, 1):
        for s, t in zip(path, path[1:]):
            x, y, letter = small_features(*s), small_features(*t), SMALL[t[0]][t[1]]
            reward, finished = -1.0 + {"H": 20, "X": -20}.get(letter, 0), letter in "HX"
            before, target = W[0] @ x, reward + (0 if finished else 0.9 * W[0] @ y)
            lab.linear_update(W, x, 0, reward, y, finished, 0.1, 0.9)
            steps.append({"ep": episode, "s": s, "t": t, "x": x.round(4).tolist(), "before": round(float(before), 4),
                          "target": round(float(target), 4), "w": W[0].round(4).tolist(), "grid": values()})
    return {"map": SMALL, "start": start, "steps": steps}


def main() -> None:
    world = World()
    Q = exact_q(world, GAMMA)
    policy, exact = Q.argmax(axis=1), np.where(world.ends, 0.0, Q.max(axis=1))
    edges = np.arange(-40, 21, 2.0)
    full, zero = first_targets(world, policy, np.zeros(len(world)), 20000, np.random.default_rng(0))
    _, good = first_targets(world, policy, exact, 20000, np.random.default_rng(0))
    for seed in range(10):  # un ejemplo: las dos llegan en su mapa, y en uno nuevo solo las features
        home, table, W, _ = train(seed)
        if follow(home, (matrix(home) @ W.T).argmax(axis=1))[0] == "hospital":
            break
    other = next(w for w in (make_map(np.random.default_rng(1000 + i)) for i in range(200))
                 if follow(w, table)[0] == "derrumbe" and follow(w, (matrix(w) @ W.T).argmax(axis=1))[0] == "hospital")
    maps = [{"rows": w.rows, "table": follow(w, table)[1], "features": follow(w, (matrix(w) @ W.T).argmax(axis=1))[1]}
            for w in (home, other)]
    data = {
        "hand": [[e, r, np.round(f, 4).tolist(), t, np.round(v, 4).tolist()] for e, r, f, t, v in by_hand(2)],
        "targets": {"edges": edges.tolist(), "full": histogram(full, edges), "zero": histogram(zero, edges),
                    "good": histogram(good, edges), "exact": float(exact[world.start])},
        "tables": [[e, cell, int(c), round(one, 4), round(two, 4), A.round(4).tolist(), B.round(4).tolist()]
                   for e, cell, c, one, two, A, B in updates(SCRIPT)],
        "rates": {name: estimates(rate, 300, np.random.default_rng(1)).round(3).tolist() for name, rate in RATES.items()},
        "seeds": seed_scores(), "maps": maps,
        "unstable": {name: np.round(weights(name, 60), 4).tolist() for name in VARIANTS},
    }
    (OUT / "extra.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    if SOLUTION.exists():
        (OUT / "pesos.json").write_text(json.dumps(weight_trace(), separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
