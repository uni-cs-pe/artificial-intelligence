"""Escribe los datos de las figuras de la semana en figures/week-13/data/."""

import json
from pathlib import Path

import numpy as np

from chain import walk
from cliff import RAVINE, path, ravine
from learn import GAMMA, q_learning, sarsa
from world import World, exact_q

OUT = Path(__file__).parents[2] / "figures" / "week-13" / "data"


def smooth(runs: list[list[float]], width: int = 20) -> list[float]:
    """Media entre semillas y después media móvil."""
    mean = np.mean(runs, axis=0)
    return np.convolve(mean, np.ones(width) / width, mode="valid").round(3).tolist()


def error_curve(eta, episodes: int, every: int, seeds: int = 30) -> list[float]:
    """Mediana del error de max Q en el inicio, medida cada `every` episodios."""
    world = World()
    best = exact_q(world, GAMMA)[world.start].max()
    points = range(every, episodes + 1, every)
    return [float(np.median([abs(q_learning(world, n, np.random.default_rng(seed), eta)[0][world.start].max() - best)
                             for seed in range(seeds)])) for n in points]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    world = ravine()
    runs = {}
    for name, method in (("Q-learning", q_learning), ("SARSA", sarsa)):
        Q, _ = method(world, 1000, np.random.default_rng(0))
        returns = [method(world, 500, np.random.default_rng(seed))[1] for seed in range(30)]
        runs[name] = {"path": path(world, Q.argmax(axis=1)), "returns": smooth(returns)}
    chain = [[e, c, round(t, 4), round(v, 4), Q[:3].round(4).tolist()] for e, c, t, v, Q in walk(3)]
    data = {"ravine": RAVINE, "cells": world.cells, "runs": runs, "chain": chain,
            "every": 200, "fixed": error_curve(0.2, 1600, 200, 15), "decreasing": error_curve(None, 1600, 200, 15)}
    (OUT / "rl.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
