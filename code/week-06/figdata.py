"""Escribe los datos de las figuras de la semana 6."""

import json
from pathlib import Path

import numpy as np

from blunders import GAME, measure, traps
from mcts import player
from tournament import alphabeta_player, margin, match
from trace import SEED, steps

OUT = Path("/work/figures/week-06/data")

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "palitos.json").write_text(json.dumps(steps(6, SEED)))
    share = float(np.mean([len(bad) / len(GAME.actions(state)) for state, bad in traps(60)]))
    (OUT / "trampas.json").write_text(json.dumps({"random": share, "falls": measure(), "total": 60}))
    duels = {}
    for simulations in (50, 200, 800):
        points = match(player(GAME, simulations, 0), alphabeta_player(4), 20)
        mean, error = float(np.mean(points)), margin(points)
        duels[simulations] = [mean, error, f"{mean:.2f} ± {error:.2f}"]
    (OUT / "torneo.json").write_text(json.dumps(duels))
