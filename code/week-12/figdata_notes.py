"""Escribe figures/week-12/data/notes.json: los datos de las figuras que amplían el capítulo."""

import json
from pathlib import Path

import numpy as np

from alert import BELIEFS, SEND, WAIT, threshold
from backup import CELL, parts
from blind import PLAN, spread
from grid import GAMMA, make_grid
from loop import totals
from mdp import evaluate, policy_iteration, q_values
from rewards import TRAP
from solved import medicine
from zones import OTHER_START, sweeps, zones

OUT = Path(__file__).parents[2] / "figures" / "week-12" / "data" / "notes.json"


def main() -> None:
    grid, trap = make_grid(), make_grid(TRAP)
    policy, V, history = policy_iteration(grid.mdp, GAMMA)
    s, Q = grid.cells.index(CELL), q_values(grid.mdp, V, GAMMA)
    data = {
        "alert": {"send": SEND, "wait": WAIT, "limit": threshold(3, 8), "beliefs": BELIEFS},
        "blind": {"plan": [p.tolist() for p in spread(grid, PLAN)],
                  "policy": [p.tolist() for p in spread(grid, [policy] * 20)], "actions": policy.tolist()},
        "backup": [{"q": float(Q[a, s]), "parts": parts(grid, V, s, a)} for a in range(4)],
        "zones": {"a": [v.tolist() for v in sweeps([0, 0], 0.5, 6)], "b": [v.tolist() for v in sweeps(OTHER_START, 0.5, 6)],
                  "exact": policy_iteration(zones(), 0.5)[1].tolist()},
        "rounds": [{"policy": p.tolist(), "values": evaluate(grid.mdp, p, GAMMA).tolist()} for p in history],
        "loop": {"rows": TRAP, "cells": trap.cells, "leave": totals(5, 5, True), "turns": totals(5, 26, False)},
        "medicine": policy_iteration(medicine(), 0.9)[1].tolist(),
    }
    OUT.write_text(json.dumps(data, separators=(",", ":"), default=lambda x: np.asarray(x).tolist()), encoding="utf-8")


if __name__ == "__main__":
    main()
