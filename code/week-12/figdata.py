"""Escribe los datos de las figuras de la semana en figures/week-12/data/."""

import json
from pathlib import Path

import numpy as np

from convergence import errors
from grid import GAMMA, MAP, make_grid
from mdp import policy_iteration, q_values, value_iteration
from rewards import TRAP

OUT = Path(__file__).parents[2] / "figures" / "week-12" / "data"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    grid = make_grid()
    _, history = value_iteration(grid.mdp, GAMMA)
    sync, same = errors(grid.mdp, GAMMA, 40)
    panels = [make_grid(step=step) for step in (-0.1, -1.0, -20.0, 1.5)]
    trap = [make_grid(TRAP, bonus={"P": bonus}) for bonus in (0, 5)]

    def policies(grids):
        return [{"rows": g.rows, "cells": g.cells, "policy": policy_iteration(g.mdp, GAMMA)[0].tolist()} for g in grids]

    data = {
        "rows": MAP, "cells": grid.cells, "gamma": GAMMA,
        "values": [np.round(h, 4).tolist() for h in history],
        "policies": [q_values(grid.mdp, h, GAMMA).argmax(axis=0).tolist() for h in history],
        "sync": sync, "same": same, "panels": policies(panels), "trap": policies(trap),
    }
    (OUT / "grid.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
