"""Escribe los datos de las figuras de la semana en figures/week-10/data/."""

import json
from pathlib import Path

import numpy as np

from by_hand import steps
from errors import METHODS, SEEDS, errors, rms
from factors import variable_elimination
from gas import GAS, SEEN
from growth import chain, cost, grid, star
from sampling import sample, weighted_sample

OUT = Path(__file__).parents[2] / "figures" / "week-10" / "data"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    exact = variable_elimination(GAS, "fuga", SEEN)
    sizes = [100, 300, 1_000, 3_000, 10_000, 30_000]
    rng = np.random.default_rng(0)
    drawn = [sample(GAS, rng) for _ in range(1000)]
    rng = np.random.default_rng(0)
    weighted = [(w["fuga"], p) for w, p in (weighted_sample(GAS, SEEN, rng) for _ in range(1000))]
    ns = list(range(3, 16))
    side = [2, 3, 4, 5, 6, 7, 8]
    data = {
        "factors": {k: {"names": f.names, "rows": [[list(r), p] for r, p in f.rows.items()]} for k, f in steps().items()},
        "exact": exact,
        "errors": {"sizes": sizes, "seeds": SEEDS} | {name: [rms(errors(m, GAS, "fuga", SEEN, exact, n)) for n in sizes]
                                                      for name, m in METHODS.items()},
        "thousand": [2 if w["alarma"] and w["llamada"] and w["fuga"] else int(w["alarma"] and w["llamada"]) for w in drawn],
        "weighted": {"with": sum(f for f, _ in weighted), "share": sum(p for f, p in weighted if f) / sum(p for _, p in weighted)},
        "growth": {
            "n": ns, "chain_n": [*ns, 40, 64],
            "chain": [cost(chain(n), f"x{n - 1}", [f"x{i}" for i in range(n - 1)]).biggest for n in [*ns, 40, 64]],
            "star": [cost(star(n), "h1", ["centro"] + [f"h{i}" for i in range(2, n)]).biggest for n in ns],
            "grid_n": [n * n for n in side], "grid": [cost(g, g.names[-1], g.names[:-1]).biggest for g in map(grid, side)],
        },
    }
    (OUT / "week.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
