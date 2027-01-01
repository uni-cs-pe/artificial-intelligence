"""Escribe los datos de las figuras de la semana en figures/week-04/data/."""

import json
from pathlib import Path

from camps import BUDGET, METHODS, Camps, experiment
from landscape import COSTS, descent
from local import anneal, run
from mundo import load_pisco

OUT = Path(__file__).parents[2] / "figures" / "week-04" / "data"
SEED = 1


def write(name: str, data) -> None:
    (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    write("paisaje", {"costs": COSTS, "ends": [descent(s) for s in range(len(COSTS))]})
    city = load_pisco()
    problem = Camps(city)
    write("comparacion", experiment(problem))
    steps: list = []
    meter = run(anneal, problem, BUDGET, SEED, **METHODS["Recocido, de 50 a 0.5"][1],
                trace=lambda used, t, state, value: steps.append([used, round(t, 3), state, round(value, 1)]))
    streets = sorted({(min(a, b), max(a, b)) for a, row in enumerate(city.streets) for b in row})
    write("campamentos", {"positions": city.positions, "streets": streets, "steps": steps[::15] + [steps[-1]],
                          "best": meter.best, "best_cost": round(meter.best_cost, 1), "budget": BUDGET})


if __name__ == "__main__":
    main()
