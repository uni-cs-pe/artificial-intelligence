"""Escribe los datos de las figuras de la semana en figures/week-02/data/."""

import json
from pathlib import Path

from city_astar import SEED, compare
from mundo import load_pisco, shake

OUT = Path(__file__).parents[2] / "figures" / "week-02" / "data"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = compare(shake(load_pisco(), SEED))
    data = {n: {"path": r.path, "expanded": r.expanded, "cost": r.cost} for n, r in results.items()}
    (OUT / "pisco.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
