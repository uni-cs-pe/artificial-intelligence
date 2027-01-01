"""Escribe los datos de las figuras de la semana en figures/week-01/data/."""

import json
from pathlib import Path

from city_search import SEED, compare, endpoints
from mundo import load_pisco, shake

OUT = Path(__file__).parents[2] / "figures" / "week-01" / "data"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    city = shake(load_pisco(), SEED)
    start, goal = endpoints(city)
    results = compare(city)
    edges = sorted({(min(a, b), max(a, b)) for a, row in enumerate(city.streets) for b in row})
    data = {
        "positions": city.positions, "edges": edges, "blocked": sorted(city.blocked),
        "start": start, "goal": goal,
        "runs": {n: {"path": r.path, "expanded": r.expanded, "cost": r.cost} for n, r in results.items()},
    }
    (OUT / "pisco.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
