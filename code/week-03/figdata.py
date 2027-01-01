"""Escribe los datos de las figuras de la semana en figures/week-03/data/."""

import json
from pathlib import Path

from channels import REACH, interference, largest_clique, shelters
from csp import ac3, backtrack, coloring
from maps import BORDERS, EDGES
from mundo import load_pisco
from north import problem as north
from talks import problem as talks

OUT = Path(__file__).parents[2] / "figures" / "week-03" / "data"


def write(name: str, data) -> None:
    (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    steps: list = []
    backtrack(north(), forward=True, trace=lambda e, x, a, d, s: steps.append(
        {"event": e, "x": x, "value": a, "domains": d, "assigned": s}))
    write("norte", steps)
    arcs: list = []
    ac3(talks(4), lambda arc, lost, d, queue: arcs.append({"arc": arc, "lost": lost, "domains": d, "queue": queue}))
    write("charlas", arcs)

    colors = backtrack(coloring(BORDERS, EDGES, ["rojo", "verde", "azul", "oro"]), forward=True, mrv=True).solution
    write("peru", {"edges": EDGES, "colors": colors})

    city = load_pisco()
    nodes = shelters(city)
    edges = interference(city, nodes)
    channels = largest_clique(nodes, edges)
    while not (out := backtrack(coloring(nodes, edges, range(1, channels + 1)), forward=True, mrv=True)).solution:
        channels += 1
    streets = sorted({(min(a, b), max(a, b)) for a, row in enumerate(city.streets) for b in row})
    write("canales", {"positions": city.positions, "streets": streets, "edges": edges, "reach": REACH,
                      "channels": channels, "solution": [[n, c] for n, c in sorted(out.solution.items())]})


if __name__ == "__main__":
    main()
