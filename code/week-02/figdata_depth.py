"""Datos de las figuras que amplían el capítulo: figures/week-02/data/depth.json."""

import json

from astar import astar, zero
from astar_trace import steps
from beam_trace import STACK, layers, word
from city_astar import SEED, endpoints, straight_line
from figdata import OUT
from ida_trace import rounds
from mundo import load_pisco, shake
from pancakes import gap
from weaker import measure
import reopen
import small_graph
import weighted


def contours() -> dict:
    """Esquinas en el orden en que salen, con su f en minutos: g para costo uniforme, g + h para A*."""
    city = shake(load_pisco(), SEED)
    start, goal = endpoints(city)
    line = straight_line(city, goal)
    out = {}
    for name, h in (("Costo uniforme", zero), ("A*", line)):
        r = astar(start, lambda s: s == goal, city.neighbors, h)
        g = {start: 0.0}
        for a in r.expanded:
            for b, t in city.neighbors(a):
                g[b] = min(g.get(b, float("inf")), g[a] + t)
        out[name] = {"nodes": r.expanded, "f": [round((g[a] + h(a)) / 60, 5) for a in r.expanded]}
    return out


def as_rows(run) -> list:
    return [[s.state, s.g, s.priority, s.kind, s.heap] for s in run]


def main() -> None:
    data = {
        "contours": contours(),
        "reopen": {str(r).lower(): as_rows(steps(reopen.GRAPH, reopen.H, reopening=r)) for r in (False, True)},
        "weighted": {str(w): as_rows(steps(weighted.GRAPH, weighted.H, weight=w)) for w in (1, 2)},
        "ida": rounds(small_graph.GRAPH, small_graph.H),
        "beam": {str(w): [[[[word(s), gap(s)] for s in part] for part in layer] for layer in layers(STACK, w)]
                 for w in (1, 2)},
        "weaker": measure(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "depth.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
