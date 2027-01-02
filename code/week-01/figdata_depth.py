"""Datos de las figuras que amplían el capítulo: figures/week-01/data/depth.json."""

import json

import jugs
import reflex
from city_depth import expansion_costs
from city_search import SEED
from figdata import OUT
from memory import frontier_trace
from mundo import load_pisco, shake
from search import bfs, iterative_deepening, uniform_cost
from tree import grid, path_layers, state_layers, tree_layers

GOAL = "101"  # la meta de la profundización iterativa, en la tercera capa


def binary(node):
    return [(node + i, 1) for i in "01"]


def main() -> None:
    at_hospital = lambda s: s == reflex.HOSPITAL
    layer, parent, frontier = {(0, 0): 0}, {}, [(0, 0)]
    for state in frontier:  # la lista crece mientras se recorre: es la cola de BFS
        for child, _ in jugs.successors(state):
            if child not in layer:
                layer[child], parent[child] = layer[state] + 1, state
                frontier.append(child)
    nodes, costs = expansion_costs(shake(load_pisco(), SEED))
    data = {
        "reflex": {
            "reflejo": reflex.reflex_grid(),
            "metas": bfs(reflex.START, at_hospital, reflex.successors).path,
            "utilidad": uniform_cost(reflex.START, at_hospital, reflex.successors).path,
            "slow": sorted(reflex.SLOW),
        },
        "grid": {name: f((0, 0), grid, 6) for name, f in
                 (("tree", tree_layers), ("path", path_layers), ("states", state_layers))},
        "jugs": {"layers": [[list(s), d, parent.get(s)] for s, d in layer.items()],
                 "path": bfs((0, 0), lambda s: 4 in s, jugs.successors).path},
        "frontiers": {"bfs": frontier_trace(2, 3, False), "dfs": frontier_trace(2, 3, True)},
        "deepening": iterative_deepening("", lambda s: s == GOAL, binary).expanded,
        "rings": {"nodes": nodes, "minutes": [round(c / 60, 5) for c in costs]},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "depth.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
