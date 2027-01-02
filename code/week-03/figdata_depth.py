"""Datos de las figuras que amplían el capítulo: figures/week-03/data/depth.json."""

import json

from csp import ac3, backtrack, coloring
from exam_day import METHODS, problem as exam_day
from figdata import OUT
from hard_zone import measure
from maps import BORDERS, EDGES
from moments import STEPS, TRIO, after
from groups import crowded
from north import problem as north
from repeaters import problem as repeaters
from solved import COLORS, peel
from tree_csp import PARENT, problem as tree, solve_tree


def tried(csp, **options) -> list:
    """Cada asignación de una corrida, con su profundidad: así se dibuja el árbol."""
    out: list = []
    backtrack(csp, trace=lambda event, x, a, domains, assigned: event != "deshace" and out.append(
        {"x": x, "value": a, "depth": len(assigned), "fails": event == "falla", "domains": domains}), **options)
    return out


def moments() -> list:
    """Los dominios son los de la corrida de north.py, cuyas primeras asignaciones son las de STEPS."""
    run: list = []
    backtrack(north(), forward=True, trace=lambda event, x, a, domains, assigned: run.append((assigned, domains)))
    rows = []
    for i, (assigned, domains) in enumerate(run[:len(STEPS)]):
        assert assigned == dict(STEPS[:i + 1])
        rows.append({"assigned": assigned, "domains": domains, "group": crowded(domains, TRIO),
                     "ac3": ac3(after(assigned))[0] is None, "forward": not all(domains.values())})
    return rows


def main() -> None:
    arcs: list = []
    ac3(repeaters(), lambda arc, lost, domains, queue: arcs.append(
        {"arc": arc, "lost": lost, "domains": domains, "queue": queue}))
    passes: list = []
    solve_tree(tree(), PARENT, lambda event, p, x, lost, domains, solution: passes.append(
        {"event": event, "p": p, "x": x, "lost": lost, "domains": domains, "solution": solution}))
    data = {
        "exams": {name: tried(exam_day(), **options) for name, options in list(METHODS.items())[:2]},
        "repeaters": arcs,
        "moments": moments(),
        "north": {"orden fijo": tried(north(), forward=True), "MRV": tried(north(), forward=True, mrv=True)},
        "zone": measure(),
        "tree": passes,
        "peel": peel(coloring(BORDERS, EDGES, [*COLORS, "oro"]), 4)[0],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "depth.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
