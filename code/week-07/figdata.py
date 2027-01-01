"""Escribe los datos de las figuras de la semana en figures/week-07/data/."""

import itertools
import json
from pathlib import Path

from bridge import KB, RULES
from deliveries import small
from logic import holds, show, symbols
from planning import astar, result
from random_sat import REPEATS, measure
from sat import Stats, dpll
from small_sat import CLAUSES

OUT = Path(__file__).parents[2] / "figures" / "week-07" / "data"


def worlds() -> dict:
    """Qué mundos quedan después de cada regla, y en cuáles hace falta la camioneta."""
    names = symbols(KB)
    rows = [dict(zip(names, row)) for row in itertools.product([True, False], repeat=len(names))]
    alive, stages = list(range(len(rows))), []
    for rule in (*RULES, "r"):
        alive = [i for i in alive if holds(rule, rows[i])]
        stages.append(alive)
    return {"stages": stages, "k": [i for i, m in enumerate(rows) if m["k"]]}


def search_trace() -> dict:
    stats = Stats()
    dpll(CLAUSES, stats=stats)
    return {"clauses": [show(c) for c in CLAUSES],
            "steps": [{"rule": rule, "literal": show([lit]) if lit else "", "left": [show(c) for c in rest]}
                      for rule, lit, rest in stats.trace]}


def plan() -> dict:
    problem = small()
    state, states = problem.start, [sorted(problem.start)]
    steps = astar(problem).steps
    for a in steps:
        state = result(state, a)
        states.append(sorted(state))
    return {"steps": [a.name for a in steps], "states": states}


def hard() -> dict:
    ratios = [2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 7, 8]
    rows = [measure(40, round(40 * r)) for r in ratios]
    return {"ratios": ratios, "repeats": REPEATS, "sat": [s for s, _ in rows], "calls": [c for _, c in rows]}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, data in (("worlds", worlds()), ("dpll", search_trace()), ("plan", plan()), ("hard", hard())):
        (OUT / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
