"""Escribe figures/week-07/data/notes.json: los datos de las figuras que amplían el capítulo."""

import itertools
import json
from pathlib import Path

from by_hand import KB, QUERIES
from crates import one_goal_at_a_time, three
from deliveries import small
from learning import alarm, learn
from logic import holds, show
from parity import two_counts
from planning import astar, h_add, h_max, h_plus, result
from random_sat import measure as random_calls
from relaxed import best_way, h_relaxed, medicine, real_and_relaxed
from sat import Stats, dpll
from worth import measure, times_in_pisco

OUT = Path(__file__).parents[2] / "figures" / "week-07" / "data" / "notes.json"


def worlds() -> list[dict]:
    rows = [dict(zip("erm", row)) for row in itertools.product([True, False], repeat=3)]
    return [{"world": m, "kb": holds(KB, m), "queries": [holds(q, m) for q in QUERIES.values()]} for m in rows]


def conflicts() -> list[dict]:
    return [{"level": {show([x]): n for x, n in s["level"].items()},
             "broken": show(s["broken"]) if "broken" in s else None, "new": show(s["new"]) if "new" in s else None}
            for s in learn(alarm()).trace]


def parity() -> dict:
    sizes, out = (4, 6, 8, 10, 12), {"symbols": [], "parity": [], "random": []}
    for n in sizes:
        clauses, stats = two_counts(n), Stats()
        dpll(clauses, stats=stats)
        symbols = len({x.lstrip("-") for c in clauses for x in c})
        out["symbols"].append(symbols)
        out["parity"].append(stats.calls)
        out["random"].append(random_calls(symbols, round(4.3 * symbols))[1])
    return out


def crates() -> dict:
    problem = three()

    def states(steps):
        state, out = problem.start, [sorted(problem.start)]
        for a in steps:
            state = result(state, a)
            out.append(sorted(state))
        return {"steps": [a.name for a in steps], "states": out}

    apart = one_goal_at_a_time(problem, ["sobre(A,B)", "sobre(B,C)"])
    return {"together": states(astar(problem).steps), "apart": states([a for p in apart for a in p.steps])}


def parallel() -> list[dict]:
    problem = medicine()
    cost, way = best_way(problem.start, problem, max)
    wanted = ("camion(cruce)", "camion(posta)", "camion(mercado)", "cargada(medicina)", "en(medicina,posta)")
    return [{"fact": f, "action": way[f].name, "start": cost[f] - way[f].cost, "end": cost[f]} for f in wanted]


def estimates() -> list[dict]:
    return [{"name": name, "values": {"h_max": h_max(p.start, p), "h_plus": h_plus(p.start, p),
                                      "relaxed": h_relaxed(p.start, p), "h_add": h_add(p.start, p), "real": astar(p).cost}}
            for name, p in (("agua y gasas", small()), ("medicina", medicine()), ("cajones", three()))]


def work() -> list[dict]:
    times = times_in_pisco()
    return [{"boxes": b, **{name: {"expanded": r["expanded"], "looked": r["looked"]}
                            for name, r in measure(times, b, 20).items()}} for b in (1, 2, 3, 4)]


def main() -> None:
    data = {"worlds": worlds(), "conflicts": conflicts(), "parity": parity(), "crates": crates(), "parallel": parallel(),
            "grow": [[name, sorted(real), sorted(free)] for name, real, free in real_and_relaxed(medicine())],
            "estimates": estimates(), "work": work()}
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
