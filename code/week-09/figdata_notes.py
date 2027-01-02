"""Escribe figures/week-09/data/notes.json: los datos de las figuras que amplían el capítulo."""

import json
from pathlib import Path

from acting import force
from blackout import CAUSES, CLUES, PRIORS, follow
from by_hand import worlds_of_the_query
from effects import BOTH, EITHER, injured_rates, visited_streets
from gas import GAS
from mornings import MORNINGS
from network import query
from orders import ORDERS, build
from reach import GIVEN, SEVEN
from sensor import FALSE_ALARM, HIT
from separation import is_open, paths
from solved import FRIDGE

OUT = Path(__file__).parents[2] / "figures" / "week-09" / "data" / "notes.json"
T, F = True, False


def two_causes(net, x) -> dict:
    c, g = net.cpt["corte"][()], net.cpt[x][()]
    return {"corte": c, "other": g, "dark": [net.cpt["oscuras"][row] for row in ((T, T), (T, F), (F, T), (F, F))],
            "belief": [query(net, x), query(net, x, {"oscuras": T}), query(net, x, {"oscuras": T, "corte": T})]}


def main() -> None:
    blocked, injured, visited = visited_streets(200_000, seed=0)
    data = {
        "mornings": [[list(w), n] for w, n in MORNINGS.items()],
        "blackout": {"causes": CAUSES, "prior": PRIORS, "likelihood": list(CLUES.values()),
                     "steps": [[products, belief] for _, products, belief in follow(PRIORS)]},
        "sensor": {"hit": HIT, "false": FALSE_ALARM},
        "building": {x: list(ps) for x, ps in GAS.parents.items()},
        "query": [[[w[x] for x in GAS.names[:3]], factors, p] for w, factors, p in worlds_of_the_query()],
        "causes": [two_causes(EITHER, "foco"), two_causes(BOTH, "generador")],
        "selection": [injured_rates(blocked, injured, blocked | ~blocked), injured_rates(blocked, injured, visited)],
        "seven": {"edges": [[u, v] for v, ps in SEVEN.parents.items() for u in ps],
                  "paths": paths(SEVEN, "H", "N"),
                  "given": [[sorted(g), [is_open(SEVEN, p, g) for p in paths(SEVEN, "H", "N")]] for g in GIVEN]},
        "orders": [{"size": net.size(), "order": net.names, "parents": {x: list(ps) for x, ps in net.parents.items()}}
                   for net in (build(GAS, order) for order in ORDERS)],
        "acting": {"before": query(GAS, "fuga"), "see": query(GAS, "fuga", {"alarma": T}),
                   "force": query(force(GAS, "alarma", T), "fuga")},
        "fridge": {x: list(ps) for x, ps in FRIDGE.parents.items()},
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
