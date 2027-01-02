"""Datos de las figuras que amplían el capítulo: figures/week-04/data/depth.json."""

import json

from blocks import GROUPS, WIDTH
from camps import Camps
from cooling import cool, geometric, logarithmic
from figdata import OUT
from generation import generation
from local import run
from mundo import load_pisco
from one_camp import basins
from queens import BUDGET, METHODS, Queens
from repair import steps
from ridge import BOTH, ONE, SIZE, cost, descent, ends
from stuck import SEED, walk

MARKS = sorted({round(10 ** (i / 8)) for i in range(8, 41)})
SEEDS = 60


def board() -> list[dict]:
    """El tablero de cada paso, con el costo de mover cada reina a cada fila."""
    out = []
    for state, value, around in walk(Queens(8), SEED, 100):
        table = [[around.get(state[:c] + (r,) + state[c + 1:], value) for c in range(8)] for r in range(8)]
        out.append({"rows": state, "cost": value, "table": table})
    return out


def cooled(total: int) -> list:
    """El reparto al recorrer cada centésimo del enfriamiento."""
    marks = {max(1, round(total * i / 60)): i for i in range(61)}
    _, seen = cool(total, geometric(total), set(marks))
    return [[k / total, [round(float(x), 4) for x in p]] for k, p in seen]


def solved_by() -> dict[str, list[float]]:
    """Fracción de semillas que ya resolvió 12 reinas según las evaluaciones gastadas."""
    grid, out = list(range(0, BUDGET + 1, 200)), {"x": list(range(0, BUDGET + 1, 200))}
    for name in ("Descenso con reinicios", "  y pasos a los lados", "Recocido simulado"):
        method, options = METHODS[name]
        used = [m.used for m in (run(method, Queens(12), BUDGET, s, goal=0, **options) for s in range(SEEDS)) if m.best_cost == 0]
        out[name.strip()] = [sum(u <= x for u in used) / SEEDS for x in grid]
    return out


def family() -> dict:
    people, children = generation()
    price = Queens(6).cost
    return {"people": [[p, price(p)] for p in people],
            "children": [{**c, "costs": [price(c[k]) for k in ("a", "b", "crossed", "child")]} for c in children]}


def main() -> None:
    costs, final = basins(Camps(load_pisco()))
    data = {
        "board": board(),
        "ridge": {"cost": [[cost(a, b) for b in range(SIZE)] for a in range(SIZE)],
                  "one": [[list(ends(ONE)[a, b]) for b in range(SIZE)] for a in range(SIZE)],
                  "path_one": descent((3, 0), ONE), "path_both": descent((3, 0), BOTH)},
        "camp": {"ends": final, "best": int(costs.argmin())},
        "repair": steps(),
        "family": family(),
        "cooling": {"fast": cooled(30), "slow": cooled(3000)},
        "logarithm": {"x": MARKS, **{str(c): [round(float(p[10]), 4) for _, p in cool(MARKS[-1], logarithmic(c), MARKS)[1]]
                                     for c in (1, 2, 3, 4)}},
        "solved": solved_by(),
    }
    (OUT / "depth.json").write_text(json.dumps(data, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
