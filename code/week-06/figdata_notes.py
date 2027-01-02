"""Datos de las figuras que amplían el capítulo: figures/week-06/data/notes.json."""

import json
import math

from bandits import CHANCES
from blunders import losing
from bounds import ALPHA, EXAMPLE, interval
from connect4 import show
from figdata import OUT
from regret import MARKS, curve, pulls
from repeat import TWENTY
from rollouts import BUDGETS, CORNER, GAME, compare, random_score, true_value
from rounds import descent
from tournament import margin
from trace import SEED, steps
from trap import STATE, watch

if __name__ == "__main__":
    run = steps(10, SEED)
    corner = {a: [float(random_score(GAME.result(CORNER, a))), true_value(GAME.result(CORNER, a))] for a in GAME.actions(CORNER)}
    data = {
        "rounds": [run[i] | {"scores": descent(run, i)} for i in range(6, 10)], "after6": run[5]["tree"],
        "pulls": pulls(10), "chances": CHANCES,
        "regret": {"marks": MARKS, "la mejor hasta ahora": curve(0), "c = 0,5": curve(0.5), "c = 1,41": curve(math.sqrt(2)),
                   "por turnos": [m * sum(max(CHANCES) - p for p in CHANCES) / 3 for m in MARKS]},
        "corner": corner, "budgets": BUDGETS, "compare": compare(),
        "bounds": {"values": EXAMPLE, "alpha": ALPHA, "intervals": [interval(EXAMPLE[:k], 4) for k in range(4)]},
        "trap": {"board": show(STATE).split("\n")[:6], "losing": sorted(losing(STATE)), "watch": watch(4)},
        "twenty": [[sum(points) / len(points), margin(points)] for points in TWENTY],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "notes.json").write_text(json.dumps(data, ensure_ascii=False))
