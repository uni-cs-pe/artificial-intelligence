"""Escribe figures/week-11/data/notes.json: los datos de las figuras que amplían el capítulo."""

import json
from pathlib import Path

import numpy as np

from backward import futures, long_run
from corridor import SEED, STEPS, corridor
from flow import hours
from frozen import FROZEN, STATES, readings
from histories import histories
from hmm import filter_beliefs, simulate, smooth, viterbi
from pump import LOW, PUMP, SEEN
from river import RIVER, SEEN as COLORS, stages
from stuck import full_model
from weights import useful, useful_one_step

OUT = Path(__file__).parents[2] / "figures" / "week-11" / "data" / "notes.json"


def trellis() -> dict:
    """Viterbi en el río: los mejores números, de dónde vienen y el mejor camino tras cada señal."""
    best, back = [RIVER.start * RIVER.sense[:, COLORS[0]]], []
    for e in COLORS[1:]:
        options = best[-1][:, None] * RIVER.move
        back.append(options.argmax(axis=0).tolist())
        best.append(options.max(axis=0) * RIVER.sense[:, e])
    return {"best": [b.tolist() for b in best], "back": back,
            "paths": [viterbi(RIVER, COLORS[:t])[0] for t in range(1, len(COLORS) + 1)]}


def main() -> None:
    frozen, hmm = readings(), corridor()
    _, doors = simulate(hmm, STEPS, np.random.default_rng(SEED))
    states, seen, now, after = long_run()
    data = {
        "flow": [h.tolist() for h in hours([100, 0], 30)],
        "histories": [[list(path), p] for path, p in histories()],
        "river": [{k: np.asarray(v).tolist() for k, v in r.items()} for r in stages(RIVER, COLORS)],
        "trellis": trellis(),
        "frozen": {"states": STATES, "seen": frozen, "moving": filter_beliefs(PUMP, frozen)[0][:, 1].tolist(),
                   "frozen": filter_beliefs(FROZEN, frozen)[0][:, 1].tolist()},
        "backward": {"f": filter_beliefs(PUMP, SEEN)[0].tolist(), "b": futures(PUMP, SEEN).tolist(), "s": smooth(PUMP, SEEN).tolist()},
        "long": {"states": states, "seen": seen, "now": now.tolist(), "after": after.tolist()},
        "lows": {"two": filter_beliefs(PUMP, [LOW] * 30)[0][:, 1].tolist(),
                 "four": filter_beliefs(full_model(), [LOW] * 30)[0][:, 2:].sum(axis=1).tolist()},
        "useful": {"never": [useful(hmm, doors[:t]) for t in range(1, STEPS + 1)], "always": useful_one_step(hmm, doors)},
    }
    OUT.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
