"""Escribe los datos de las figuras de la semana 11."""

import json
from pathlib import Path

import numpy as np

from corridor import DOORS, SEED, STEPS, compare, corridor
from hmm import filter_beliefs, simulate, smooth, viterbi
from pump import PUMP, SEEN

OUT = Path("../../figures/week-11/data")


def trellis() -> dict:
    """La mejor probabilidad de llegar a cada estado de la bomba y desde dónde."""
    best = [(PUMP.start * PUMP.sense[:, SEEN[0]]).tolist()]
    back = []
    for e in SEEN[1:]:
        options = np.array(best[-1])[:, None] * PUMP.move
        back.append(options.argmax(axis=0).tolist())
        best.append((options.max(axis=0) * PUMP.sense[:, e]).tolist())
    return {"best": best, "back": back, "path": viterbi(PUMP, SEEN)[0], "seen": SEEN,
            "filtered": filter_beliefs(PUMP, SEEN)[0][:, 1].tolist(), "smoothed": smooth(PUMP, SEEN)[:, 1].tolist()}


def main() -> None:
    hmm = corridor()
    states, seen = simulate(hmm, STEPS, np.random.default_rng(SEED))
    beliefs, _ = filter_beliefs(hmm, seen)
    before = [hmm.start.tolist(), *(b @ hmm.move for b in beliefs[:-1])]
    data = {
        "pump": trellis(),
        "corridor": {"doors": DOORS, "states": states, "seen": seen,
                     "before": np.round(before, 5).tolist(), "after": np.round(beliefs, 5).tolist()},
        "hits": {name: h.tolist() for name, (h, _) in compare(hmm).items()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "week.json").write_text(json.dumps(data))
    print("datos en", OUT / "week.json")


if __name__ == "__main__":
    main()
