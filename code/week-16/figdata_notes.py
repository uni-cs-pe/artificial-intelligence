"""Datos de las figuras que amplían el capítulo: figures/week-16/data/notes.json."""

import json

import numpy as np

from explain import PEOPLE, parts, trained
from feedback import RULES, expected
from figdata import OUT
from privacy import LISTS, group_sizes, population
from report import CELLS
from small import CASES, districts


def main() -> None:
    rng = np.random.default_rng(16)
    w, cut = trained()
    d = population(20000, np.random.default_rng(16))
    picked = np.random.default_rng(16).permutation(800)[:100]
    data = {
        "feedback": {name: [[round(v, 4) for v in row] for row in expected(rule, (0.3, 0.3), 13)] for name, rule in RULES.items()},
        "districts": {n: sorted(districts(n, rng).tolist()) for n in CASES if n != 20},
        "sample": {"picked": picked.tolist(), "found": picked[:10].tolist()},
        "unique": [[", ".join(c), float(np.mean(group_sizes(d, c) == 1)), float(np.mean(group_sizes(d, c) < 5))] for c in LISTS],
        "explain": {"cut": cut, "people": {name: parts(w, *v) for name, v in PEOPLE.items()}},
        "cells": [[a, b, f, n] for (a, b), (f, n) in CELLS.items()],
    }
    (OUT / "notes.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
