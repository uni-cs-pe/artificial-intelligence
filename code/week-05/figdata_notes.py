"""Datos de las figuras que amplían el capítulo: figures/week-05/data/notes.json."""

import json
import math

from clock import costs
from connect4 import play
from decisions import table
from delay import LOST, by_column, last_line
from figdata import OUT
from games import MAX, MIN
from transpositions import layers
from trees import ordered, random_tree
from windows import THREE, certificate, trace


def steps() -> list:
    """Cada aviso de alfa-beta en el árbol de tres niveles, sin infinitos, que JSON no tiene."""
    out = []
    plain = lambda x: None if x is not None and math.isinf(x) else x
    trace(THREE, lambda what, name, value, a, b: out.append([what, name, value, plain(a), plain(b)]))
    return out


if __name__ == "__main__":
    import numpy as np

    tree = ordered(random_tree(np.random.default_rng(0), 2, 4), True)[1]
    data = {
        "three": THREE, "steps": steps(),
        "certificates": {"max": certificate(tree, MAX), "min": certificate(tree, MIN)},
        "lost": LOST, "line": last_line(play(LOST)),
        "values": {d: by_column(play(LOST), d) for d in (4, 5, 6)},
        "costs": costs(), "decisions": table(), "layers": layers(8),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "notes.json").write_text(json.dumps(data, ensure_ascii=False))
