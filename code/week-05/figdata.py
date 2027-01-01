"""Escribe los datos de las figuras de la semana 5."""

import json
from pathlib import Path

from connect4 import play
from growth import measure
from horizon import MOVES, losing_line

OUT = Path("/work/figures/week-05/data")

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "nodos.json").write_text(json.dumps(measure(), ensure_ascii=False))
    line = losing_line(play(MOVES))
    (OUT / "horizonte.json").write_text(json.dumps({"moves": MOVES, "line": line}))
