"""Escribe los datos de las figuras de la semana en figures/week-16/data/."""

import json
from pathlib import Path

import numpy as np

from label import experiment
from rates import by_group
from tradeoff import calibrated

OUT = Path(__file__).parents[2] / "figures" / "week-16" / "data"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(16)
    groups = {"A": calibrated(50000, 2, 3, rng), "B": calibrated(50000, 1, 4, rng)}
    thresholds = np.round(np.arange(0.1, 0.71, 0.05), 2).tolist()
    curves = {}
    for g, (s, y) in groups.items():
        rates = [by_group(s >= t, y, np.full(len(s), g))[g] for t in thresholds]
        curves[g] = {"fnr": [r.fnr for r in rates], "fpr": [r.fpr for r in rates], "precision": [r.precision for r in rates]}
    data = {"thresholds": thresholds, "curves": curves,
            "gap": {name: {z: r.fnr for z, r in t.items()} for name, t in experiment().items()}}
    (OUT / "impact.json").write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
