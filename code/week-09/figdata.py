"""Escribe los datos de las figuras de la semana en figures/week-09/data/."""

import json
from pathlib import Path

from gas import GAS
from mundo import load_pisco
from network import query
from reports import QUAKES, calibration, pairs, prior_from_simulations
from sensor import FALSE_ALARM, HIT, PRIOR, posterior
from structures import CASES

OUT = Path(__file__).parents[2] / "figures" / "week-09" / "data"
T = True


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    before = load_pisco()
    streets = pairs(before)
    prior = prior_from_simulations(before, streets, range(QUAKES))
    fresh = range(1000, 1000 + QUAKES)
    data = {
        "sensor": {"prior": PRIOR, "hit": HIT, "false": FALSE_ALARM, "posterior": posterior(PRIOR, HIT, FALSE_ALARM)},
        "cpt": {x: [[list(row), p] for row, p in rows.items()] for x, rows in GAS.cpt.items()},
        "structures": [[query(net, x), query(net, x, {y: T}), query(net, x, {z: T}), query(net, x, {z: T, y: T})]
                       for _, net, x, y, z in CASES],
        "belief": [[label, query(GAS, "fuga", e)] for label, e in (
            ("", {}), ("alarma", {"alarma": T}), ("replica", {"alarma": T, "replica": T}),
            ("llamada", {"alarma": T, "replica": T, "llamada": T}))],
        "reports": {"independent": calibration(before, streets, prior, fresh, False),
                    "copied": calibration(before, streets, prior, fresh, True)},
    }
    (OUT / "week.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
