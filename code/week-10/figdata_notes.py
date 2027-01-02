"""Escribe figures/week-10/data/notes.json: los datos de las figuras que amplían el capítulo."""

import json
from pathlib import Path

import numpy as np

from diamond import MATCH, PHI, PSI, traffic_and_on_time, trace
from diamond import SEED as MATCH_SEED
from draws import SEED as WORLD_SEED
from draws import one_world
from factors import multiply, sum_out
from gas import GAS
from guided import useful
from joined import ACCESS, CENTER_FIRST, ENDS_FIRST, SEEN, STREETS, follow
from landslide import by_steps, by_worlds
from network import query
from route import SEED, case
from segments import beliefs
from sharing import LOOSE, STUCK, TIED, START, passes, share

OUT = Path(__file__).parents[2] / "figures" / "week-10" / "data" / "notes.json"


def table(f) -> dict:
    return {"names": f.names, "rows": [[list(r), p] for r, p in f.rows.items()]}


def main() -> None:
    joined = multiply(PHI, PSI)
    blocked, reports = case(SEED)
    each, upto = beliefs(reports)
    masses, mass = [START], START
    for _ in range(3):
        for axis in (0, 1):
            mass = share(mass, LOOSE, axis)
            masses.append(mass)
    # Dos variables están unidas si aparecen juntas en alguna tabla, con la evidencia puesta.
    scopes = [[v for v in (*ps, x) if v not in SEEN] for x, ps in ACCESS.parents.items()]
    data = {
        "chain": {"worlds": [[list(v), q, p] for v, q, p in by_worlds()], "steps": by_steps()},
        "tables": {k: table(f) for k, f in (("phi", PHI), ("psi", PSI), ("product", joined), ("sum", sum_out(joined, "y")))},
        "match": {k: table(f) for k, f in trace(["trafico", "lleno"]).items()},
        "joined": {"streets": STREETS, "pairs": sorted({tuple(sorted((a, b))) for s in scopes for a in s for b in s if a != b}),
                   "orders": [[[v, list(names)] for v, names in follow(o)[1].steps] for o in (ENDS_FIRST, CENTER_FIRST)]},
        "world": [[x, p, u, v] for x, p, u, v in one_world(GAS, np.random.default_rng(WORLD_SEED))],
        "weighted": {"rows": traffic_and_on_time(MATCH_SEED, 8), "exact": query(MATCH, "partido", {"trafico": True, "tarde": False})},
        "useful": [useful(reports[:k]) for k in range(len(reports) + 1)],
        "segments": {"reports": reports, "blocked": blocked, "each": each, "upto": upto},
        "sharing": {"target": LOOSE.tolist(), "masses": [m.tolist() for m in masses]},
        "passes": [[float(m[0].sum()) for m in passes(p, 200)] for p in (LOOSE, TIED, STUCK)],
    }
    OUT.write_text(json.dumps(data, separators=(",", ":"), default=bool), encoding="utf-8")


if __name__ == "__main__":
    main()
