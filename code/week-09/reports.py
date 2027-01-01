"""Reportes de calles bloqueadas en Pisco: combinar evidencia y comprobar si acierta.

El sismo y los reportes son simulados.
"""

import numpy as np

from mundo import City, load_pisco, shake
from sensor import posterior

SEED = 56
QUAKES = 30
REPORTS = 3
HIT = 0.80          # P(dice bloqueada | bloqueada)
FALSE_ALARM = 0.15  # P(dice bloqueada | abierta)


def pairs(city: City) -> list[tuple[int, int]]:
    return sorted({(min(a, b), max(a, b)) for a, row in enumerate(city.streets) for b in row})


def blocked_flags(before: City, streets: list[tuple[int, int]], seed: int) -> np.ndarray:
    after = shake(before, seed)
    return np.array([s in after.blocked for s in streets])


def prior_from_simulations(before: City, streets, seeds) -> float:
    return float(np.mean([blocked_flags(before, streets, s).mean() for s in seeds]))


def send(blocked: np.ndarray, rng: np.random.Generator, copied: bool = False) -> np.ndarray:
    """Cuántos de los REPORTS reportes de cada calle dicen "bloqueada".

    Con copied=True solo hay un testigo, y los demás repiten lo que dijo.
    """
    chance = np.where(blocked, HIT, FALSE_ALARM)
    if copied:
        return REPORTS * (rng.random(len(blocked)) < chance)
    return (rng.random((REPORTS, len(blocked))) < chance).sum(axis=0)


def belief(prior: float, says_blocked: int) -> float:
    """P(bloqueada | reportes), si los reportes son independientes dado el estado de la calle."""
    p = prior
    for i in range(REPORTS):
        p = posterior(p, HIT, FALSE_ALARM) if i < says_blocked else posterior(p, 1 - HIT, 1 - FALSE_ALARM)
    return p


def calibration(before: City, streets, prior: float, seeds, copied: bool) -> list[tuple[int, float, int, float]]:
    """Por cada número de reportes de bloqueo: lo que dice Bayes, cuántas calles y qué fracción lo estaba."""
    blocked, counts = [], []
    for seed in seeds:
        flags = blocked_flags(before, streets, seed)
        blocked.append(flags)
        counts.append(send(flags, np.random.default_rng(seed), copied))
    flags, says = np.concatenate(blocked), np.concatenate(counts)
    return [(k, belief(prior, k), int((says == k).sum()), float(flags[says == k].mean()))
            for k in range(REPORTS + 1) if (says == k).any()]


def show(title: str, rows) -> None:
    print(title)
    print(f"   {'dicen bloqueada':>15} {'según Bayes':>12} {'calles':>8} {'de verdad':>10}")
    for k, p, n, real in rows:
        print(f"   {k:8} de {REPORTS:3} {p:12.3f} {n:8,} {real:10.3f}")


def main() -> None:
    before = load_pisco()
    streets = pairs(before)
    prior = prior_from_simulations(before, streets, range(QUAKES))
    print(f"Calles: {len(streets):,}. P(bloqueada) en {QUAKES} sismos simulados: {prior:.3f}")
    fresh = range(1000, 1000 + QUAKES)
    show("\nUn solo sismo, semilla 56", calibration(before, streets, prior, [SEED], False))
    show("\nOtros 30 sismos, reportes independientes", calibration(before, streets, prior, fresh, False))
    show("\nLos mismos 30, con un solo testigo repetido", calibration(before, streets, prior, fresh, True))


if __name__ == "__main__":
    main()
