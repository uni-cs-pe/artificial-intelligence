"""Sortear mirando la evidencia: cada tramo de la ruta se sortea sabiendo lo que dice su reporte."""

import numpy as np

from margin import effective_size, estimate, many_weighted
from route import BLOCKED, HARD_HIT, SAYS, SEED, by_formula, case, route_network


def says(r: bool, blocked: bool) -> float:
    return SAYS[blocked] if r else 1 - SAYS[blocked]


def report(r: bool, hit: bool) -> float:
    """P(este reporte | sector golpeado o no), sumando los dos estados del tramo."""
    return BLOCKED[hit] * says(r, True) + (1 - BLOCKED[hit]) * says(r, False)


def guided(reports: list[bool], n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """(ruta abierta, peso) de n muestras."""
    hit = rng.random(n) < HARD_HIT
    opened, weights = np.ones(n, dtype=bool), np.ones(n)
    for r in reports:
        p = {h: BLOCKED[h] * says(r, True) / report(r, h) for h in (True, False)}   # Bayes, en un solo tramo
        opened &= rng.random(n) >= np.where(hit, p[True], p[False])
        weights *= np.where(hit, report(r, True), report(r, False))
    return opened, weights


def useful(reports: list[bool]) -> tuple[float, float, float]:
    """De cada muestra, cuánto se aprovecha en promedio: por rechazo, likelihood weighting y guiado. Exacto."""
    first, lw, own = 0.0, 0.0, 0.0
    for hit, p in ((True, HARD_HIT), (False, 1 - HARD_HIT)):
        each = [report(r, hit) for r in reports]
        first += p * np.prod(each)                          # promedio del peso: P(reportes)
        own += p * np.prod(np.square(each))                 # promedio del peso al cuadrado
        lw += p * np.prod([BLOCKED[hit] * says(r, True) ** 2 + (1 - BLOCKED[hit]) * says(r, False) ** 2 for r in reports])
    return float(first), float(first**2 / lw), float(first**2 / own)


def main() -> None:
    _, reports = case(SEED)
    exact, _ = by_formula(reports)
    print(f"Exacto: {exact:.4f}")
    for n in (1_000, 10_000):
        opened, w = guided(reports, n, np.random.default_rng(0))
        p, error = estimate(opened, w)
        print(f"Guiado, {n:6,} muestras: {p:.4f}   error estándar {error:.4f}   equivalen a {effective_size(w):,.0f}")
    evidence = {f"r{i}": r for i, r in enumerate(reports, 1)}
    sizes = [effective_size(many_weighted(route_network(18), evidence, 10_000, np.random.default_rng(seed))[1]) for seed in range(200)]
    print(f"Sin guiar, 200 corridas de 10,000: la mitad dice equivaler a más de {np.median(sizes):.0f}")
    print("\nDe 10,000 muestras, cuántas sirven")
    print("reportes    rechazo   likelihood weighting    guiado")
    for k in (1, 3, 6, 12, 18):
        a, b, c = (10_000 * v for v in useful(reports[:k]))
        print(f"{k:8} {a:10,.1f} {b:22,.0f} {c:9,.0f}")


if __name__ == "__main__":
    main()
