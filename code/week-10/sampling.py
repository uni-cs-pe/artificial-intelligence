"""Inferencia por muestreo: por rechazo y likelihood weighting."""

import numpy as np

from factors import variable_elimination
from gas import GAS, SEEN
from network import Assignment, Network


def sample(net: Network, rng: np.random.Generator) -> Assignment:
    """Un mundo al azar: cada variable después de sus padres, con su tabla."""
    world: Assignment = {}
    for x in net.names:
        row = tuple(world[u] for u in net.parents[x])
        world[x] = bool(rng.random() < net.cpt[x][row])
    return world


def rejection_sampling(net: Network, x: str, evidence: Assignment, n: int,
                       rng: np.random.Generator) -> tuple[float, int]:
    """(estimación, muestras que quedaron). NaN si no quedó ninguna."""
    kept = hits = 0
    for _ in range(n):
        world = sample(net, rng)
        if all(world[v] == value for v, value in evidence.items()):
            kept += 1
            hits += world[x]
    return (hits / kept if kept else float("nan")), kept


def weighted_sample(net: Network, evidence: Assignment, rng: np.random.Generator) -> tuple[Assignment, float]:
    """La evidencia no se sortea: se fija, y el peso dice qué tan bien la explican sus padres."""
    world, weight = {}, 1.0
    for x in net.names:
        if x in evidence:
            world[x] = evidence[x]
            weight *= net.given_parents(x, world)
        else:
            row = tuple(world[u] for u in net.parents[x])
            world[x] = bool(rng.random() < net.cpt[x][row])
    return world, weight


def likelihood_weighting(net: Network, x: str, evidence: Assignment, n: int,
                         rng: np.random.Generator) -> tuple[float, float]:
    """(estimación, tamaño efectivo de la muestra). NaN si todos los pesos son 0."""
    total = {True: 0.0, False: 0.0}
    squares = 0.0
    for _ in range(n):
        world, weight = weighted_sample(net, evidence, rng)
        total[world[x]] += weight
        squares += weight * weight
    z = total[True] + total[False]
    return (total[True] / z, z * z / squares) if z else (float("nan"), 0.0)


def main() -> None:
    exact = variable_elimination(GAS, "fuga", SEEN)
    print(f"Exacto: {exact:.4f}")
    rng = np.random.default_rng(0)
    print("Cinco muestras con peso (alarma y llamada fijas):")
    for _ in range(5):
        world, weight = weighted_sample(GAS, SEEN, rng)
        print("  ", " ".join(f"{x}={'si' if world[x] else 'no'}" for x in ("replica", "rotura", "fuga")), f" peso {weight:.4f}")
    n = 10_000
    p, kept = rejection_sampling(GAS, "fuga", SEEN, n, np.random.default_rng(1))
    print(f"Rechazo, {n:,} muestras:              {p:.4f}   quedan {kept}")
    p, effective = likelihood_weighting(GAS, "fuga", SEEN, n, np.random.default_rng(1))
    print(f"Likelihood weighting, {n:,} muestras: {p:.4f}   equivalen a {effective:.0f}")


if __name__ == "__main__":
    main()
