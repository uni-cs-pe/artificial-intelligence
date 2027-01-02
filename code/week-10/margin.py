"""El margen de likelihood weighting: el tamaño efectivo no ve la consulta; los pesos con sus valores, sí."""

import itertools

import numpy as np

from gas import GAS, SEEN
from network import Assignment, Network, query

T, F = True, False
# Una falla rara y un aviso que suena a menudo sin ella. Números inventados.
RARE = Network({"falla": (), "aviso": ("falla",)}, {"falla": {(): 0.002}, "aviso": {(T,): 0.9, (F,): 0.05}})
CASES = (("fuga", GAS, SEEN), ("replica", GAS, SEEN), ("falla", RARE, {"aviso": T}))


def many_weighted(net: Network, evidence: Assignment, n: int, rng: np.random.Generator) -> tuple[dict, np.ndarray]:
    """Lo mismo que n llamadas a weighted_sample, con arreglos: (valores por variable, pesos)."""
    values: dict[str, np.ndarray] = {}
    weights = np.ones(n)
    for x in net.names:
        p = np.empty(n)
        for row in itertools.product([T, F], repeat=len(net.parents[x])):
            here = np.ones(n, dtype=bool)
            for u, v in zip(net.parents[x], row):
                here &= values[u] == v
            p[here] = net.cpt[x][row]
        if x in evidence:
            values[x] = np.full(n, evidence[x])
            weights *= p if evidence[x] else 1 - p
        else:
            values[x] = rng.random(n) < p
    return values, weights


def estimate(hit: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
    """(estimación, error estándar) de un promedio con pesos."""
    p = float((weights * hit).sum() / weights.sum())
    return p, float(np.sqrt((weights**2 * (hit - p) ** 2).sum()) / weights.sum())


def effective_size(weights: np.ndarray) -> float:
    return float(weights.sum() ** 2 / (weights**2).sum())


def compare(x: str, net: Network, evidence: Assignment, n: int = 10_000, seeds: int = 500) -> dict:
    """El error medido con muchas semillas contra los dos márgenes, promediados."""
    exact = query(net, x, evidence)
    wrong, by_size, by_weights, sizes = [], [], [], []
    for seed in range(seeds):
        values, w = many_weighted(net, evidence, n, np.random.default_rng(seed))
        p, error = estimate(values[x], w)
        wrong.append(p - exact)
        sizes.append(effective_size(w))
        by_size.append(np.sqrt(p * (1 - p) / sizes[-1]))
        by_weights.append(error)
    return {"exact": exact, "effective": float(np.mean(sizes)), "measured": float(np.sqrt(np.mean(np.square(wrong)))),
            "by_size": float(np.mean(by_size)), "by_weights": float(np.mean(by_weights))}


def main() -> None:
    print("10,000 muestras, 500 semillas")
    print("consulta   exacto   N efectivo   error medido   según N efectivo   según los pesos")
    for x, net, evidence in CASES:
        r = compare(x, net, evidence)
        print(f"{x:8} {r['exact']:8.4f} {r['effective']:12.0f} {r['measured']:14.4f} {r['by_size']:18.4f} {r['by_weights']:17.4f}")


if __name__ == "__main__":
    main()
