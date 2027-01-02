"""Cuánto empeora un cambio al azar en los campamentos, y qué fracción se acepta con cada temperatura."""

import numpy as np

from camps import BUDGET, METHODS, Camps
from local import anneal, run
from mundo import load_pisco

SAMPLES, SEED = 500, 1


def worse(problem, rng, state=None) -> np.ndarray:
    """Los empeoramientos entre SAMPLES cambios al azar, desde `state` o desde una solución al azar cada vez."""
    out = []
    for _ in range(SAMPLES):
        s = problem.random(rng) if state is None else state
        out.append(problem.cost(problem.random_neighbor(s, rng)) - problem.cost(s))
    return np.array([d for d in out if d > 0])


def main() -> None:
    problem = Camps(load_pisco())
    good = run(anneal, problem, BUDGET, SEED, **METHODS["Recocido, de 50 a 0.5"][1])
    print(f"{'':35} {'empeora, mediana':>17}   se acepta con T = 50     T = 5   T = 0.5")
    for name, state in (("desde soluciones al azar", None), (f"desde una buena, de {good.best_cost:.1f} m", good.best)):
        d = worse(problem, np.random.default_rng(SEED), state)
        print(f"{name:35} {np.median(d):15.1f} m {np.exp(-d / 50).mean():24.0%} {np.exp(-d / 5).mean():9.0%} {np.exp(-d / 0.5).mean():9.0%}")


if __name__ == "__main__":
    main()
