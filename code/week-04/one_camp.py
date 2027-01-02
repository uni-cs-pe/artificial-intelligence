"""Un solo campamento en Pisco: se pueden evaluar las 2236 esquinas y ver el paisaje completo."""

from collections import Counter

import numpy as np

from camps import Camps
from mundo import load_pisco


def basins(problem: Camps) -> tuple[np.ndarray, list[int]]:
    """El costo de cada esquina y en cuál termina el descenso que sale de ella."""
    costs = problem.meters.mean(axis=1)
    step = [min([a, *problem.around[a]], key=lambda n: costs[n]) for a in range(len(costs))]
    ends = []
    for a in range(len(costs)):
        while step[a] != a:
            a = step[a]
        ends.append(a)
    return costs, ends


def main() -> None:
    costs, ends = basins(Camps(load_pisco()))
    sizes, best = Counter(ends), int(costs.argmin())
    print(f"{len(costs)} esquinas, {len(sizes)} mínimos locales")
    print(f"El global: {costs[best]:.1f} m. Llegan a él {sizes[best]} esquinas, {100 * sizes[best] / len(costs):.0f} %")
    print("Los siguientes por tamaño de cuenca:")
    for node, size in sizes.most_common(5)[1:]:
        print(f"  {size:3} esquinas terminan en {costs[node]:.1f} m")


if __name__ == "__main__":
    main()
