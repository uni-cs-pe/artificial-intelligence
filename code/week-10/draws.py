"""Un mundo sorteado paso a paso, y un nodo sin azar que convierte los pesos en un rechazo."""

import numpy as np

from factors import variable_elimination
from gas import GAS
from network import Network, probability
from route import BLOCKED, HARD_HIT, in_order, route_network
from sampling import likelihood_weighting

SEED = 195


def one_world(net: Network, rng: np.random.Generator) -> list[tuple[str, float, float, bool]]:
    """(variable, probabilidad de sí, número al azar, valor) en el orden de la red."""
    world, out = {}, []
    for x in net.names:
        p, u = net.cpt[x][tuple(world[v] for v in net.parents[x])], float(rng.random())
        world[x] = u < p
        out.append((x, p, u, world[x]))
    return out


def main() -> None:
    steps = one_world(GAS, np.random.default_rng(SEED))
    for x, p, u, value in steps:
        print(f"{x:8} P(si) = {p:.2f}   al azar {u:.3f}   -> {'si' if value else 'no'}")
    print(f"Probabilidad de este mundo: {probability(GAS, {x: v for x, _, _, v in steps}):.6f}")
    n = 18
    net, goal = route_network(n), {f"a{n}": True}
    opened = {hit: (1 - b) ** n for hit, b in BLOCKED.items()}
    p = HARD_HIT * opened[True] / (HARD_HIT * opened[True] + (1 - HARD_HIT) * opened[False])
    _, effective = likelihood_weighting(net, "golpeado", goal, 10_000, np.random.default_rng(0))
    unread = [f"r{i}" for i in range(1, n + 1)]
    exact = variable_elimination(net, f"a{n}", {}, unread + in_order(n))
    print(f"\nEvidencia: la ruta está abierta. P(evidencia) = {exact:.4f}, P(golpeado | abierta) = {p:.5f}")
    print(f"Likelihood weighting, 10,000 muestras: equivalen a {effective:.0f}; las demás pesan 0")


if __name__ == "__main__":
    main()
