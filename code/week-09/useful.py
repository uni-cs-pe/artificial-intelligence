"""Estar calibrado no alcanza: responder siempre el promedio también lo está."""

import numpy as np

from mundo import load_pisco
from reports import QUAKES, belief, blocked_flags, pairs, prior_from_simulations, send


def main() -> None:
    before = load_pisco()
    streets = pairs(before)
    prior = prior_from_simulations(before, streets, range(QUAKES))
    flags, says = [], []
    for seed in range(1000, 1000 + QUAKES):
        flags.append(blocked_flags(before, streets, seed))
        says.append(send(flags[-1], np.random.default_rng(seed)))
    flags, says = np.concatenate(flags), np.concatenate(says)
    print(f"Siempre {prior:.3f}: en {len(flags):,} calles, estaban bloqueadas de verdad {flags.mean():.3f}")
    b = np.array([belief(prior, k) for k in range(4)])[says]
    for name, sure in (("siempre el promedio", np.zeros(len(flags), bool)), ("con los reportes", (b < 0.1) | (b > 0.9))):
        print(f"{name:20} calles con una respuesta menor que 0.1 o mayor que 0.9: {sure.mean():.1%}")


if __name__ == "__main__":
    main()
