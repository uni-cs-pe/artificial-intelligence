"""La regla de Bayes con un sensor de gas que a veces se equivoca."""

import numpy as np

PRIOR = 0.02         # P(fuga)
HIT = 0.90           # P(suena | fuga)
FALSE_ALARM = 0.10   # P(suena | no fuga)


def posterior(prior: float, if_true: float, if_false: float) -> float:
    """P(h | e) con P(h), P(e | h) y P(e | no h)."""
    a, b = prior * if_true, (1 - prior) * if_false
    return a / (a + b)


def simulate(houses: int, seed: int) -> tuple[int, int]:
    """(cuántos sensores suenan, en cuántas de esas casas hay fuga)."""
    rng = np.random.default_rng(seed)
    leak = rng.random(houses) < PRIOR
    rings = rng.random(houses) < np.where(leak, HIT, FALSE_ALARM)
    return int(rings.sum()), int((rings & leak).sum())


def main() -> None:
    once = posterior(PRIOR, HIT, FALSE_ALARM)
    print(f"P(fuga | suena) = {once:.3f}")
    rings, leaks = simulate(200_000, seed=0)
    print(f"Simulando 200,000 casas: suenan {rings:,}, con fuga {leaks:,} ({leaks / rings:.3f})")
    print(f"Si no suena:      {posterior(PRIOR, 1 - HIT, 1 - FALSE_ALARM):.4f}")
    print(f"Si suenan dos independientes: {posterior(once, HIT, FALSE_ALARM):.3f}")
    print("\nEl mismo sensor con otra probabilidad a priori")
    for prior in (0.001, 0.02, 0.1, 0.3, 0.5):
        print(f"   {prior:5.3f} -> {posterior(prior, HIT, FALSE_ALARM):.3f}")


if __name__ == "__main__":
    main()
