"""Bayes con tres hipótesis, y la misma regla escrita con odds."""

from sensor import FALSE_ALARM, HIT, PRIOR, posterior

CAUSES = ("la casa", "la cuadra", "la ciudad")
PRIORS = (0.6, 0.3, 0.1)
# P(pista | cada causa)
CLUES = {"el vecino tampoco tiene luz": (0.05, 0.9, 1.0), "el celular no tiene señal": (0.02, 0.05, 0.5)}


def update(belief, likelihood):
    """Los productos y, aparte, los productos divididos entre su suma."""
    products = [b * q for b, q in zip(belief, likelihood)]
    return products, [x / sum(products) for x in products]


def follow(belief):
    """Las pistas de a una: (pista, productos, creencia)."""
    steps = []
    for clue, likelihood in CLUES.items():
        products, belief = update(belief, likelihood)
        steps.append((clue, products, belief))
    return steps


def odds(p: float) -> float:
    return p / (1 - p)


def from_odds(o: float) -> float:
    return o / (1 + o)


def alarms_needed(prior: float, target: float = 0.9) -> int:
    """Cuántos sensores tienen que sonar para llegar a `target`, si son independientes dada la fuga."""
    o, n = odds(prior), 0
    while from_odds(o) < target:
        o, n = o * HIT / FALSE_ALARM, n + 1
    return n


def main() -> None:
    line = "  ".join(f"{c} {p:.3f}" for c, p in zip(CAUSES, PRIORS))
    print(f"{'al inicio':30} {line}")
    for clue, _, belief in follow(PRIORS):
        print(f"{clue:30} " + "  ".join(f"{c} {p:.3f}" for c, p in zip(CAUSES, belief)))
    print("\nSi alguien puso 0 en la ciudad y 0.667 y 0.333 en las otras")
    for clue, _, belief in follow((2 / 3, 1 / 3, 0.0)):
        print(f"{clue:30} " + "  ".join(f"{c} {p:.3f}" for c, p in zip(CAUSES, belief)))
    print("\nAlarmas necesarias para llegar a 0.9")
    for prior in (0.001, PRIOR, 0.3):
        print(f"   a priori {prior:5.3f}: {alarms_needed(prior)}")
    assert abs(from_odds(odds(PRIOR) * 9) - posterior(PRIOR, HIT, FALSE_ALARM)) < 1e-12


if __name__ == "__main__":
    main()
