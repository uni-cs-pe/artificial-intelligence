"""Registros que se alimentan de sí mismos: se busca donde ya se encontró.

Dos barrios con fugas de agua. Cada semana hay 20 visitas, y una fuga solo queda
registrada si alguien fue a mirar. En la semana inicial hubo 20 visitas en cada
barrio, con 6 fugas en A y 4 en B. Todo es simulado.
"""

from collections.abc import Callable

import numpy as np

VISITS = 20
START = ((20, 20), (6, 4))  # visitas y fugas registradas antes de empezar

Rule = Callable[[np.ndarray, np.ndarray], float]  # visitas y fugas -> qué parte va a A


def most_records(visits: np.ndarray, found: np.ndarray) -> float:
    return 1.0 if found[0] > found[1] else 0.0 if found[0] < found[1] else 0.5


def by_records(visits: np.ndarray, found: np.ndarray) -> float:
    return found[0] / found.sum()


def by_rate(visits: np.ndarray, found: np.ndarray) -> float:
    rate = found / visits
    return rate[0] / rate.sum()


RULES: dict[str, Rule] = {"todo donde hay más registros": most_records, "en proporción a los registros": by_records,
                          "en proporción a fugas por visita": by_rate}


def expected(rule: Rule, rates: tuple[float, float], weeks: int) -> list[tuple[float, float, float]]:
    """Sin azar: cada visita suma la tasa. Devuelve la parte que va a A y los registros de cada semana."""
    visits, found = (np.array(v, dtype=float) for v in START)
    history = []
    for _ in range(weeks):
        share = rule(visits, found)
        history.append((share, *found))
        sent = VISITS * np.array([share, 1 - share])
        visits, found = visits + sent, found + sent * rates
    return history


def simulate(rule: Rule, rates: tuple[float, float], weeks: int, rng: np.random.Generator) -> float:
    """Con azar. Devuelve qué parte de todas las visitas recibió A, sin contar las iniciales."""
    visits, found = (np.array(v, dtype=float) for v in START)
    for _ in range(weeks):
        in_a = int(rng.binomial(VISITS, rule(visits, found)))
        sent = np.array([in_a, VISITS - in_a])
        visits, found = visits + sent, found + rng.binomial(sent, rates)
    return float((visits[0] - START[0][0]) / (VISITS * weeks))


def main() -> None:
    print("Sin azar, las dos tasas 0.3: registros de A y B")
    for name, rule in RULES.items():
        h = expected(rule, (0.3, 0.3), 53)
        print(f"  {name:33}" + "  ".join(f"sem. {w}: {h[w][1]:5.1f} y {h[w][2]:5.1f}" for w in (1, 4, 52)))
    for rates in ((0.3, 0.3), (0.3, 0.4)):
        print(f"Un año, 2000 repeticiones. Tasas verdaderas: A {rates[0]}, B {rates[1]}")
        print(f"  {'parte de las visitas que recibe A':33} {'mediana':>8} {'el 80 % central':>16}")
        for name, rule in RULES.items():
            rng = np.random.default_rng(16)
            low, mid, high = np.quantile([simulate(rule, rates, 52, rng) for _ in range(2000)], (0.1, 0.5, 0.9))
            print(f"  {name:33} {mid:8.2f} {low:9.2f} a {high:.2f}")


if __name__ == "__main__":
    main()
