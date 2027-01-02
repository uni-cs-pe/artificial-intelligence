"""Los ejercicios resueltos: un orden sin cuentas, los pesos olvidados y una corrida piloto."""

import math

import numpy as np

from factors import Work, variable_elimination
from gas import GAS, SEEN
from growth import random_tables
from margin import effective_size, estimate, many_weighted
from network import query

LETTERS = random_tables({"A": (), "B": (), "C": ("A", "B"), "D": ("C",), "E": ("C",), "F": ("D", "E"), "G": ("F",)})
CAREFUL, HASTY = ["B", "F", "D", "E", "C"], ["C", "B", "D", "E", "F"]


def without_weights(x: str, evidence: dict, n: int, seed: int = 0) -> float:
    """El programa con el error: fija la evidencia y cuenta todas las muestras igual."""
    return float(many_weighted(GAS, evidence, n, np.random.default_rng(seed))[0][x].mean())


def run(x: str, n: int, seed: int) -> tuple[float, float, float]:
    values, w = many_weighted(GAS, SEEN, n, np.random.default_rng(seed))
    return *estimate(values[x], w), effective_size(w)


def needed(pilot: int, error: float, goal: float) -> int:
    """Muestras para que 1.96 errores estándar midan `goal`, redondeadas a miles hacia arriba."""
    return math.ceil(pilot * (1.96 * error / goal) ** 2 / 1000) * 1000


def main() -> None:
    for order in (CAREFUL, HASTY):
        work = Work()
        p = variable_elimination(LETTERS, "A", {"G": True}, order, work)
        print(f"orden {' '.join(order)}: {' '.join(str(2 ** len(s)) for _, s in work.steps)} filas; mayor {work.biggest}, P = {p:.4f}")
    print("\nmuestras   sin pesos   con pesos")
    for n in (100, 1_000, 10_000, 100_000):
        print(f"{n:8,} {without_weights('fuga', SEEN, n):11.4f} {run('fuga', n, 0)[0]:11.4f}")
    print(f"P(fuga) = {query(GAS, 'fuga'):.4f}   P(fuga | alarma, llamada) = {query(GAS, 'fuga', SEEN):.4f}")
    down = {"rotura": True}
    for x in ("llamada", "alarma"):
        print(f"P({x} | rotura): sin pesos {without_weights(x, down, 100_000):.3f}, exacto {query(GAS, x, down):.3f}")
    p, error, effective = run("replica", 2_000, 0)
    n = needed(2_000, error, 0.02)
    print(f"\nPiloto de 2,000: {p:.3f}, error estándar {error:.4f}, N efectivo {effective:.0f}. Hacen falta {n:,}")
    q, last, _ = run("replica", n, 1)
    print(f"Corrida de {n:,}: {q:.4f} +- {1.96 * last:.4f}   exacto {query(GAS, 'replica', SEEN):.4f}")
    exact = query(GAS, "replica", SEEN)
    inside = np.mean([abs(r[0] - exact) <= 1.96 * r[1] for r in (run("replica", n, s) for s in range(500))])
    print(f"De 500 corridas así, el intervalo contiene al valor exacto en {100 * inside:.1f} %")


if __name__ == "__main__":
    main()
