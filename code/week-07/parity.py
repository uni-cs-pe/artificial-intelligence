"""Una contradicción evidente para una persona y cara para DPLL: dos cuentas de paridad."""

import numpy as np

from learning import learn
from logic import Clause
from sat import Stats, dpll

SEED = 7


def xor(a: str, b: str, c: str) -> list[Clause]:
    """c vale lo mismo que "exactamente uno de a y b"."""
    return [frozenset(t.split()) for t in (f"-{a} -{b} -{c}", f"{a} {b} -{c}", f"{a} -{b} {c}", f"-{a} {b} {c}")]


def count(order: list[str], name: str, odd: bool) -> list[Clause]:
    """Recorre las puertas en ese orden y anota si van impares; al final exige `odd`."""
    clauses, last = [], order[0]
    for i, door in enumerate(order[1:], 1):
        clauses += xor(last, door, f"{name}{i:02}")
        last = f"{name}{i:02}"
    return [*clauses, frozenset([last if odd else "-" + last])]


def two_counts(n: int, seed: int = SEED) -> list[Clause]:
    """Las mismas n puertas, contadas en dos órdenes: una cuenta da impar y la otra, par."""
    doors = [f"p{i:02}" for i in range(n)]
    other = [doors[i] for i in np.random.default_rng(seed).permutation(n)]
    return count(doors, "x", True) + count(other, "y", False)


def main() -> None:
    print(f"{'puertas':>7} {'símbolos':>9} {'cláusulas':>10} {'llamadas de DPLL':>17} {'conflictos al aprender':>23}")
    for n in (4, 6, 8, 10, 12):
        clauses, stats = two_counts(n), Stats()
        assert dpll(clauses, stats=stats) is None
        names = {x.lstrip("-") for c in clauses for x in c}
        print(f"{n:7} {len(names):9} {len(clauses):10} {stats.calls:17,} {learn(clauses).conflicts:23,}")


if __name__ == "__main__":
    main()
