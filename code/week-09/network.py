"""Redes bayesianas de variables binarias, y consultas con la conjunta completa."""

import itertools
from dataclasses import dataclass

type Assignment = dict[str, bool]


@dataclass(frozen=True)
class Network:
    """`parents[x]` son los padres de x; `cpt[x]` da P(x = True) para cada fila de valores
    de sus padres, en ese orden. Las variables se escriben con los padres antes que los hijos.
    """

    parents: dict[str, tuple[str, ...]]
    cpt: dict[str, dict[tuple[bool, ...], float]]

    def __post_init__(self) -> None:
        seen = set()
        for x, ps in self.parents.items():
            if not set(ps) <= seen:
                raise ValueError(f"{x} aparece antes que alguno de sus padres")
            if set(self.cpt[x]) != set(itertools.product([True, False], repeat=len(ps))):
                raise ValueError(f"la tabla de {x} no tiene una fila por combinación de sus padres")
            seen.add(x)

    @property
    def names(self) -> list[str]:
        return list(self.parents)

    def size(self) -> int:
        """Cuántos números guarda la red."""
        return sum(len(rows) for rows in self.cpt.values())

    def given_parents(self, x: str, world: Assignment) -> float:
        """P(x = su valor en `world` | los valores de sus padres en `world`)."""
        p = self.cpt[x][tuple(world[u] for u in self.parents[x])]
        return p if world[x] else 1 - p


def probability(net: Network, world: Assignment) -> float:
    """P(world): el producto de una entrada por variable."""
    p = 1.0
    for x in net.names:
        p *= net.given_parents(x, world)
    return p


def joint_table(net: Network) -> list[tuple[Assignment, float]]:
    """Los 2^n mundos con su probabilidad."""
    rows = []
    for values in itertools.product([True, False], repeat=len(net.names)):
        world = dict(zip(net.names, values))
        rows.append((world, probability(net, world)))
    return rows


def query(net: Network, x: str, evidence: Assignment | None = None) -> float:
    """P(x = True | evidencia): sumar los mundos compatibles y normalizar."""
    evidence = evidence or {}
    total = {True: 0.0, False: 0.0}
    for world, p in joint_table(net):
        if all(world[v] == value for v, value in evidence.items()):
            total[world[x]] += p
    z = total[True] + total[False]
    if z == 0:
        raise ValueError("la evidencia tiene probabilidad cero")
    return total[True] / z
