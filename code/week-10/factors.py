"""Factores y eliminación de variables."""

import itertools
from dataclasses import dataclass, field

from network import Assignment, Network


@dataclass(frozen=True)
class Factor:
    """Una tabla de números no negativos: uno por cada combinación de valores de `names`.

    No tiene que sumar 1 ni ser una probabilidad.
    """

    names: tuple[str, ...]
    rows: dict[tuple[bool, ...], float]

    def at(self, world: Assignment) -> float:
        return self.rows[tuple(world[x] for x in self.names)]


@dataclass
class Work:
    """Lo que costó una consulta."""

    products: int = 0
    biggest: int = 0                                    # filas del factor más grande
    steps: list[tuple[str, tuple[str, ...]]] = field(default_factory=list)


def worlds(names: tuple[str, ...]):
    for values in itertools.product([True, False], repeat=len(names)):
        yield values, dict(zip(names, values))


def node_factor(net: Network, x: str, evidence: Assignment) -> Factor:
    """La tabla de x como factor, con la evidencia ya puesta: sus variables desaparecen."""
    names = tuple(v for v in (*net.parents[x], x) if v not in evidence)
    return Factor(names, {values: net.given_parents(x, evidence | w) for values, w in worlds(names)})


def multiply(f: Factor, g: Factor) -> Factor:
    """El producto habla de las variables de los dos."""
    names = f.names + tuple(x for x in g.names if x not in f.names)
    return Factor(names, {values: f.at(w) * g.at(w) for values, w in worlds(names)})


def sum_out(f: Factor, x: str) -> Factor:
    """Suma los dos valores de x: el factor que queda ya no la menciona."""
    names = tuple(v for v in f.names if v != x)
    return Factor(names, {values: f.at(w | {x: True}) + f.at(w | {x: False}) for values, w in worlds(names)})


def variable_elimination(net: Network, x: str, evidence: Assignment, order: list[str] | None = None,
                         work: Work | None = None) -> float:
    """P(x = True | evidencia), eliminando las variables ocultas en `order`."""
    work = work if work is not None else Work()
    hidden = [v for v in net.names if v != x and v not in evidence]
    order = hidden[::-1] if order is None else order
    if sorted(order) != sorted(hidden):
        raise ValueError("el orden debe tener cada variable oculta una vez")

    def product(factors: list[Factor]) -> Factor:
        total = factors[0]
        for f in factors[1:]:
            total = multiply(total, f)
            work.products += len(total.rows)
        work.biggest = max(work.biggest, len(total.rows))
        return total

    factors = [node_factor(net, v, evidence) for v in net.names]
    for v in order:
        together = [f for f in factors if v in f.names]
        joined = product(together)
        work.steps.append((v, joined.names))
        factors = [f for f in factors if v not in f.names] + [sum_out(joined, v)]
    last = product(factors)
    z = last.at({x: True}) + last.at({x: False})
    if z == 0:
        raise ValueError("la evidencia tiene probabilidad cero")
    return last.at({x: True}) / z
