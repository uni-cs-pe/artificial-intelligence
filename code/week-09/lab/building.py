"""El edificio del laboratorio. Lo da el curso: no hay nada que completar aquí.

Los números son inventados. No sirven para decidir si un edificio real es seguro.
"""

import itertools
from dataclasses import dataclass


@dataclass(frozen=True)
class DiscreteNetwork:
    """Como `Network`, pero cada variable puede tener más de dos valores.

    domains[x]  los valores de x, en orden
    parents[x]  sus padres; las variables se escriben con los padres antes que los hijos
    cpt[x]      por cada fila de valores de los padres, las probabilidades de los
                valores de x, en el orden de su dominio
    """

    domains: dict[str, tuple]
    parents: dict[str, tuple[str, ...]]
    cpt: dict[str, dict[tuple, tuple[float, ...]]]

    @property
    def names(self) -> list[str]:
        return list(self.parents)


def from_binary(net) -> DiscreteNetwork:
    """Convierte una `Network` de los apuntes."""
    return DiscreteNetwork({x: (True, False) for x in net.names}, net.parents,
                           {x: {row: (p, 1 - p) for row, p in rows.items()} for x, rows in net.cpt.items()})


def _damage() -> dict[tuple, tuple[float, ...]]:
    level = {"leve": 0, "moderado": 1, "fuerte": 2}
    table = [(0.97, 0.025, 0.005), (0.85, 0.13, 0.02), (0.60, 0.32, 0.08), (0.30, 0.45, 0.25)]
    return {(s, a): table[level[s] + (a == "antiguo")] for s, a in itertools.product(level, ("nuevo", "antiguo"))}


BUILDING = DiscreteNetwork(
    domains={
        "sismo": ("leve", "moderado", "fuerte"), "edad": ("nuevo", "antiguo"),
        "daño": ("ninguno", "parcial", "grave"), "luz": ("sí", "no"), "grietas": ("sí", "no"),
        "fuga": ("sí", "no"), "alarma": ("sí", "no"), "olor": ("sí", "no"),
    },
    parents={
        "sismo": (), "edad": (), "daño": ("sismo", "edad"), "luz": ("sismo",), "grietas": ("daño",),
        "fuga": ("daño",), "alarma": ("fuga", "luz"), "olor": ("fuga",),
    },
    cpt={
        "sismo": {(): (0.7, 0.2, 0.1)},
        "edad": {(): (0.6, 0.4)},
        "daño": _damage(),
        "luz": {("leve",): (0.98, 0.02), ("moderado",): (0.8, 0.2), ("fuerte",): (0.3, 0.7)},
        "grietas": {("ninguno",): (0.05, 0.95), ("parcial",): (0.7, 0.3), ("grave",): (0.98, 0.02)},
        "fuga": {("ninguno",): (0.01, 0.99), ("parcial",): (0.15, 0.85), ("grave",): (0.5, 0.5)},
        # Sin luz, la alarma no suena nunca.
        "alarma": {("sí", "sí"): (0.95, 0.05), ("no", "sí"): (0.03, 0.97),
                   ("sí", "no"): (0.0, 1.0), ("no", "no"): (0.0, 1.0)},
        "olor": {("sí",): (0.8, 0.2), ("no",): (0.04, 0.96)},
    },
)
