"""Cuántas multiplicaciones se repiten: una cadena de cuatro variables, de la lluvia a la papa. Números inventados."""

from factors import variable_elimination, worlds
from network import Network, probability

T, F = True, False
ROAD = Network(
    {"lluvia": (), "huaico": ("lluvia",), "corte": ("huaico",), "escasez": ("corte",)},
    {"lluvia": {(): 0.3}, "huaico": {(T,): 0.4, (F,): 0.05}, "corte": {(T,): 0.9, (F,): 0.1},
     "escasez": {(T,): 0.7, (F,): 0.2}},
)


def by_worlds() -> list[tuple[tuple[bool, ...], list[float], float]]:
    """Los ocho caminos que terminan en escasez: (valores, sus cuatro números, producto)."""
    return [(values, [ROAD.given_parents(x, w | {"escasez": T}) for x in ROAD.names], probability(ROAD, w | {"escasez": T}))
            for values, w in worlds(("lluvia", "huaico", "corte"))]


def by_steps() -> list[tuple[str, float]]:
    """P(variable = sí), una después de otra: cada una solo necesita la anterior."""
    p, out = ROAD.cpt["lluvia"][()], []
    for x in ROAD.names[1:]:
        p = p * ROAD.cpt[x][(T,)] + (1 - p) * ROAD.cpt[x][(F,)]
        out.append((x, p))
    return out


def main() -> None:
    for values, numbers, p in by_worlds():
        print(" ".join("si" if v else "no" for v in values), "  ", " x ".join(f"{q:.2f}" for q in numbers), f"= {p:.5f}")
    print(f"Suma de los ocho: {sum(p for _, _, p in by_worlds()):.3f}")
    print("Paso a paso:     ", "  ".join(f"P({x}) = {p:.4f}" for x, p in by_steps()))
    print(f"Con factores:     {variable_elimination(ROAD, 'escasez', {}):.3f}")
    print("\nvariables  multiplicaciones por caminos  paso a paso")
    for n in (4, 10, 20, 30):
        print(f"{n:9} {2 ** (n - 1) * (n - 1):29,} {2 * (n - 1):12}")


if __name__ == "__main__":
    main()
