"""Cuánto crece el factor más grande: cadena, estrella y cuadrícula."""

import itertools

import numpy as np

from factors import Work, variable_elimination
from network import Network


def random_tables(parents: dict[str, tuple[str, ...]], seed: int = 0) -> Network:
    rng = np.random.default_rng(seed)
    return Network(parents, {x: {row: float(rng.uniform(0.1, 0.9)) for row in itertools.product([True, False], repeat=len(ps))}
                             for x, ps in parents.items()})


def chain(n: int) -> Network:
    return random_tables({f"x{i}": (f"x{i - 1}",) if i else () for i in range(n)})


def star(n: int) -> Network:
    """Un centro con n - 1 hijos."""
    return random_tables({"centro": ()} | {f"h{i}": ("centro",) for i in range(1, n)})


def grid(n: int) -> Network:
    """n x n: cada nodo depende del de arriba y del de la izquierda."""
    return random_tables({f"c{i}{j}": tuple(f"c{a}{b}" for a, b in ((i - 1, j), (i, j - 1)) if a >= 0 and b >= 0)
                          for i in range(n) for j in range(n)})


def cost(net: Network, x: str, order: list[str]) -> Work:
    work = Work()
    variable_elimination(net, x, {}, order, work)
    return work


def main() -> None:
    print("Cadena: P(el último), eliminando desde el primero")
    print(f"{'variables':>9} {'mundos':>20} {'productos':>10} {'factor mayor':>13}")
    for n in (5, 10, 20, 40):
        w = cost(chain(n), f"x{n - 1}", [f"x{i}" for i in range(n - 1)])
        print(f"{n:9} {2 ** n:20,} {w.products:10} {w.biggest:13}")
    print("\nEstrella: P(h1), con el centro al final o al principio")
    print(f"{'variables':>9} {'productos':>17} {'factor mayor':>17}")
    for n in (5, 10, 15):
        leaves = [f"h{i}" for i in range(2, n)]
        good, bad = (cost(star(n), "h1", o) for o in (leaves + ["centro"], ["centro"] + leaves))
        print(f"{n:9} {good.products:7} {bad.products:9} {good.biggest:7} {bad.biggest:9}")
    print("\nCuadrícula: P(la última), fila por fila")
    print(f"{'lado':>4} {'variables':>10} {'productos':>10} {'factor mayor':>13}")
    for n in (2, 4, 6, 8, 10):
        net = grid(n)
        w = cost(net, net.names[-1], net.names[:-1])
        print(f"{n:4} {n * n:10} {w.products:10,} {w.biggest:13,}")


if __name__ == "__main__":
    main()
