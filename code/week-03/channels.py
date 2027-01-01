"""Canales de radio para los albergues de Pisco: dos cercanos no comparten canal.

Los colegios son los del mapa; que sirvan de albergue y la distancia de
interferencia son supuestos del ejemplo.
"""

from itertools import combinations

from csp import backtrack, coloring, satisfied
from mundo import City, load_pisco
from peru import METHODS

REACH = 700.0  # metros
LIMIT = 200_000


def shelters(city: City) -> list[int]:
    """Las esquinas de los colegios, sin repetir."""
    return list(dict.fromkeys(p.node for p in city.places_of("colegio")))


def interference(city: City, nodes: list[int], reach: float = REACH) -> list[tuple[int, int]]:
    return [(a, b) for a, b in combinations(nodes, 2) if city.distance(a, b) < reach]


def largest_clique(nodes: list[int], edges: list[tuple[int, int]]) -> int:
    """El grupo más grande en el que todos se interfieren: hacen falta al menos esos canales."""
    near = {x: set() for x in nodes}
    for a, b in edges:
        near[a].add(b)
        near[b].add(a)

    def grow(size: int, rest: list[int]) -> int:
        return max([size] + [grow(size + 1, [y for y in rest[i + 1:] if y in near[x]]) for i, x in enumerate(rest)])

    return grow(0, nodes)


def main() -> None:
    city = load_pisco()
    nodes = shelters(city)
    edges = interference(city, nodes)
    needed = largest_clique(nodes, edges)
    print(f"{len(nodes)} albergues, {len(edges)} pares a menos de {REACH:.0f} m. El grupo más grande tiene {needed}")
    for channels in range(needed - 1, needed + 2):
        print(f"\nCon {channels} canales")
        csp = coloring(nodes, edges, range(1, channels + 1))
        for name, options in METHODS.items():
            out = backtrack(csp, limit=LIMIT, **options)
            assert out.solution is None or satisfied(csp, out.solution)
            answer = "solución" if out.solution else "no hay solución" if out.finished else "se rinde"
            print(f"{name:18} {out.assignments:7} asignaciones  {answer}")


if __name__ == "__main__":
    main()
