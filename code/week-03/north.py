"""El norte del Perú con tres colores: lo que se sigue a mano en el capítulo."""

from csp import ac3, backtrack, coloring
from maps import NORTH, north_edges

COLORS = ["rojo", "verde", "azul"]


def problem():
    return coloring(NORTH, north_edges(), COLORS)


def show(event, x, a, domains, assigned) -> None:
    rest = "  ".join(f"{y}:{''.join(c[0] for c in domains[y]) or '∅'}" for y in NORTH if y not in assigned)
    print(f"{event:8} {x + '=' + a:18} {rest}")


if __name__ == "__main__":
    print("Forward checking, en este orden:", ", ".join(NORTH))
    out = backtrack(problem(), forward=True, trace=show)
    print(out.solution)
    for name, options in (("Backtracking", {}), ("con forward checking", {"forward": True}),
                          ("y MRV", {"forward": True, "mrv": True})):
        print(f"{name:21} {backtrack(problem(), **options).assignments:3} asignaciones")
    domains, revisions = ac3(problem())
    print("AC-3 quita", sum(3 - len(d) for d in domains.values()), "valores con", revisions, "revisiones")
