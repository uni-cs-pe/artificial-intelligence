"""Los tres ejercicios resueltos del capítulo."""

from itertools import combinations, product

from csp import CSP, ac3, backtrack, coloring
from groups import radio
from maps import BORDERS, EDGES, NORTH, north_edges
from north import COLORS
from tree_csp import solve_tree

# Resuelto 1: cinco carpas en fila, una por lugar.
TENTS = ["triaje", "farmacia", "almacén", "baños", "cocina"]
EXTRA = {
    ("farmacia", "almacén"): lambda a, b: abs(a - b) == 1,
    ("almacén", "cocina"): lambda a, b: a < b,
    ("baños", "cocina"): lambda a, b: abs(a - b) >= 3,
}


def tents() -> CSP:
    """Como va a lo más una función por par, *distintos* se junta con la otra regla del par."""
    csp = CSP({x: [1] if x == "triaje" else [1, 2, 3, 4, 5] for x in TENTS})
    for x, y in combinations(TENTS, 2):
        rule = EXTRA.get((x, y), lambda a, b: True)
        csp.add(x, y, lambda a, b, rule=rule: a != b and rule(a, b))
    return csp


# Resuelto 2: dejar para el final a quien tiene menos vecinas que colores.
def peel(csp: CSP, colors: int) -> tuple[list, list]:
    """(variables en el orden en que se apartan, las que no se pudieron apartar)."""
    left, aside = list(csp.domains), []
    while (x := next((x for x in left if sum(y in left for y in csp.rules[x]) < colors), None)) is not None:
        left.remove(x)
        aside.append(x)
    return aside, left


def reordered(csp: CSP, order: list) -> CSP:
    return CSP({x: csp.domains[x] for x in order}, csp.rules)


# Resuelto 3: el norte sin Cajamarca ni La Libertad no tiene ciclos.
CUT = ("Cajamarca", "La Libertad")
PARENT = {"Lambayeque": "Piura", "Tumbes": "Piura", "Amazonas": "San Martín"}


def by_cut(trace=None):
    """Prueba valores para el corte y resuelve lo que queda como árboles. Devuelve (solución, intentos)."""
    rest = [x for x in NORTH if x not in CUT]
    near = {x: [y for e in north_edges() for y in e if x in e and y != x] for x in NORTH}
    tries = 0
    for values in product(COLORS, repeat=2):
        cut = dict(zip(CUT, values))
        if values[0] == values[1]:
            continue  # se tocan
        tries += 1
        forest = coloring(rest, [e for e in north_edges() if not set(e) & set(CUT)], COLORS)
        forest.domains = {x: [a for a in COLORS if all(cut.get(y) != a for y in near[x])] for x in rest}
        if trace:
            trace(cut, forest.domains)
        if solution := solve_tree(forest, PARENT):
            return cut | solution, tries
    return None, tries


if __name__ == "__main__":
    print("Resuelto 1")
    ac3(tents(), lambda arc, lost, domains, queue: lost and print(
        f"{arc[0]} -> {arc[1]}: {arc[0]} pierde {','.join(map(str, lost))} y queda {domains[arc[0]]}"))
    print(ac3(tents())[0])
    print("Resuelto 2")
    for name, csp, colors in (("Perú", coloring(BORDERS, EDGES, COLORS), 3),
                              ("Perú", coloring(BORDERS, EDGES, [*COLORS, "oro"]), 4),
                              ("Pisco", radio(12), 12), ("Pisco", radio(13), 13)):
        aside, left = peel(csp, colors)
        line = f"{name}, {colors} valores: se apartan {len(aside)}, quedan {len(left)}"
        if not left:
            out = backtrack(reordered(csp, aside[::-1]), limit=200_000)
            line += f". Backtracking en el orden inverso: {out.assignments} asignaciones"
        print(line)
    print("Resuelto 3")
    print(*by_cut(lambda cut, domains: print(cut, domains)))
