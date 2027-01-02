"""Alfa-beta nodo por nodo: con qué ventana se entra, qué se devuelve y qué significa."""

import math

from games import MAX
from trees import Tree, ordered

THREE = [[[4, 6], [9, 1]], [[3, 5], [8, 2]], [[10, 7], [5, 8]]]
FOUR = [[[[6, 9], [7, 5]]], [[[4, 8], [5, 3]], [[9, 2], [1, 7]]]]


def kind(value, alpha, beta) -> str:
    """Qué se sabe del nodo, según la ventana con la que se entró."""
    return "a lo más" if value <= alpha else "al menos" if value >= beta else "exacto"


def trace(tree, note, alpha=-math.inf, beta=math.inf, maximizing=True, name="", inherit=True):
    """Alfa-beta que avisa de cada paso: note(qué pasó, nodo, valor, alfa, beta).

    Con `inherit=False` un nodo solo conoce la cota de su padre, no la de los demás antepasados.
    """
    if not isinstance(tree, list):
        note("hoja", name, tree, alpha, beta)
        return tree
    note("entra", name, None, alpha, beta)
    entry, best = (alpha, beta), -math.inf if maximizing else math.inf
    for i, child in enumerate(tree):
        below = (alpha, beta) if inherit else (alpha, math.inf) if maximizing else (-math.inf, beta)
        value = trace(child, note, *below, not maximizing, name + str(i + 1), inherit)
        if maximizing:
            best = max(best, value)
            alpha = max(alpha, best)
        else:
            best = min(best, value)
            beta = min(beta, best)
        if alpha >= beta and i + 1 < len(tree):
            note("corta", name, best, alpha, beta)
            break
    note("sale", name, best, *entry)
    return best


def leaves(tree, inherit=True) -> list:
    """Las hojas que se miran, en orden."""
    seen = []
    trace(tree, lambda what, name, value, a, b: seen.append(value) if what == "hoja" else None, inherit=inherit)
    return seen


def certificate(tree, good: int, mover: int = MAX, name: str = "") -> list[str]:
    """Hojas de la estrategia de `good`: su mejor jugada en cada turno suyo y todas las del otro."""
    if not isinstance(tree, list):
        return [name]
    options = list(enumerate(tree))
    if mover == good:
        value = lambda pair: ordered(pair[1], True, mover != MAX)[0]
        options = [(max if mover == MAX else min)(options, key=value)]
    return [leaf for i, child in options for leaf in certificate(child, good, 1 - mover, name + str(i + 1))]


if __name__ == "__main__":
    number = lambda x: f"{x:4}"
    print("Un nodo MAX con hojas 3, 6 y 9, llamado con tres ventanas")
    for a, b in ((-math.inf, math.inf), (-math.inf, 5), (10, 20)):
        seen = []
        value = trace([3, 6, 9], lambda what, n, v, *_: seen.append(v) if what == "hoja" else None, a, b)
        print(f"  ventana ({a}, {b}): mira {seen}, devuelve {value}: {kind(value, a, b)} {value}")
    print("\nTres niveles. Cada nodo se nombra con las ramas desde la raíz")
    print("nodo  entra con       devuelve")

    def note(what, name, value, a, b):
        if what == "sale":
            print(f"{name or 'raíz':5} ({number(a)},{number(b)})   {kind(value, a, b)} {value}")

    trace(THREE, note)
    print(f"Mira {len(leaves(THREE))} de 12 hojas: {leaves(THREE)}")
    print("\nCuatro niveles")
    print("con todas las cotas:       ", leaves(FOUR))
    print("solo con la cota del padre:", leaves(FOUR, inherit=False))
