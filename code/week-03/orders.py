"""Cuántos nodos se ahorran al fijar qué variable sigue: lo mismo de la semana 1, con asignaciones."""

from csp import CSP, backtrack
from north import problem as north


def sizes(n: int, d: int) -> tuple[int, int, int]:
    """Con n variables y d valores: nodos en cualquier orden, asignaciones distintas y nodos en orden fijo."""
    any_order = fixed = nodes = 1
    for k in range(n):
        nodes *= (n - k) * d  # se elige cuál de las que faltan y qué valor
        any_order += nodes
        fixed += d ** (k + 1)
    return any_order, (d + 1) ** n, fixed


def repeated(csp: CSP, **options) -> tuple[int, int]:
    """(asignaciones parciales visitadas, cuántas de ellas ya se habían visitado)."""
    seen = []
    backtrack(csp, trace=lambda event, x, a, domains, assigned:
              event != "deshace" and seen.append(frozenset(assigned.items())), **options)
    return len(seen), len(seen) - len(set(seen))


if __name__ == "__main__":
    print("variables  valores  cualquier orden   distintas  orden fijo")
    for n, d in ((2, 2), (4, 3), (7, 3)):
        a, b, c = sizes(n, d)
        print(f"{n:9} {d:8} {a:16,} {b:11,} {c:11,}")
    for name, options in (("orden fijo", {}), ("con MRV", {"forward": True, "mrv": True})):
        print("Norte, {}: {} visitadas, {} repetidas".format(name, *repeated(north(), **options)))
