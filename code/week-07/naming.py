"""Pasar a CNF dando nombre a las partes: la fórmula ya no explota al distribuir."""

import itertools

from logic import Clause, Formula, holds, negate, show, symbols, to_cnf


def name_parts(f: Formula) -> list[Clause]:
    """Una CNF con símbolos nuevos t1, t2, ..., satisfacible si y solo si f lo es.

    Cada parte compuesta recibe un nombre, y las cláusulas dicen que el nombre y la
    parte valen lo mismo. f no debe usar símbolos que empiecen con t.
    """
    clauses, count = [], itertools.count(1)

    def name(g: Formula) -> str:
        if isinstance(g, str):
            return g
        op, *parts = g
        inner = [name(p) for p in parts]          # cada parte se nombra una sola vez
        if op == "not":
            return negate(inner[0])
        if op == "implies":
            op, inner = "or", [negate(inner[0]), inner[1]]
        new = f"t{next(count)}"
        if op == "and":
            clauses.extend(frozenset([negate(new), x]) for x in inner)
            clauses.append(frozenset([new, *map(negate, inner)]))
        elif op == "iff":
            a, b = inner
            clauses.extend(map(frozenset, ([negate(new), negate(a), b], [negate(new), a, negate(b)],
                                           [new, a, b], [new, negate(a), negate(b)])))
        else:
            clauses.append(frozenset([negate(new), *inner]))
            clauses.extend(frozenset([new, negate(x)]) for x in inner)
        return new

    top = name(f)
    return [*clauses, frozenset([top])]


def pairs(m: int) -> Formula:
    """(a1 y b1) o (a2 y b2) o ... o (am y bm)."""
    return ("or", *(("and", f"a{i}", f"b{i}") for i in range(1, m + 1)))


def extensions(f: Formula) -> set[int]:
    """Para cada modelo de f, cuántas maneras hay de dar valor a los nombres."""
    clauses, names = name_parts(f), symbols(f)
    new = sorted({x.lstrip("-") for c in clauses for x in c} - set(names))
    found = set()
    for row in itertools.product([True, False], repeat=len(names)):
        model = dict(zip(names, row))
        ways = 0
        for extra in itertools.product([True, False], repeat=len(new)):
            full = model | dict(zip(new, extra))
            ways += all(any(full[x.lstrip("-")] != x.startswith("-") for x in c) for c in clauses)
        if holds(f, model):
            found.add(ways)
        else:
            assert ways == 0
    return found


def main() -> None:
    print("Dos pares, con nombres:")
    for c in name_parts(pairs(2)):
        print("  ", show(c))
    print("Maneras de completar cada modelo:", extensions(pairs(2)))
    print(f"{'pares':>5} {'distribuir':>11} {'con nombres':>12}")
    for m in (2, 3, 5, 10, 15):
        print(f"{m:5} {len(to_cnf(pairs(m))):11,} {len(name_parts(pairs(m))):12}")


if __name__ == "__main__":
    main()
