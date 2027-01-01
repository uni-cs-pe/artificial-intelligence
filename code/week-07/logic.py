"""Lógica proposicional: fórmulas, tabla de verdad y paso a CNF.

Un símbolo es un texto, "p". Una fórmula compuesta es una tupla que empieza con
el conector: ("not", f), ("and", f, g, ...), ("or", f, g, ...),
("implies", f, g) o ("iff", f, g).

Un literal es "p" o "-p"; una cláusula, un frozenset de literales; una CNF, una
lista de cláusulas.
"""

import itertools

type Formula = str | tuple
type Clause = frozenset[str]


def symbols(f: Formula) -> list[str]:
    """Los símbolos de una fórmula, en orden alfabético."""
    if isinstance(f, str):
        return [f]
    return sorted({s for part in f[1:] for s in symbols(part)})


def holds(f: Formula, model: dict[str, bool]) -> bool:
    """¿La fórmula es verdadera en este modelo?"""
    if isinstance(f, str):
        return model[f]
    op, *parts = f
    values = [holds(p, model) for p in parts]
    if op == "not":
        return not values[0]
    if op == "and":
        return all(values)
    if op == "or":
        return any(values)
    if op == "implies":
        return not values[0] or values[1]
    if op == "iff":
        return values[0] == values[1]
    raise ValueError(f"conector desconocido: {op}")


def models(f: Formula, names: list[str] | None = None) -> list[dict[str, bool]]:
    """Todos los modelos de la fórmula: recorre la tabla de verdad."""
    names = symbols(f) if names is None else names
    rows = (dict(zip(names, row)) for row in itertools.product([True, False], repeat=len(names)))
    return [m for m in rows if holds(f, m)]


def entails_by_table(kb: Formula, query: Formula) -> bool:
    """KB |= consulta: la consulta vale en todo modelo de KB."""
    names = symbols(("and", kb, query))
    return all(holds(query, m) for m in models(kb, names))


def negate(literal: str) -> str:
    return literal[1:] if literal.startswith("-") else "-" + literal


def push_not(f: Formula, positive: bool = True) -> Formula:
    """Quita `implies` e `iff` y deja la negación solo delante de símbolos."""
    if isinstance(f, str):
        return f if positive else negate(f)
    op, *parts = f
    if op == "not":
        return push_not(parts[0], not positive)
    if op == "implies":
        return push_not(("or", ("not", parts[0]), parts[1]), positive)
    if op == "iff":
        a, b = parts
        return push_not(("and", ("implies", a, b), ("implies", b, a)), positive)
    if not positive:  # De Morgan
        op = "or" if op == "and" else "and"
    return (op, *(push_not(p, positive) for p in parts))


def to_cnf(f: Formula) -> list[Clause]:
    """Una CNF equivalente. Puede crecer de forma exponencial."""

    def clauses(g: Formula) -> list[Clause]:
        if isinstance(g, str):
            return [frozenset([g])]
        op, *parts = g
        groups = [clauses(p) for p in parts]
        if op == "and":
            return [c for group in groups for c in group]
        # Distribuir: una cláusula de cada parte, unidas.
        return [frozenset().union(*choice) for choice in itertools.product(*groups)]

    kept = [c for c in clauses(push_not(f)) if not any(negate(x) in c for x in c)]
    return list(dict.fromkeys(kept))


def show(clause: Clause) -> str:
    """Una cláusula para leerla: "no r o c"."""
    if not clause:
        return "vacía"
    ordered = sorted(clause, key=lambda x: x.lstrip("-"))
    return " o ".join("no " + x[1:] if x.startswith("-") else x for x in ordered)
