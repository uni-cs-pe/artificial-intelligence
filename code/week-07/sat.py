"""DPLL: decidir si una CNF tiene un modelo."""

from dataclasses import dataclass, field

from logic import Clause, Formula, negate, to_cnf


@dataclass
class Stats:
    calls: int = 0
    trace: list[tuple] = field(default_factory=list)


def assign(clauses: list[Clause], literal: str) -> list[Clause]:
    """Lo que queda por cumplir si `literal` es verdadero."""
    false = negate(literal)
    return [c - {false} for c in clauses if literal not in c]


def find_unit(clauses: list[Clause]) -> str | None:
    return next((x for c in clauses if len(c) == 1 for x in c), None)


def find_pure(clauses: list[Clause]) -> str | None:
    """Un literal cuya negación no aparece en ninguna cláusula."""
    present = {x for c in clauses for x in c}
    return min((x for x in present if negate(x) not in present), default=None)


def first_symbol(clauses: list[Clause]) -> str:
    return min(x.lstrip("-") for c in clauses for x in c)


def dpll(clauses: list[Clause], simplify: bool = True, stats: Stats | None = None) -> set[str] | None:
    """Un conjunto de literales que cumple todas las cláusulas, o None si no hay.

    Los símbolos que no aparecen en la respuesta pueden valer cualquier cosa.
    Con simplify=False solo divide en casos.
    """
    stats = stats if stats is not None else Stats()
    stats.calls += 1
    chosen = set()
    while True:
        if frozenset() in clauses:
            stats.trace.append(("conflicto", None, clauses))
            return None
        if not clauses:
            stats.trace.append(("modelo", None, clauses))
            return chosen
        if not simplify:
            break
        rule, literal = "unitaria", find_unit(clauses)
        if literal is None:
            rule, literal = "puro", find_pure(clauses)
        if literal is None:
            break
        chosen.add(literal)
        clauses = assign(clauses, literal)
        stats.trace.append((rule, literal, clauses))
    symbol = first_symbol(clauses)
    for literal in (symbol, negate(symbol)):
        rest = assign(clauses, literal)
        stats.trace.append(("caso", literal, rest))
        found = dpll(rest, simplify, stats)
        if found is not None:
            return chosen | {literal} | found
    return None


def entails(kb: list[Clause], query: Formula) -> bool:
    """KB |= consulta por refutación: KB y la negación de la consulta no tienen modelo."""
    return dpll(kb + to_cnf(("not", query))) is None
