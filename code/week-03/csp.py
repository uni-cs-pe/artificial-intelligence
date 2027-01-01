"""Problemas de satisfacción de restricciones con restricciones de a dos.

Un problema tiene un dominio por variable y, por cada par de variables
relacionadas, una función que dice si dos valores son compatibles.
"""

from collections import deque
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field

type Variable = Hashable
type Value = Hashable


@dataclass
class CSP:
    """`domains[x]` son los valores de x, en orden. `rules[x][y](a, b)` dice si x=a va con y=b."""

    domains: dict[Variable, list[Value]]
    rules: dict[Variable, dict[Variable, Callable[[Value, Value], bool]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for x in self.domains:
            self.rules.setdefault(x, {})

    def add(self, x: Variable, y: Variable, allowed: Callable[[Value, Value], bool]) -> None:
        """Agrega la restricción en los dos sentidos. A lo más una por par."""
        if y in self.rules[x]:
            raise ValueError(f"ya hay una restricción entre {x} y {y}")
        self.rules[x][y] = allowed
        self.rules[y][x] = lambda b, a: allowed(a, b)


def different(a: Value, b: Value) -> bool:
    return a != b


def coloring(nodes: Iterable[Variable], edges: Iterable[tuple[Variable, Variable]], colors: Iterable[Value]) -> CSP:
    """Dos vecinos no llevan el mismo color."""
    csp = CSP({x: list(colors) for x in nodes})
    for x, y in edges:
        csp.add(x, y, different)
    return csp


def satisfied(csp: CSP, solution: dict) -> bool:
    return set(solution) == set(csp.domains) and all(
        solution[x] in csp.domains[x] and all(rule(solution[x], solution[y]) for y, rule in csp.rules[x].items())
        for x in csp.domains)


@dataclass
class Outcome:
    """`assignments` cuenta cada vez que una variable recibe un valor compatible con lo ya asignado."""

    solution: dict | None = None
    assignments: int = 0
    finished: bool = True


class LimitReached(Exception):
    pass


def backtrack(csp: CSP, forward: bool = False, mrv: bool = False, lcv: bool = False,
              limit: int | None = None, trace: Callable | None = None) -> Outcome:
    """Backtracking. `forward` activa forward checking; `mrv` y `lcv` eligen el orden y lo necesitan.

    Sin `mrv`, las variables van en el orden en que se declararon. Si se pasa de
    `limit` asignaciones, se rinde y lo dice en `finished`.
    """
    if (mrv or lcv) and not forward:
        raise ValueError("mrv y lcv miran los dominios que recorta forward checking")
    domains = dict(csp.domains)
    assigned: dict = {}
    out = Outcome()
    note = trace or (lambda *event: None)

    def free_neighbors(x):
        return [y for y in csp.rules[x] if y not in assigned]

    def choose():
        rest = [x for x in domains if x not in assigned]
        if not mrv:
            return rest[0]
        # Menos valores; entre iguales, la que tiene más vecinas sin asignar.
        return min(rest, key=lambda x: (len(domains[x]), -len(free_neighbors(x))))

    def order(x):
        if not lcv:
            return domains[x]
        lost = lambda a: sum(not csp.rules[x][y](a, b) for y in free_neighbors(x) for b in domains[y])
        return sorted(domains[x], key=lost)

    def prune(x, a, saved):
        """Recorta los dominios de las vecinas. Anota los anteriores en `saved`. Falso si alguno queda vacío."""
        for y in free_neighbors(x):
            keep = [b for b in domains[y] if csp.rules[x][y](a, b)]
            if len(keep) < len(domains[y]):
                saved.append((y, domains[y]))
                domains[y] = keep
                if not keep:
                    return False
        return True

    def solve() -> bool:
        if len(assigned) == len(domains):
            return True
        x = choose()
        for a in order(x):
            if not forward and any(y in assigned and not rule(a, assigned[y]) for y, rule in csp.rules[x].items()):
                continue
            if out.assignments == limit:
                raise LimitReached
            assigned[x] = a
            out.assignments += 1
            saved: list = []
            ok = not forward or prune(x, a, saved)
            note("asigna" if ok else "falla", x, a, dict(domains), dict(assigned))
            if ok and solve():
                return True
            del assigned[x]
            for y, before in saved:
                domains[y] = before  # sin esto, lo recortado seguiría faltando en las otras ramas
            note("deshace", x, a, dict(domains), dict(assigned))
        return False

    try:
        if solve():
            out.solution = dict(assigned)
    except LimitReached:
        out.finished = False
    return out


def ac3(csp: CSP, trace: Callable | None = None) -> tuple[dict | None, int]:
    """Consistencia de arcos. Devuelve (dominios recortados, arcos revisados).

    Los dominios son None si alguno queda vacío: entonces no hay solución.
    """
    domains = dict(csp.domains)
    queue = deque((x, y) for x in csp.domains for y in csp.rules[x])
    waiting = set(queue)
    revisions = 0
    while queue:
        x, y = queue.popleft()
        waiting.discard((x, y))
        revisions += 1
        rule = csp.rules[x][y]
        keep = [a for a in domains[x] if any(rule(a, b) for b in domains[y])]
        lost = [a for a in domains[x] if a not in keep]
        if lost:
            domains[x] = keep
            for z in csp.rules[x]:
                if z != y and (z, x) not in waiting:
                    queue.append((z, x))
                    waiting.add((z, x))
        if trace:
            trace((x, y), lost, dict(domains), list(queue))
        if not keep:
            return None, revisions
    return domains, revisions
