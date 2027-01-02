"""DPLL que aprende: de cada conflicto sale una cláusula nueva, y se vuelve a la culpable."""

from dataclasses import dataclass, field

from logic import Clause, negate, show
from sat import Stats, dpll


@dataclass
class Learned:
    model: set[str] | None = None
    conflicts: int = 0
    learned: list[Clause] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)


def propagate(clauses: list[Clause], level: dict[str, int], why: dict[str, Clause | None], now: int) -> Clause | None:
    """Da valor a todo lo obligatorio. Devuelve una cláusula incumplida, si aparece."""
    changed = True
    while changed:
        changed = False
        for c in clauses:
            if any(x in level for x in c):
                continue
            free = [x for x in c if negate(x) not in level]
            if not free:
                return c
            if len(free) == 1:
                level[free[0]], why[free[0]] = now, c
                changed = True
    return None


def decisions_behind(broken: Clause, why: dict[str, Clause | None]) -> Clause:
    """Retrocede por las razones hasta que solo queden decisiones, y las niega."""
    pending, seen, guilty = [negate(x) for x in broken], set(), set()
    while pending:
        x = pending.pop()
        if x in seen:
            continue
        seen.add(x)
        if why[x] is None:
            guilty.add(negate(x))
        else:
            pending += [negate(y) for y in why[x] if y != x]
    return frozenset(guilty)


def learn(clauses: list[Clause]) -> Learned:
    """Decide como dpll, por orden alfabético, pero agrega una cláusula por conflicto."""
    clauses, out = list(clauses), Learned()
    names = sorted({x.lstrip("-") for c in clauses for x in c})
    level, why, now = {}, {}, 0          # literal verdadero -> nivel y cláusula que lo obligó
    while True:
        broken = propagate(clauses, level, why, now)
        if broken is None:
            symbol = next((s for s in names if s not in level and negate(s) not in level), None)
            out.trace.append({"level": dict(level)})
            if symbol is None:
                out.model = set(level)
                return out
            now += 1
            level[symbol], why[symbol] = now, None
            continue
        out.conflicts += 1
        if now == 0:
            return out
        new = decisions_behind(broken, why)
        out.learned.append(new)
        out.trace.append({"level": dict(level), "broken": broken, "new": new})
        clauses.append(new)
        # Volver al segundo nivel más alto de la cláusula: ahí quedó con un solo literal libre.
        levels = sorted((level[negate(x)] for x in new), reverse=True)
        now = levels[1] if len(levels) > 1 else 0
        for x in [x for x in level if level[x] > now]:
            del level[x], why[x]


def alarm(others: int = 1) -> list[Clause]:
    """a: el programa de alarmas. d: cuál de dos bases de datos. En medio, `others` pares que no importan."""
    middle = [f"b{i} c{i};-b{i} -c{i}" for i in range(1, others + 1)]
    text = ";".join(["a b1", *middle, "-d e;-d f;-a -e -f;d g;d h;-a -g -h"])
    return [frozenset(c.split()) for c in text.split(";")]


def conflicts_of_dpll(clauses: list[Clause]) -> int:
    stats = Stats()
    dpll(clauses, stats=stats)
    return sum(rule == "conflicto" for rule, _, _ in stats.trace)


def main() -> None:
    found = learn(alarm())
    for step in found.trace:
        true = "; ".join(f"{show([x])} ({n})" for x, n in step["level"].items())
        print("Verdaderos, con su nivel:", true or "ninguno")
        if "new" in step:
            print(f"   se incumple {show(step['broken'])}; se aprende: {show(step['new'])}")
    print("\nConflictos según cuántos pares sin relación hay en medio")
    sizes = (1, 2, 4, 6, 8)
    print(f"{'pares':16}" + "".join(f"{k:6}" for k in sizes))
    print(f"{'DPLL':16}" + "".join(f"{conflicts_of_dpll(alarm(k)):6}" for k in sizes))
    print(f"{'aprendiendo':16}" + "".join(f"{learn(alarm(k)).conflicts:6}" for k in sizes))


if __name__ == "__main__":
    main()
