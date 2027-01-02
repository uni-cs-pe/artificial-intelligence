"""Un CSP cuyo grafo es un árbol: dos pasadas y ningún retroceso."""

from collections.abc import Callable

from csp import CSP
from repeaters import apart

PARENT = {"B": "A", "C": "A", "D": "C", "E": "C"}


def problem() -> CSP:
    """Cinco repetidoras en árbol. Las que están unidas usan canales separados por al menos 2."""
    csp = CSP({"A": [1, 2, 3, 4], "B": [2, 3], "C": [1, 2, 3, 4], "D": [3], "E": [1, 2, 3, 4]})
    for child, parent in PARENT.items():
        csp.add(parent, child, apart(2))
    return csp


def solve_tree(csp: CSP, parent: dict, trace: Callable | None = None) -> dict | None:
    """`parent[x]` es el padre de x, y los padres se declaran antes que sus hijos."""
    domains = dict(csp.domains)
    note = trace or (lambda *event: None)
    for x in reversed([x for x in domains if x in parent]):
        p = parent[x]
        keep = [a for a in domains[p] if any(csp.rules[p][x](a, b) for b in domains[x])]
        lost = [a for a in domains[p] if a not in keep]
        domains[p] = keep
        note("sube", p, x, lost, dict(domains), {})
        if not keep:
            return None
    if not all(domains.values()):
        return None
    solution: dict = {}
    for x, values in domains.items():
        p = parent.get(x)
        solution[x] = next(a for a in values if p is None or csp.rules[p][x](solution[p], a))
        note("baja", p, x, [], dict(domains), dict(solution))
    return solution


def show(event, p, x, lost, domains, solution) -> None:
    if event == "sube":
        print(f"{p} -> {x}: {p} pierde {','.join(map(str, lost)) or '-'} y queda {{{','.join(map(str, domains[p]))}}}")
    else:
        print(f"{x} = {solution[x]}" + (f", compatible con {p} = {solution[p]}" if p else ", la raíz"))


if __name__ == "__main__":
    solve_tree(problem(), PARENT, show)
