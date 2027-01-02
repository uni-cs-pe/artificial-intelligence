"""Cuatro exámenes en tres turnos: un ejemplo en el que forward checking sí ahorra, y por qué."""

from csp import CSP, backtrack, different

TURNS = {"Física": [1, 2], "Cálculo": [1, 2, 3], "Inglés": [1, 2, 3], "Química": [1, 2]}
CLASHES = [("Física", "Cálculo"), ("Física", "Química"), ("Cálculo", "Química")]
METHODS = {"Backtracking": {}, "Forward checking": {"forward": True}, "  con MRV": {"forward": True, "mrv": True}}


def problem(order=tuple(TURNS), free: int = 1) -> CSP:
    """`free` es el número de cursos que no chocan con nadie: Inglés y otros iguales, en su lugar."""
    domains: dict = {}
    for x in order:
        if x == "Inglés":
            domains |= {f"Inglés{i or ''}": TURNS[x] for i in range(free)}
        else:
            domains[x] = TURNS[x]
    csp = CSP(domains)
    for x, y in CLASHES:
        csp.add(x, y, different)
    return csp


def events(csp: CSP, **options) -> list[tuple]:
    out: list = []
    backtrack(csp, trace=lambda event, x, a, domains, assigned: out.append((event, x, a, domains, assigned)), **options)
    return out


if __name__ == "__main__":
    for name, options in list(METHODS.items())[:2]:
        path = [f"{x[0]}{a}" + ("x" if event == "falla" else "") for event, x, a, _, _ in events(problem(), **options)
                if event != "deshace"]
        print(f"{name:17} {' '.join(path)}")
    print("\nAsignaciones según cuántos cursos sin choques hay en medio")
    print(f"{'cursos libres':17}" + "".join(f"{free:8}" for free in (0, 1, 2, 4, 6, 8)))
    for name, options in METHODS.items():
        print(f"{name:17}" + "".join(f"{backtrack(problem(free=f), **options).assignments:8}" for f in (0, 1, 2, 4, 6, 8)))
    print("\nSi Cálculo va primero")
    first = problem(("Cálculo", "Física", "Química", "Inglés"))
    for name, options in (("sin LCV", {}), ("con LCV", {"lcv": True})):
        out = backtrack(first, forward=True, **options)
        print(f"{name}: {out.assignments} asignaciones, {out.solution}")
