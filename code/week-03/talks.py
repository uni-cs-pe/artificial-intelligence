"""Tres charlas en orden: AC-3 seguido a mano, arco por arco."""

from csp import CSP, ac3


def problem(hours: int = 4) -> CSP:
    """A termina antes de que empiece B, y B antes de que empiece C. Cada una dura una hora."""
    csp = CSP({x: list(range(1, hours + 1)) for x in "ABC"})
    csp.add("A", "B", lambda a, b: a < b)
    csp.add("B", "C", lambda b, c: b < c)
    return csp


def triangle() -> CSP:
    """Tres variables, dos valores y todas distintas: consistente por arcos y sin solución."""
    csp = CSP({x: [1, 2] for x in "ABC"})
    for x, y in ("AB", "BC", "AC"):
        csp.add(x, y, lambda a, b: a != b)
    return csp


def show(arc, lost, domains, queue) -> None:
    text = "  ".join(f"{x}={{{','.join(map(str, d))}}}" for x, d in domains.items())
    print(f"{arc[0]}->{arc[1]}  quita {','.join(map(str, lost)) or '-':4} {text}   cola: {' '.join(a + b for a, b in queue)}")


if __name__ == "__main__":
    for hours in (4, 3, 2):
        print(f"Con {hours} horas")
        domains, revisions = ac3(problem(hours), show if hours == 4 else None)
        print("Queda:", domains, "revisiones:", revisions)
    print("Tres distintas con dos valores:", ac3(triangle())[0])
