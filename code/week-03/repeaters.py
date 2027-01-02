"""Canales separados por al menos 3: AC-3 con una regla que no es ni de orden ni de ser distintos."""

from csp import CSP, ac3


def apart(gap: int):
    return lambda a, b: abs(a - b) >= gap


def problem() -> CSP:
    """P y Q se interfieren, y Q y R también. R solo puede usar los canales 2 y 3."""
    csp = CSP({"P": [1, 2, 3, 4, 5, 6], "Q": [1, 2, 3, 4, 5, 6], "R": [2, 3]})
    csp.add("P", "Q", apart(3))
    csp.add("Q", "R", apart(3))
    return csp


def cycle(size: int) -> CSP:
    """X < Y < Z < X: no tiene solución, y AC-3 tarda en notarlo."""
    csp = CSP({x: list(range(1, size + 1)) for x in "XYZ"})
    csp.add("X", "Y", lambda a, b: a < b)
    csp.add("Y", "Z", lambda a, b: a < b)
    csp.add("Z", "X", lambda a, b: a < b)
    return csp


def show(arc, lost, domains, queue) -> None:
    text = "  ".join(f"{x}={{{','.join(map(str, d))}}}" for x, d in domains.items())
    print(f"{arc[0]}->{arc[1]}  quita {','.join(map(str, lost)) or '-':8} {text:32} cola: {' '.join(a + b for a, b in queue)}")


if __name__ == "__main__":
    ac3(problem(), show)
    print("\nX < Y < Z < X")
    for size in (5, 10, 20, 40):
        domains, revisions = ac3(cycle(size))
        print(f"dominios de {size:2}: {revisions:3} revisiones, {'sin solución' if domains is None else domains}")
