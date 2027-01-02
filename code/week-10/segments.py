"""La misma ruta, tramo por tramo: qué se cree de cada uno y hasta dónde se cree poder llegar."""

import numpy as np

from factors import variable_elimination
from route import SEED, case, route_network


def backwards(n: int, stop: int) -> list[str]:
    """Del último tramo hacia atrás, a_j y b_j juntos: eliminar antes todas las a dejaría las b en un solo factor."""
    return [v for j in range(n, stop, -1) for v in (f"a{j}", f"b{j}")]


def reach_order(n: int, i: int) -> list[str]:
    """Para preguntar por a_i: lo que viene después primero, y el sector al final."""
    return backwards(n, i) + [v for j in range(1, i + 1) for v in ([f"b{j}"] + ([f"a{j - 1}"] if j > 1 else []))] + ["golpeado"]


def segment_order(n: int, i: int) -> list[str]:
    return [v for v in backwards(n, 0) if v != f"b{i}"] + ["golpeado"]


def beliefs(reports: list[bool]) -> tuple[list[float], list[float]]:
    """(P(tramo i bloqueado | reportes), P(abierta hasta el tramo i | reportes))."""
    n = len(reports)
    net, evidence = route_network(n), {f"r{i}": r for i, r in enumerate(reports, 1)}
    return ([variable_elimination(net, f"b{i}", evidence, segment_order(n, i)) for i in range(1, n + 1)],
            [variable_elimination(net, f"a{i}", evidence, reach_order(n, i)) for i in range(1, n + 1)])


def main() -> None:
    blocked, reports = case(SEED)
    each, upto = beliefs(reports)
    print("tramo  reporte     P(bloqueado)  P(abierta hasta aquí)  de verdad")
    for i, (b, r, p, q) in enumerate(zip(blocked, reports, each, upto), 1):
        print(f"{i:5}  {'bloqueado' if r else 'libre':9} {p:14.3f} {q:22.3f}  {'BLOQUEADO' if b else 'libre'}")
    print(f"Multiplicar las 18 por separado: {np.prod([1 - p for p in each]):.4f}   la red: {upto[-1]:.4f}")


if __name__ == "__main__":
    main()
