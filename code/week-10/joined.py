"""Qué variables quedan juntas al eliminar: un sector, seis calles y tres accesos. Solo importan los tamaños."""

from factors import Work, variable_elimination
from growth import cost, grid, random_tables
from network import Network

STREETS = [f"c{i}" for i in range(1, 7)]
ACCESS = random_tables({"sector": ()} | {c: ("sector",) for c in STREETS}
                       | {f"acceso{i}": (f"c{2 * i - 1}", f"c{2 * i}") for i in (1, 2, 3)})
SEEN = {"acceso1": True, "acceso2": False, "acceso3": True}
ENDS_FIRST = ["c3", "c4", "c5", "c6", "sector", "c2"]
CENTER_FIRST = ["sector", "c3", "c4", "c5", "c6", "c2"]


def follow(order: list[str]) -> tuple[float, Work]:
    work = Work()
    return variable_elimination(ACCESS, "c1", SEEN, order, work), work


def corner(side: int, x: str = "c33") -> Work:
    """P(x) en una cuadrícula de ese lado, fila por fila."""
    net: Network = grid(side)
    return cost(net, x, [v for v in net.names if v != x])


def main() -> None:
    for title, order in (("Primero las calles", ENDS_FIRST), ("Primero el sector", CENTER_FIRST)):
        p, work = follow(order)
        print(f"{title}: P(c1 | accesos) = {p:.4f}, productos {work.products}")
        for v, names in work.steps:
            print(f"   {v:7} {2 ** len(names):4} filas: {', '.join(sorted(names))}")
    print("\nP(c33), sin evidencia, fila por fila")
    for side in (10, 4):
        w = corner(side)
        print(f"   cuadrícula de {side:2} x {side:2}: productos {w.products:7,}  factor mayor {w.biggest:5,}")


if __name__ == "__main__":
    main()
