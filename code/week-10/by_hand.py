"""La consulta que se elimina a mano en el capítulo: P(fuga | alarma, llamada)."""

from factors import Work, multiply, node_factor, sum_out, variable_elimination
from gas import GAS, SEEN
from network import query


def show(title: str, f) -> None:
    cells = "   ".join("".join(n[:2] + ("+" if v else "-") + " " for n, v in zip(f.names, row)) + f"{p:.5f}"
                       for row, p in f.rows.items())
    print(f"{title:18} {cells}")


def steps() -> dict:
    """Los factores intermedios, con el orden rotura, replica."""
    f = {x: node_factor(GAS, x, SEEN) for x in GAS.names}
    g1 = sum_out(multiply(f["rotura"], f["fuga"]), "rotura")
    g2 = sum_out(multiply(multiply(f["replica"], f["alarma"]), g1), "replica")
    return {**f, "g1": g1, "g2": g2, "last": multiply(g2, f["llamada"])}


def main() -> None:
    s = steps()
    show("g1(replica, fuga)", s["g1"])
    show("g2(fuga)", s["g2"])
    show("g2 por llamada", s["last"])
    yes, no = s["last"].rows[(True,)], s["last"].rows[(False,)]
    print(f"P(alarma, llamada) = {yes + no:.5f}")
    print(f"P(fuga | alarma, llamada) = {yes / (yes + no):.4f}")
    print(f"Con la conjunta completa:   {query(GAS, 'fuga', SEEN):.4f}")
    for order in (["rotura", "replica"], ["replica", "rotura"]):
        work = Work()
        p = variable_elimination(GAS, "fuga", SEEN, order, work)
        print(f"orden {', '.join(order):16} P = {p:.4f}  productos {work.products:2}  factor mayor {work.biggest} filas")


if __name__ == "__main__":
    main()
