"""La misma distribución escrita con dos órdenes de variables."""

import itertools

from gas import GAS
from network import Network, joint_table


def total(table, fixed: dict[str, bool]) -> float:
    return sum(p for w, p in table if all(w[v] == value for v, value in fixed.items()))


def row_probability(table, x: str, fixed: dict[str, bool]) -> float:
    z = total(table, fixed)
    return total(table, {**fixed, x: True}) / z


def screens(table, x: str, chosen: tuple[str, ...], before: list[str]) -> bool:
    """¿Dados los `chosen`, los demás anteriores ya no dicen nada de x?"""
    for values in itertools.product([True, False], repeat=len(before)):
        full = dict(zip(before, values))
        part = {v: full[v] for v in chosen}
        if abs(row_probability(table, x, full) - row_probability(table, x, part)) > 1e-9:
            return False
    return True


def build(net: Network, order: list[str]) -> Network:
    """La red con menos padres que representa la misma conjunta con ese orden.

    Pide que ningún mundo tenga probabilidad cero.
    """
    table = joint_table(net)
    parents, cpt = {}, {}
    for i, x in enumerate(order):
        before = order[:i]
        options = (c for k in range(i + 1) for c in itertools.combinations(before, k))
        parents[x] = next(c for c in options if screens(table, x, c, before))
        cpt[x] = {row: row_probability(table, x, dict(zip(parents[x], row)))
                  for row in itertools.product([True, False], repeat=len(parents[x]))}
    return Network(parents, cpt)


ORDERS = [["replica", "rotura", "fuga", "alarma", "llamada"],
          ["llamada", "alarma", "fuga", "rotura", "replica"],
          ["llamada", "alarma", "replica", "rotura", "fuga"]]


def main() -> None:
    for order in ORDERS:
        net = build(GAS, order)
        print(f"{net.size()} números:")
        for x in net.names:
            print(f"   {x:8} padres: {', '.join(net.parents[x]) or '-'}")


if __name__ == "__main__":
    main()
