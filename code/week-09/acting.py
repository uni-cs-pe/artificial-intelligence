"""Ver un valor no es lo mismo que ponerlo: cortar las flechas que llegan a un nodo."""

from gas import GAS
from network import Network, query
from orders import ORDERS, build


def force(net: Network, x: str, value: bool) -> Network:
    """La red después de que alguien le pone a x ese valor: x deja de escuchar a sus padres."""
    return Network(net.parents | {x: ()}, net.cpt | {x: {(): float(value)}})


def main() -> None:
    backwards = build(GAS, ORDERS[1])
    print("P(fuga)                     red de causas  red al revés")
    for title, ask in (
        ("sin saber nada", lambda net: query(net, "fuga")),
        ("se ve que suena", lambda net: query(net, "fuga", {"alarma": True})),
        ("alguien la hace sonar", lambda net: query(force(net, "alarma", True), "fuga")),
    ):
        print(f"{title:28} {ask(GAS):12.3f} {ask(backwards):13.3f}")


if __name__ == "__main__":
    main()
