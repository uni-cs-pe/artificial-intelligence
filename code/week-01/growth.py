"""Cuántos nodos generan BFS y la profundización iterativa en un árbol uniforme.

BFS comprueba aquí la meta al generarla, así que no pasa de la capa d."""


def bfs_nodes(b: int, d: int) -> int:
    return sum(b**i for i in range(d + 1))


def deepening_nodes(b: int, d: int) -> int:
    """El nivel i se vuelve a generar en cada una de las d + 1 - i pasadas que llegan a él."""
    return sum((d + 1 - i) * b**i for i in range(d + 1))


if __name__ == "__main__":
    print(f"{'b':>3} {'d':>3} {'BFS':>16} {'profundización':>16} {'razón':>6}")
    for b, d in ((2, 10), (3, 10), (10, 5), (10, 10)):
        x, y = bfs_nodes(b, d), deepening_nodes(b, d)
        print(f"{b:3} {d:3} {x:16,} {y:16,} {y / x:6.2f}")
