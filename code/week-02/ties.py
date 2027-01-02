"""Una heurística dominada que expande menos: los empates en f = C* pueden ser muchos.

La ruta buena es S-P-G, de costo 3. De X salen calles sin salida de costo total 3.
"""

from astar import astar

WEAK = {"S": 0, "P": 1, "X": 1.5, "G": 0}
STRONG = {"S": 0, "P": 2, "X": 1.5, "G": 0}  # domina a WEAK: solo cambia P


def graph(dead_ends: int) -> dict:
    ends = [f"c{i}" for i in range(dead_ends)]
    return {"S": [("P", 1), ("X", 1)], "P": [("G", 2)], "X": [(c, 2) for c in ends], "G": [], **{c: [] for c in ends}}


def expanded(h: dict, dead_ends: int) -> int:
    return len(astar("S", lambda s: s == "G", graph(dead_ends).get, lambda s: h.get(s, 0)).expanded)


if __name__ == "__main__":
    for n in (10, 100):
        print(f"{n} calles sin salida: la débil expande {expanded(WEAK, n)}; la que domina, {expanded(STRONG, n)}")
