"""Los ejercicios resueltos 1 y 2 del capítulo. El 3 está en weighted.py."""

from astar import astar, zero
from astar_trace import show, steps

# Resuelto 1: un grafo con una esquina que mejora dos veces.
GRAPH = {
    "S": [("A", 4), ("B", 2), ("C", 9)],
    "A": [("C", 2), ("D", 7)],
    "B": [("A", 1), ("E", 7)],
    "C": [("D", 3)],
    "D": [("G", 6)],
    "E": [("G", 6)],
    "G": [],
}
H = {"S": 9, "A": 8, "B": 9, "C": 7, "D": 4, "E": 5, "G": 0}

# Resuelto 2: los dos camiones de la semana 1, en la calle 1-2-3-4 con un espacio P junto a 2.
LANE = {1: [2], 2: [1, 3, "P"], 3: [2, 4], 4: [3], "P": [2]}
TO_4 = {1: 3, 2: 2, 3: 1, 4: 0, "P": 3}
TO_1 = {1: 0, 2: 1, 3: 2, 4: 3, "P": 2}


def two_trucks(state):
    """En cada turno, cada camión avanza o espera. No comparten lugar ni se cruzan."""
    a, b = state
    options = [(x, y) for x in [a, *LANE[a]] for y in [b, *LANE[b]]]
    return [((x, y), 1) for x, y in options if x != y and (x, y) != (b, a) and (x, y) != state]


def ghosts(state) -> int:
    """Turnos que harían falta si los camiones pudieran atravesarse."""
    return max(TO_4[state[0]], TO_1[state[1]])


def true_cost(state) -> float:
    return astar(state, lambda s: s == (4, 1), two_trucks, zero).cost


if __name__ == "__main__":
    print("Resuelto 1")
    show(steps(GRAPH, H))
    for name, h in (("Costo uniforme", zero), ("A*", H.get)):
        r = astar("S", lambda s: s == "G", GRAPH.get, h)
        print(f"{name}: {'-'.join(r.path)}, costo {r.cost:g}, expande {' '.join(r.expanded)}")
    print("Resuelto 2")
    for name, h in (("h = 0", zero), ("fantasmas", ghosts)):
        r = astar((1, 4), lambda s: s == (4, 1), two_trucks, h)
        print(f"{name}: h al inicio {h((1, 4)):g}, turnos {r.cost:g}, expande {len(r.expanded)}")
    print("  la suma al inicio daría", TO_4[1] + TO_1[4])
