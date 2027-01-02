"""Los tres ejercicios resueltos del capítulo."""

import heapq

from search import bfs

# Resuelto 1: dos camiones en una calle angosta, 1-2-3-4, con un espacio P junto a 2.
LANE = {1: [2], 2: [1, 3, "P"], 3: [2, 4], 4: [3], "P": [2]}


def two_trucks(state):
    """En cada turno, cada camión avanza o espera. No comparten lugar ni se cruzan."""
    a, b = state
    options = [(x, y) for x in [a, *LANE[a]] for y in [b, *LANE[b]]]
    return [((x, y), 1) for x, y in options if x != y and (x, y) != (b, a) and (x, y) != state]


# Resuelto 2: costo uniforme con una esquina que mejora dos veces.
STREETS = {
    "S": [("A", 5), ("B", 1)],
    "A": [("C", 1), ("D", 4)],
    "B": [("A", 2), ("D", 9)],
    "C": [("D", 1), ("G", 9)],
    "D": [("G", 3)],
    "G": [],
}


def trace(graph, start, goal):
    """Costo uniforme que anota todo lo que sale del heap, también las copias viejas."""
    order, heap, best, closed, rows = 0, [(0, 0, start)], {start: 0}, set(), []
    while heap:
        cost, _, state = heapq.heappop(heap)
        old = state in closed
        closed.add(state)
        if not old and state != goal:
            for child, step in graph[state]:
                if cost + step < best.get(child, float("inf")):
                    best[child] = cost + step
                    order += 1
                    heapq.heappush(heap, (cost + step, order, child))
        rows.append((state, cost, old, [f"{n}:{c}" for c, _, n in sorted(heap)]))
        if state == goal:
            return rows, order + 1
    return rows, order + 1


# Resuelto 3: jarras de otros tamaños.
def jugs_of(small, large):
    def successors(state):
        a, b = state
        pour, back = min(a, large - b), min(b, small - a)
        options = [(small, b), (a, large), (0, b), (a, 0), (a - pour, b + pour), (a + back, b - back)]
        return [(s, 1) for s in dict.fromkeys(options) if s != state]
    return successors


def main() -> None:
    r = bfs((1, 4), lambda s: s == (4, 1), two_trucks)
    print("Camiones:", len(r.path) - 1, "turnos.", " -> ".join(f"{a},{b}" for a, b in r.path))
    print("Estados alcanzables:", len(bfs((1, 4), lambda s: False, two_trucks).expanded))

    rows, pushed = trace(STREETS, "S", "G")
    print("\nCosto uniforme. Entradas al heap:", pushed)
    for state, cost, old, heap in rows:
        print(f"  sale {state}:{cost}{' (copia vieja)' if old else '':15} quedan {' '.join(heap)}")

    everything = bfs((0, 0), lambda s: 5 in s, jugs_of(4, 6))
    print("\nJarras de 4 y 6, medir 5:", everything.path, "después de expandir", len(everything.expanded), "estados")
    print("Cantidades que aparecieron:", *sorted({x for s in everything.expanded for x in s}))


if __name__ == "__main__":
    main()
