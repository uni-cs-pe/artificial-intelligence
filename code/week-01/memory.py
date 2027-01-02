"""Cuánto guarda cada búsqueda: la frontera en un árbol y los bytes por estado."""

import time
import tracemalloc
from collections import deque

from tree import grid


def frontier_trace(b: int, d: int, last_in: bool) -> list[tuple[str, tuple]]:
    """Recorre entero un árbol uniforme sin recordar lo visitado. Cada nodo es la cadena
    de ramas tomadas. Devuelve, por paso, el nodo que sale y la frontera que queda."""
    frontier, trace = deque([""]), []
    while frontier:
        node = frontier.pop() if last_in else frontier.popleft()
        if len(node) < d:
            children = [node + str(i) for i in range(b)]
            frontier.extend(reversed(children) if last_in else children)
        trace.append((node, tuple(frontier)))
    return trace


def largest_frontier(b: int, d: int, last_in: bool) -> int:
    """Lo mismo, guardando solo la profundidad de cada nodo, para árboles grandes."""
    frontier, largest = deque([0]), 1
    while frontier:
        depth = frontier.pop() if last_in else frontier.popleft()
        if depth < d:
            frontier.extend([depth + 1] * b)
        largest = max(largest, len(frontier))
    return largest


def fill(n: int) -> int:
    """Una BFS en la cuadrícula sin borde que se detiene al descubrir n estados."""
    start = (0, 0)
    frontier, parent = deque([start]), {start: None}
    while len(parent) < n:
        state = frontier.popleft()
        for child, _ in grid(state):
            if child not in parent:
                parent[child] = state
                frontier.append(child)
    return len(parent)


def bytes_per_state(n: int = 200_000) -> float:
    tracemalloc.start()
    found = fill(n)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / found


def states_per_second(n: int = 200_000, runs: int = 5) -> float:
    best = float("inf")
    for _ in range(runs):
        begin = time.perf_counter()
        fill(n)
        best = min(best, time.perf_counter() - begin)
    return n / best


def main() -> None:
    print("Frontera más grande al recorrer un árbol entero")
    print(f"{'b':>3} {'d':>3} {'BFS':>10} {'DFS':>5}")
    for b, d in ((2, 3), (2, 10), (3, 8), (10, 6)):
        print(f"{b:3} {d:3} {largest_frontier(b, d, False):10,} {largest_frontier(b, d, True):5}")
    print(f"\nBFS en la cuadrícula: {bytes_per_state():.0f} bytes por estado descubierto")
    print(f"Estados descubiertos por segundo: {states_per_second() / 1e6:.1f} millones")


if __name__ == "__main__":
    main()
