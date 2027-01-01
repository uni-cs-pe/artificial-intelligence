"""Búsqueda no informada: BFS, DFS, costo uniforme y profundización iterativa.

Un problema se describe con tres cosas: el estado inicial, una función que dice
si un estado es meta y otra que da los sucesores con su costo. Nunca se pide el
grafo entero: se genera al explorar.
"""

import heapq
from collections import deque
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field

type State = Hashable
type Successors = Callable[[State], list[tuple[State, float]]]


@dataclass
class Result:
    """Lo que devuelve una búsqueda. `path` es None si no hay solución."""

    path: list | None
    cost: float
    expanded: list = field(default_factory=list)
    max_frontier: int = 0


def rebuild(parent: dict, state: State) -> list:
    """Sigue los padres desde la meta hasta el inicio y da vuelta la lista."""
    path = [state]
    while parent[state] is not None:
        state = parent[state]
        path.append(state)
    return path[::-1]


def path_cost(successors: Successors, path: list) -> float:
    return sum(dict(successors(a))[b] for a, b in zip(path, path[1:]))


def bfs(start: State, is_goal: Callable[[State], bool], successors: Successors) -> Result:
    """Búsqueda en amplitud: la frontera es una cola. Minimiza el número de pasos."""
    frontier = deque([start])
    parent = {start: None}
    result = Result(None, float("inf"), max_frontier=1)
    while frontier:
        state = frontier.popleft()
        result.expanded.append(state)
        if is_goal(state):
            result.path = rebuild(parent, state)
            result.cost = path_cost(successors, result.path)
            return result
        for child, _ in successors(state):
            if child not in parent:
                parent[child] = state
                frontier.append(child)
        result.max_frontier = max(result.max_frontier, len(frontier))
    return result


def dfs(start: State, is_goal: Callable[[State], bool], successors: Successors) -> Result:
    """Búsqueda en profundidad: la frontera es una pila. No minimiza nada."""
    frontier = [(start, None)]
    parent = {}
    result = Result(None, float("inf"), max_frontier=1)
    while frontier:
        state, came_from = frontier.pop()
        if state in parent:
            continue
        parent[state] = came_from
        result.expanded.append(state)
        if is_goal(state):
            result.path = rebuild(parent, state)
            result.cost = path_cost(successors, result.path)
            return result
        # Al revés: así sale primero de la pila el primer sucesor.
        for child, _ in reversed(successors(state)):
            if child not in parent:
                frontier.append((child, state))
        result.max_frontier = max(result.max_frontier, len(frontier))
    return result


def uniform_cost(start: State, is_goal: Callable[[State], bool], successors: Successors) -> Result:
    """Costo uniforme: la frontera es una cola de prioridad por costo acumulado."""
    order = 0  # desempata: entre costos iguales sale el que entró primero
    frontier = [(0.0, order, start)]
    parent, best = {start: None}, {start: 0.0}
    closed = set()
    result = Result(None, float("inf"), max_frontier=1)
    while frontier:
        cost, _, state = heapq.heappop(frontier)
        if state in closed:
            continue  # una copia vieja, con un costo que ya se mejoró
        closed.add(state)
        result.expanded.append(state)
        if is_goal(state):  # al sacarlo, no al generarlo
            result.path, result.cost = rebuild(parent, state), cost
            return result
        for child, step in successors(state):
            total = cost + step
            if total < best.get(child, float("inf")):
                best[child], parent[child] = total, state
                order += 1
                heapq.heappush(frontier, (total, order, child))
        result.max_frontier = max(result.max_frontier, len(frontier))
    return result


def iterative_deepening(start: State, is_goal: Callable[[State], bool], successors: Successors, limit: int = 50) -> Result:
    """DFS con límite 0, 1, 2... Encuentra el camino con menos pasos, como BFS,
    guardando solo el camino actual."""
    result = Result(None, float("inf"))

    def visit(path: list, depth: int) -> bool:
        result.expanded.append(path[-1])
        result.max_frontier = max(result.max_frontier, len(path))
        if is_goal(path[-1]):
            return True
        if depth == 0:
            return False
        for child, _ in successors(path[-1]):
            if child not in path:
                path.append(child)
                if visit(path, depth - 1):
                    return True
                path.pop()
        return False

    for depth in range(limit + 1):
        path = [start]
        if visit(path, depth):
            result.path, result.cost = path, path_cost(successors, path)
            return result
    return result
