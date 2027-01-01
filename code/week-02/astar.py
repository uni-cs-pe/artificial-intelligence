"""A* y la búsqueda voraz, con el mismo formato de problema de la semana 1.

Se agrega una función `h(estado)`: una estimación, nunca negativa, de lo que
cuesta llegar desde ahí hasta la meta más cercana.
"""

import heapq
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field

type State = Hashable
type Successors = Callable[[State], list[tuple[State, float]]]
type Heuristic = Callable[[State], float]


@dataclass
class Result:
    """Lo que devuelve una búsqueda. `path` es None si no hay solución.

    Un estado que se reabre aparece más de una vez en `expanded`.
    """

    path: list | None
    cost: float
    expanded: list = field(default_factory=list)
    max_frontier: int = 0


def zero(state: State) -> float:
    """La heurística que no sabe nada. Con ella, A* es costo uniforme."""
    return 0.0


def rebuild(parent: dict, state: State) -> list:
    path = [state]
    while parent[state] is not None:
        state = parent[state]
        path.append(state)
    return path[::-1]


def astar(start: State, is_goal: Callable[[State], bool], successors: Successors, h: Heuristic,
          weight: float = 1.0, reopen: bool = True) -> Result:
    """Saca el estado de menor g + weight * h. Entre iguales, el de menor h y luego el más antiguo.

    Con `reopen=False` un estado ya expandido no vuelve a la frontera, aunque
    aparezca un camino mejor hasta él. Solo es correcto si h es consistente.
    """
    order = 0
    estimate = h(start)
    frontier = [(weight * estimate, estimate, order, 0.0, start)]
    parent, best = {start: None}, {start: 0.0}
    closed = set()
    result = Result(None, float("inf"), max_frontier=1)
    while frontier:
        _, _, _, cost, state = heapq.heappop(frontier)
        if cost > best[state] or (not reopen and state in closed):
            continue  # una copia vieja, con un costo que ya se mejoró
        closed.add(state)
        result.expanded.append(state)
        if is_goal(state):  # al sacarlo, no al generarlo
            result.path, result.cost = rebuild(parent, state), cost
            return result
        for child, step in successors(state):
            total = cost + step
            if not reopen and child in closed:
                continue
            if total < best.get(child, float("inf")):
                best[child], parent[child] = total, state
                order += 1
                estimate = h(child)
                heapq.heappush(frontier, (total + weight * estimate, estimate, order, total, child))
        result.max_frontier = max(result.max_frontier, len(frontier))
    return result


def greedy(start: State, is_goal: Callable[[State], bool], successors: Successors, h: Heuristic) -> Result:
    """Voraz: saca el estado que parece más cercano a la meta. No mira lo ya gastado."""
    order = 0
    frontier = [(h(start), order, start)]
    parent, cost = {start: None}, {start: 0.0}
    result = Result(None, float("inf"), max_frontier=1)
    while frontier:
        _, _, state = heapq.heappop(frontier)
        result.expanded.append(state)
        if is_goal(state):
            result.path, result.cost = rebuild(parent, state), cost[state]
            return result
        for child, step in successors(state):
            if child not in parent:
                parent[child], cost[child] = state, cost[state] + step
                order += 1
                heapq.heappush(frontier, (h(child), order, child))
        result.max_frontier = max(result.max_frontier, len(frontier))
    return result
