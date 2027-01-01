"""Planificación clásica: acciones con precondiciones y efectos, y A* hacia adelante."""

import heapq
from collections.abc import Callable, Iterable
from dataclasses import dataclass

INF = float("inf")
type State = frozenset[str]


@dataclass(frozen=True)
class Action:
    """Una acción ya concreta. Todo lo que pide es positivo: que un hecho sea cierto."""

    name: str
    pre: frozenset[str]
    add: frozenset[str]
    delete: frozenset[str] = frozenset()
    cost: float = 1


@dataclass(frozen=True)
class Problem:
    start: State
    goal: frozenset[str]
    actions: tuple[Action, ...]


@dataclass
class Plan:
    """`steps` es None si no hay plan."""

    steps: list[Action] | None
    cost: float
    expanded: int


type Heuristic = Callable[[State, Problem], float]


def applicable(state: State, action: Action) -> bool:
    return action.pre <= state


def result(state: State, action: Action) -> State:
    return (state - action.delete) | action.add


def execute(state: State, steps: Iterable[Action]) -> State:
    """El estado final. Lanza ValueError si una acción no se puede hacer."""
    for a in steps:
        if not applicable(state, a):
            raise ValueError(f"no se puede hacer {a.name}: falta {sorted(a.pre - state)}")
        state = result(state, a)
    return state


def h_zero(state: State, problem: Problem) -> float:
    return 0


def fact_costs(state: State, problem: Problem, combine: Callable) -> dict[str, float]:
    """Costo estimado de conseguir cada hecho si nada se borra.

    Un hecho del estado cuesta 0. Los demás, lo que cueste la acción más barata
    que los agrega: la acción más `combine` de los costos de lo que pide.
    """
    cost = dict.fromkeys(state, 0)
    changed = True
    while changed:
        changed = False
        for a in problem.actions:
            if all(p in cost for p in a.pre):
                total = a.cost + combine((cost[p] for p in a.pre))
                for fact in a.add:
                    if total < cost.get(fact, INF):
                        cost[fact] = total
                        changed = True
    return cost


def h_max(state: State, problem: Problem) -> float:
    """La meta más cara por separado. Admisible y consistente."""
    cost = fact_costs(state, problem, lambda xs: max(xs, default=0))
    return max((cost.get(g, INF) for g in problem.goal), default=0)


def h_add(state: State, problem: Problem) -> float:
    """La suma de las metas por separado. Informa más, pero NO es admisible."""
    cost = fact_costs(state, problem, sum)
    return sum(cost.get(g, INF) for g in problem.goal)


def relax(problem: Problem) -> Problem:
    """El mismo problema sin lo que se borra."""
    return Problem(problem.start, problem.goal,
                   tuple(Action(a.name, a.pre, a.add, frozenset(), a.cost) for a in problem.actions))


def h_plus(state: State, problem: Problem) -> float:
    """El costo exacto del problema relajado. Admisible, y caro de calcular."""
    relaxed = relax(problem)
    return astar(Problem(state, problem.goal, relaxed.actions), h_max).cost


def astar(problem: Problem, h: Heuristic = h_zero) -> Plan:
    """A* sobre estados. Si encuentra un camino mejor a un estado, lo vuelve a abrir."""
    order = expanded = 0
    first = h(problem.start, problem)
    frontier = [(first, order, 0, problem.start)]
    best, parent, guess = {problem.start: 0}, {problem.start: None}, {problem.start: first}
    while frontier:
        f, _, g, state = heapq.heappop(frontier)
        if g > best[state] or f == INF:
            continue
        expanded += 1
        if problem.goal <= state:
            steps = []
            while parent[state] is not None:
                state, action = parent[state]
                steps.append(action)
            return Plan(steps[::-1], g, expanded)
        for a in problem.actions:
            if not applicable(state, a):
                continue
            child, total = result(state, a), g + a.cost
            if total < best.get(child, INF):
                best[child], parent[child] = total, (state, a)
                if child not in guess:
                    guess[child] = h(child, problem)
                order += 1
                heapq.heappush(frontier, (total + guess[child], order, total, child))
    return Plan(None, INF, expanded)
