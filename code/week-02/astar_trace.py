"""A* contado paso a paso: qué sale del heap, si era una copia vieja y qué queda."""

from dataclasses import dataclass
import heapq

import reopen
import small_graph


@dataclass(frozen=True)
class Step:
    """Una salida del heap. `heap` son las entradas que quedan, como (estado, g, prioridad)."""

    state: str
    g: float
    priority: float
    kind: str  # "expande", "reabre", "copia vieja" o "meta"
    heap: tuple


def steps(graph: dict, h: dict, start="S", goal="G", weight: float = 1, reopening: bool = True) -> list[Step]:
    """El mismo orden de `astar`: menor g + weight * h, luego menor h, luego el más antiguo."""
    order, heap = 0, [(weight * h[start], h[start], 0, 0, start)]
    best, closed, out = {start: 0}, set(), []
    while heap:
        priority, _, _, g, state = heapq.heappop(heap)
        if g > best[state] or (not reopening and state in closed):
            kind = "copia vieja"
        elif state == goal:
            kind = "meta"
        else:
            kind = "reabre" if state in closed else "expande"
            closed.add(state)
            for child, cost in graph[state]:
                if (reopening or child not in closed) and g + cost < best.get(child, float("inf")):
                    best[child] = g + cost
                    order += 1
                    heapq.heappush(heap, (g + cost + weight * h[child], h[child], order, g + cost, child))
        out.append(Step(state, g, priority, kind, tuple((s, c, f) for f, _, _, c, s in sorted(heap))))
        if kind == "meta":
            break
    return out


def show(run: list[Step]) -> None:
    for s in run:
        rest = "  ".join(f"{n} {f:g}" for n, _, f in s.heap) or "nada"
        print(f"  {s.state} con g = {s.g:g}, f = {s.priority:g}: {s.kind:12} quedan {rest}")


def along(path: str, graph: dict, h: dict) -> list[float]:
    """El valor de f en cada estado de un camino, con el costo de ese camino."""
    g, out = 0, [h[path[0]]]
    for a, b in zip(path, path[1:]):
        g += dict(graph[a])[b]
        out.append(g + h[b])
    return out


if __name__ == "__main__":
    for reopening in (False, True):
        print("Reabriendo" if reopening else "Sin reabrir")
        show(steps(reopen.GRAPH, reopen.H, reopening=reopening))
    print("f a lo largo de S-A-C-E-G, con la h del capítulo:", *along("SACEG", small_graph.GRAPH, small_graph.H))
    print("f a lo largo de S-A-B-G, con la h no consistente:", *along("SABG", reopen.GRAPH, reopen.H))
