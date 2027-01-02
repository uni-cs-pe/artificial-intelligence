"""IDA* contado vuelta por vuelta, y lo que costaría en un mapa."""

from astar import astar
from city_astar import SEED, endpoints, straight_line
from mundo import load_pisco, shake
from small_graph import GRAPH, H


def rounds(graph: dict, h: dict, start="S", goal="G") -> list[dict]:
    """Una entrada por vuelta: el límite, lo visitado y lo cortado, en orden, con su f."""
    limit, out = h[start], []
    while limit < float("inf"):
        events, cut = [], []

        def visit(path: list, g: float) -> bool:
            state, f = path[-1], g + h[path[-1]]
            events.append({"path": "".join(path), "f": f, "in": f <= limit})
            if f > limit:
                cut.append(f)
                return False
            return state == goal or any(visit(path + [b], g + step) for b, step in graph[state] if b not in path)

        found = visit([start], 0)
        out.append({"limit": limit, "events": events, "found": found})
        if found:
            break
        limit = min(cut, default=float("inf"))
    return out


def least_visits_in_pisco() -> tuple[int, int]:
    """Valores distintos de f al expandir con A*, y una cota inferior de lo que visitaría IDA*.

    Cada vuelta que falla visita al menos los estados con f dentro del límite, y
    hay una vuelta por cada valor distinto de f. La última puede terminar antes.
    """
    city = shake(load_pisco(), SEED)
    start, goal = endpoints(city)
    h = straight_line(city, goal)
    r = astar(start, lambda s: s == goal, city.neighbors, h)
    g = {start: 0.0}
    for a in r.expanded:
        for b, t in city.neighbors(a):
            g[b] = min(g.get(b, float("inf")), g[a] + t)
    values = sorted(round(g[a] + h(a), 6) for a in r.expanded)
    limits = sorted(set(values))
    return len(limits), sum(sum(v <= limit for v in values) for limit in limits[:-1])


if __name__ == "__main__":
    for r in rounds(GRAPH, H):
        inside = " ".join(e["path"][-1] for e in r["events"] if e["in"])
        outside = ", ".join(f"{e['path'][-1]} con {e['f']}" for e in r["events"] if not e["in"])
        print(f"L = {r['limit']}: visita {inside}; corta {outside or 'nada'}")
    print("En Pisco: {} vueltas o más y {} visitas o más".format(*least_visits_in_pisco()))
