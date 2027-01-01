"""A* en Pisco después de un sismo simulado: el mismo viaje de la semana 1."""

from astar import Heuristic, Result, astar, greedy, zero
from mundo import City, load_pisco, shake
from mundo.city import MAX_SPEED

SEED = 56


def endpoints(city: City) -> tuple[int, int]:
    start = city.places_of("bomberos")[0].node
    goal = next(p.node for p in city.places if p.name == "Hospital de Pisco")
    return start, goal


def straight_line(city: City, goal: int) -> Heuristic:
    """Segundos hasta la meta si hubiera una pista recta y se fuera siempre a MAX_SPEED."""
    return lambda node: city.distance(node, goal) / MAX_SPEED


def compare(city: City) -> dict[str, Result]:
    start, goal = endpoints(city)
    h = straight_line(city, goal)
    meters = lambda node: city.distance(node, goal)
    problem = (start, lambda s: s == goal, city.neighbors)
    return {
        "Costo uniforme": astar(*problem, zero),
        "A*": astar(*problem, h),
        "A* con 2h": astar(*problem, h, weight=2),
        "Voraz": greedy(*problem, h),
        "A* con metros": astar(*problem, meters),
    }


def main() -> None:
    before = load_pisco()
    after = shake(before, SEED)
    for label, city in (("Antes del sismo", before), ("Después del sismo", after)):
        start, goal = endpoints(city)
        h = straight_line(city, goal)
        print(f"{label}. En el inicio, h = {h(start) / 60:.1f} min")
        print(f"{'método':15} {'minutos':>8} {'expandidas':>11} {'frontera':>9}")
        results = compare(city)
        for name, r in results.items():
            print(f"{name:15} {r.cost / 60:8.1f} {len(r.expanded):11} {r.max_frontier:9}")
        slack = [h(a) - t - h(b) for a in range(len(city)) for b, t in city.neighbors(a)]
        print(f"Calles donde h no es consistente: {sum(s > 1e-9 for s in slack)} de {len(slack)}")
        # g es exacto al expandir porque h es consistente.
        g = {start: 0.0}
        for a in results["A*"].expanded:
            for b, t in city.neighbors(a):
                g[b] = min(g.get(b, float("inf")), g[a] + t)
        values = {round(g[a] + h(a), 6) for a in results["A*"].expanded}
        print(f"Valores distintos de f al expandir con A*: {len(values)}\n")


if __name__ == "__main__":
    main()
