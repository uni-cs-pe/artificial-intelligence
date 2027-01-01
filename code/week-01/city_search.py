"""Tres búsquedas en Pisco después de un sismo simulado: de los bomberos al hospital."""

from mundo import City, load_pisco, shake
from search import Result, bfs, dfs, uniform_cost

SEED = 56


def endpoints(city: City) -> tuple[int, int]:
    start = city.places_of("bomberos")[0].node
    goal = next(p.node for p in city.places if p.name == "Hospital de Pisco")
    return start, goal


def compare(city: City) -> dict[str, Result]:
    start, goal = endpoints(city)
    methods = {"BFS": bfs, "DFS": dfs, "Costo uniforme": uniform_cost}
    return {name: f(start, lambda s: s == goal, city.neighbors) for name, f in methods.items()}


def main() -> None:
    before = load_pisco()
    after = shake(before, SEED)
    print(f"Pisco: {len(before)} esquinas. Calles bloqueadas por el sismo simulado: {len(after.blocked)}")
    for label, city in (("Antes del sismo", before), ("Después del sismo", after)):
        print(f"\n{label}")
        print(f"{'método':15} {'minutos':>8} {'tramos':>7} {'expandidas':>11} {'frontera':>9}")
        for name, r in compare(city).items():
            print(f"{name:15} {r.cost / 60:8.1f} {len(r.path) - 1:7} {len(r.expanded):11} {r.max_frontier:9}")


if __name__ == "__main__":
    main()
