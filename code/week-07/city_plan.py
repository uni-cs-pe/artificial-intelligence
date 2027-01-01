"""Reparto en Pisco después de un sismo simulado: planificar entre lugares del mapa."""

import heapq
import statistics

import numpy as np

from deliveries import delivery_problem
from mundo import City, load_pisco, shake
from planning import Problem, astar, h_add, h_max, h_zero

SEED = 56
PLACES = 6
BOXES = 3
REPEATS = 20
HANDLING = 120  # segundos para subir o bajar una caja


def travel_times(city: City, start: int) -> dict[int, float]:
    """Costo uniforme sin meta: el tiempo a todas las esquinas alcanzables."""
    best, frontier = {start: 0.0}, [(0.0, start)]
    while frontier:
        t, a = heapq.heappop(frontier)
        if t > best[a]:
            continue
        for b, step in city.neighbors(a):
            if t + step < best.get(b, float("inf")):
                best[b] = t + step
                heapq.heappush(frontier, (t + step, b))
    return best


def sites(city: City) -> dict[str, int]:
    """Bomberos y establecimientos de salud que se alcanzan entre sí, con nombres cortos."""
    chosen: dict[str, int] = {}
    for p in city.places_of("bomberos", "hospital", "centro de salud", "comisaría", "colegio"):
        if p.node in chosen.values():
            continue
        others = list(chosen.values())
        forth = travel_times(city, p.node)
        if all(n in forth and p.node in travel_times(city, n) for n in others):
            chosen[f"L{len(chosen)}"] = p.node
        if len(chosen) == PLACES:
            break
    return chosen


def build(city: City, seed: int) -> Problem:
    """BOXES cajas al azar: cada una sale de un lugar y va a otro. El camión sale de L0."""
    where = sites(city)
    times = {}
    for x, a in where.items():
        reach = travel_times(city, a)
        times |= {(x, y): round(reach[b]) for y, b in where.items() if x != y}
    rng = np.random.default_rng(seed)
    boxes = {}
    for i in range(BOXES):
        a, b = rng.choice(PLACES, size=2, replace=False)
        boxes[f"caja{i}"] = (f"L{a}", f"L{b}")
    return delivery_problem(times, "L0", boxes, HANDLING)


METHODS = {"cero": h_zero, "h_max": h_max, "h_add": h_add}


def main() -> None:
    city = shake(load_pisco(), SEED)
    names = {p.node: p.name for p in reversed(city.places)}
    for short, node in sites(city).items():
        print(f"{short}: {names[node]}")
    problem = build(city, 0)
    plan = astar(problem, h_max)
    print(f"\nReparto 0, {plan.cost / 60:.1f} min:")
    print("  " + "\n  ".join(s.name for s in plan.steps))
    print(f"\n{REPEATS} repartos al azar")
    print(f"{'heurística':10} {'expandidos (mediana)':>21} {'óptimos':>8} {'peor exceso':>12}")
    runs = {name: [astar(build_cached(city, s), h) for s in range(REPEATS)] for name, h in METHODS.items()}
    for name, plans in runs.items():
        excess = [p.cost / q.cost - 1 for p, q in zip(plans, runs["cero"])]
        optimal = sum(e < 1e-9 for e in excess)
        print(f"{name:10} {statistics.median(p.expanded for p in plans):21.0f} {optimal:5} de {REPEATS} {max(excess):11.1%}")


_cache: dict[int, Problem] = {}


def build_cached(city: City, seed: int) -> Problem:
    if seed not in _cache:
        _cache[seed] = build(city, seed)
    return _cache[seed]


if __name__ == "__main__":
    main()
