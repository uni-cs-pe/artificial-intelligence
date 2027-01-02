"""¿Vale lo que cuesta? Repartos en Pisco con más cajas: estados expandidos y trabajo total."""

import statistics
import time
from dataclasses import replace

import numpy as np

from city_plan import HANDLING, PLACES, SEED, sites, travel_times
from deliveries import delivery_problem
from mundo import load_pisco, shake
from planning import Problem, astar, h_add, h_max, h_zero
from relaxed import h_relaxed

METHODS = {"cero": h_zero, "h_max": h_max, "h_add": h_add, "relajado": h_relaxed}


class Counted(tuple):
    """Una lista de acciones que cuenta cuántas veces se miró alguna."""

    looked = 0

    def __iter__(self):
        for a in super().__iter__():
            self.looked += 1
            yield a


def times_in_pisco() -> dict[tuple[str, str], float]:
    city = shake(load_pisco(), SEED)
    where, times = sites(city), {}
    for x, a in where.items():
        reach = travel_times(city, a)
        times |= {(x, y): round(reach[b]) for y, b in where.items() if x != y}
    return times


def deliveries(times: dict, boxes: int, seed: int) -> Problem:
    """Con 3 cajas son los mismos repartos de city_plan.py."""
    rng = np.random.default_rng(seed)
    moves = {}
    for i in range(boxes):
        a, b = rng.choice(PLACES, size=2, replace=False)
        moves[f"caja{i}"] = (f"L{a}", f"L{b}")
    return delivery_problem(times, "L0", moves, HANDLING)


def measure(times: dict, boxes: int, repeats: int) -> dict[str, dict]:
    """Medianas de estados expandidos, acciones miradas y segundos; y el exceso de costo."""
    out = {}
    for name, h in METHODS.items():
        expanded, looked, seconds, costs = [], [], [], []
        for seed in range(repeats):
            problem = deliveries(times, boxes, seed)
            counted = replace(problem, actions=Counted(problem.actions))
            plan = astar(counted, h)
            start = time.perf_counter()
            astar(problem, h)
            seconds.append(time.perf_counter() - start)
            expanded.append(plan.expanded)
            looked.append(counted.actions.looked)
            costs.append(plan.cost)
        best = out["cero"]["costs"] if out else costs
        excess = [c / b - 1 for c, b in zip(costs, best)]
        out[name] = {"expanded": statistics.median(expanded), "looked": statistics.median(looked),
                     "seconds": statistics.median(seconds), "costs": costs,
                     "optimal": sum(e < 1e-9 for e in excess), "worst": max(excess)}
    return out


def main(sizes=(1, 2, 3, 4), repeats: int = 20) -> None:
    times = times_in_pisco()
    print(f"{'cajas':>5} {'heurística':10} {'expandidos':>10} {'acciones miradas':>17} {'segundos':>9} {'óptimos':>8} {'peor exceso':>12}")
    for boxes in sizes:
        for name, r in measure(times, boxes, repeats).items():
            print(f"{boxes:5} {name:10} {r['expanded']:10,.0f} {r['looked']:17,.0f} {r['seconds']:9.3f} {r['optimal']:8} {r['worst']:12.1%}")


if __name__ == "__main__":
    main()
