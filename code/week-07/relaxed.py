"""El problema sin lo que se borra, por dentro: cuándo aparece cada hecho y un plan relajado."""

from crates import three
from deliveries import delivery_problem, small
from planning import INF, Action, Problem, State, applicable, astar, h_add, h_max, h_plus


def best_way(state: State, problem: Problem, combine=sum) -> tuple[dict[str, float], dict[str, Action]]:
    """Como fact_costs, pero recuerda también con qué acción se consigue cada hecho."""
    cost, way = dict.fromkeys(state, 0), {}
    changed = True
    while changed:
        changed = False
        for a in problem.actions:
            if all(p in cost for p in a.pre):
                total = a.cost + combine([cost[p] for p in a.pre] or [0])
                for fact in sorted(a.add):
                    if total < cost.get(fact, INF):
                        cost[fact], way[fact] = total, a
                        changed = True
    return cost, way


def relaxed_plan(state: State, problem: Problem) -> list[Action] | None:
    """Un plan que sirve si nada se borra, o None. Cada acción se cuenta una sola vez."""
    cost, way = best_way(state, problem)
    if any(g not in cost for g in problem.goal):
        return None
    pending, chosen = sorted(problem.goal), {}
    while pending:
        fact = pending.pop()
        if fact in way and way[fact].name not in chosen:
            chosen[way[fact].name] = way[fact]
            pending += sorted(way[fact].pre)
    return sorted(chosen.values(), key=lambda a: max((cost[p] for p in a.pre), default=0))


def h_relaxed(state: State, problem: Problem) -> float:
    """El costo de ese plan. No es admisible: es un plan relajado, no siempre el mejor."""
    steps = relaxed_plan(state, problem)
    return INF if steps is None else sum(a.cost for a in steps)


def medicine() -> Problem:
    """Cuatro lugares con tiempos distintos. El camión sale de la base; la medicina va del mercado a la posta."""
    roads = {("base", "cruce"): 2, ("base", "posta"): 9, ("cruce", "mercado"): 4, ("cruce", "posta"): 3}
    return delivery_problem(roads | {(b, a): t for (a, b), t in roads.items()}, "base",
                            {"medicina": ("mercado", "posta")})


def real_and_relaxed(problem: Problem) -> list[tuple[str, State, State]]:
    """Los dos mundos mientras se ejecuta el mismo plan óptimo."""
    real = free = problem.start
    rows = [("inicio", real, free)]
    for a in astar(problem).steps:
        assert applicable(real, a) and applicable(free, a)
        real, free = (real - a.delete) | a.add, free | a.add
        rows.append((a.name, real, free))
    return rows


def main() -> None:
    problem = medicine()
    for title, combine in (("máximo", lambda xs: max(xs)), ("suma", sum)):
        cost, way = best_way(problem.start, problem, combine)
        print(f"Con {title}:")
        for fact in sorted(way, key=lambda f: (cost[f], f)):
            print(f"   {cost[fact]:3}  {fact:20} por {way[fact].name}")
    print("Plan relajado:", " ".join(a.name for a in relaxed_plan(problem.start, problem)))
    print("Plan real:    ", " ".join(a.name for a in astar(problem).steps))
    print("\nHechos ciertos en el mundo real y en el relajado, con el mismo plan")
    for name, real, free in real_and_relaxed(problem):
        print(f"   {name:24} {len(real)}  {len(free)}")
    print(f"\n{'problema':10} {'h_max':>6} {'h_plus':>7} {'relajado':>9} {'h_add':>6} {'real':>5}")
    for name, p in (("agua", small()), ("medicina", problem), ("cajones", three())):
        print(f"{name:10}" + "".join(f"{h(p.start, p):{w}}" for h, w in ((h_max, 7), (h_plus, 8), (h_relaxed, 10), (h_add, 7)))
              + f"{astar(p).cost:6}")


if __name__ == "__main__":
    main()
