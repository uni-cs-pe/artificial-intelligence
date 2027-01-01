"""Un camión reparte cajas: el dominio que se usa en el capítulo."""

from planning import Action, Problem, astar, h_add, h_max, h_plus, h_zero


def delivery_problem(times: dict[tuple[str, str], float], truck: str, boxes: dict[str, tuple[str, str]],
                     handling: float = 1) -> Problem:
    """`times[x, y]` es el costo de ir de x a y; `boxes[c]`, el par (dónde está, a dónde va)."""
    places = sorted({p for pair in times for p in pair})
    actions = [Action(f"ir({x},{y})", frozenset({f"camion({x})"}), frozenset({f"camion({y})"}),
                      frozenset({f"camion({x})"}), t) for (x, y), t in sorted(times.items())]
    for box in sorted(boxes):
        for x in places:
            here, up, down = f"camion({x})", f"cargada({box})", f"en({box},{x})"
            actions.append(Action(f"cargar({box},{x})", frozenset({here, down}), frozenset({up}),
                                  frozenset({down}), handling))
            actions.append(Action(f"dejar({box},{x})", frozenset({here, up}), frozenset({down}),
                                  frozenset({up}), handling))
    start = {f"camion({truck})"} | {f"en({b},{x})" for b, (x, _) in boxes.items()}
    goal = {f"en({b},{y})" for b, (_, y) in boxes.items()}
    return Problem(frozenset(start), frozenset(goal), tuple(actions))


def small() -> Problem:
    """Tres lugares en fila: almacén, plaza y posta. El camión espera en la plaza."""
    line = ["almacen", "plaza", "posta"]
    times = {(a, b): 1 for a, b in zip(line, line[1:])} | {(b, a): 1 for a, b in zip(line, line[1:])}
    return delivery_problem(times, "plaza", {"agua": ("almacen", "posta"), "gasas": ("almacen", "posta")})


def main() -> None:
    problem = small()
    print("Acciones:", len(problem.actions))
    a = next(a for a in problem.actions if a.name == "cargar(agua,almacen)")
    print(f"{a.name}\n   pide    {sorted(a.pre)}\n   agrega  {sorted(a.add)}\n   borra   {sorted(a.delete)}")
    plan = astar(problem)
    print("Plan:", " ".join(s.name for s in plan.steps))
    print(f"{'heurística':12} {'h(inicio)':>9} {'costo':>6} {'expandidos':>11}")
    for name, h in (("cero", h_zero), ("h_max", h_max), ("h_plus", h_plus), ("h_add", h_add)):
        found = astar(problem, h)
        print(f"{name:12} {h(problem.start, problem):9} {found.cost:6} {found.expanded:11}")


if __name__ == "__main__":
    main()
