"""Cajones apilados: otro dominio para el mismo planificador."""

from planning import Action, Plan, Problem, astar, execute, h_add, h_max, h_plus, h_zero


def crates(names: str, start: dict[str, str], goal: dict[str, str]) -> Problem:
    """`start[x]` dice sobre qué está el cajón x: otro cajón o "piso".

    Hechos: "sobre(x,y)" y "libre(x)", nada encima de x. Siempre hay sitio en el piso.
    """
    actions = []
    for x in names:
        for a in (*names, "piso"):
            for b in (*names, "piso"):
                if x in (a, b) or a == b:
                    continue
                pre, add, gone = {f"libre({x})", f"sobre({x},{a})"}, {f"sobre({x},{b})"}, {f"sobre({x},{a})"}
                if b != "piso":
                    pre.add(f"libre({b})")
                    gone.add(f"libre({b})")
                if a != "piso":
                    add.add(f"libre({a})")
                actions.append(Action(f"mover({x},{a},{b})", frozenset(pre), frozenset(add), frozenset(gone)))
    facts = {f"sobre({x},{y})" for x, y in start.items()}
    facts |= {f"libre({x})" for x in names if x not in start.values()}
    return Problem(frozenset(facts), frozenset(f"sobre({x},{y})" for x, y in goal.items()), tuple(actions))


def three() -> Problem:
    """C está sobre A, y B en el piso. Se quiere A sobre B y B sobre C."""
    return crates("ABC", {"A": "piso", "B": "piso", "C": "A"}, {"A": "B", "B": "C"})


def one_goal_at_a_time(problem: Problem, order: list[str]) -> list[Plan]:
    """Un plan óptimo para cada meta, desde donde quedó la anterior. Si algo se deshizo, otra vuelta."""
    state, plans = problem.start, []
    while not problem.goal <= state:
        for fact in order:
            if fact not in state:
                plans.append(astar(Problem(state, frozenset([fact]), problem.actions)))
                state = execute(state, plans[-1].steps)
    return plans


def main() -> None:
    problem = three()
    a = next(a for a in problem.actions if a.name == "mover(A,piso,B)")
    print(f"{a.name}\n   pide    {sorted(a.pre)}\n   agrega  {sorted(a.add)}\n   borra   {sorted(a.delete)}")
    print("Todo junto:", " ".join(a.name for a in astar(problem).steps))
    for order in (["sobre(A,B)", "sobre(B,C)"], ["sobre(B,C)", "sobre(A,B)"]):
        plans = one_goal_at_a_time(problem, order)
        print(f"Primero {order[0]}: {sum(len(p.steps) for p in plans)} movimientos")
    for name, h in (("cero", h_zero), ("h_max", h_max), ("h_plus", h_plus), ("h_add", h_add)):
        print(f"{name:7} {h(problem.start, problem)}")


if __name__ == "__main__":
    main()
