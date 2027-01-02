"""Lo que el planificador no nota: una regla mal escrita y un tanque que no se vacía."""

from dataclasses import replace

from deliveries import small
from planning import Action, Plan, Problem, applicable, astar, execute, h_add, h_max, h_plus, result


def forget(problem: Problem, prefix: str) -> Problem:
    """El mismo problema, pero alguien olvidó lo que borran las acciones que empiezan así."""
    return replace(problem, actions=tuple(
        replace(a, delete=frozenset()) if a.name.startswith(prefix) else a for a in problem.actions))


def reachable(problem: Problem) -> set[frozenset[str]]:
    seen, pending = {problem.start}, [problem.start]
    while pending:
        state = pending.pop()
        for a in problem.actions:
            if applicable(state, a) and result(state, a) not in seen:
                seen.add(result(state, a))
                pending.append(result(state, a))
    return seen


def two_towns(problem: Problem) -> Problem:
    """Se pide lo imposible: la única caja de agua, en la plaza y en la posta."""
    return replace(problem, goal=frozenset({"en(agua,plaza)", "en(agua,posta)"}))


def with_fuel(problem: Problem, units: int) -> Problem:
    """Cada viaje gasta una unidad de combustible, y no hay grifo."""
    actions = []
    for a in problem.actions:
        if not a.name.startswith("ir"):
            actions.append(a)
            continue
        for u in range(units, 0, -1):
            actions.append(Action(a.name, a.pre | {f"tanque({u})"}, a.add | {f"tanque({u - 1})"},
                                  a.delete | {f"tanque({u})"}, a.cost))
    return Problem(problem.start | {f"tanque({units})"}, problem.goal, tuple(actions))


def show_plan(plan: Plan) -> str:
    return "no hay plan" if plan.steps is None else " ".join(a.name for a in plan.steps)


def main() -> None:
    good = small()
    bad = forget(good, "cargar")
    print("Estados alcanzables:", len(reachable(good)), "bien escrito;", len(reachable(bad)), "con el olvido")
    print("Bien escrito:", show_plan(astar(two_towns(good))))
    plan = astar(two_towns(bad))
    print("Con el olvido:", show_plan(plan))
    real = {a.name: a for a in good.actions}
    end = execute(good.start, [real[a.name] for a in plan.steps])
    print("El mismo plan, con las reglas buenas: falta", ", ".join(sorted(two_towns(good).goal - end)))
    print("\nCon combustible contado")
    print(f"{'unidades':>8} {'h_max':>6} {'h_plus':>7} {'h_add':>6} {'costo':>6} {'expandidos':>11}")
    for units in (0, 1, 2, 3, 4):
        p = with_fuel(good, units)
        plan = astar(p, h_max)
        values = [h(p.start, p) for h in (h_max, h_plus, h_add)]
        print(f"{units:8}" + "".join(f"{v:{w}}" for v, w in zip(values, (7, 8, 7))) + f"{plan.cost:7}{plan.expanded:12}")


if __name__ == "__main__":
    main()
