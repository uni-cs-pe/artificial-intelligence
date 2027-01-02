"""Los ejercicios resueltos del capítulo."""

from logic import entails_by_table, models, show, to_cnf
from planning import Action, Problem, astar, h_add, h_max, h_plus
from sat import Stats, dpll

# 1. Tres testigos. a, b, c: ese testigo dice la verdad.
WITNESSES = ("and",
             ("iff", "a", ("not", "b")),
             ("iff", "b", ("not", "c")),
             ("iff", "c", ("and", ("not", "a"), ("not", "b"))))


def jerrycan() -> Problem:
    """3. Un bidón alcanza para el generador o para la ambulancia, no para los dos."""
    def act(name, pre, add, delete, cost):
        return Action(name, frozenset(pre.split()), frozenset(add.split()), frozenset(delete.split()), cost)

    return Problem(frozenset(), frozenset({"luz", "ambulancia"}), (
        act("traer", "", "bidon", "", 5),
        act("llenar_generador", "bidon", "generador", "bidon", 2),
        act("encender", "generador", "luz", "", 1),
        act("llenar_ambulancia", "bidon", "ambulancia", "bidon", 3)))


def main() -> None:
    print("1. CNF:", "; ".join(show(c) for c in to_cnf(WITNESSES)))
    print("   Modelos:", models(WITNESSES))
    stats = Stats()
    print("   DPLL:", sorted(dpll(to_cnf(WITNESSES), stats=stats)))
    for rule, literal, rest in stats.trace:
        print(f"   {rule:10} {show([literal]) if literal else '':5} {'; '.join(show(c) for c in rest)}")
    kb = ("and", ("implies", "r", "e"), ("or", "r", "m"))
    print("2.", entails_by_table(("and", kb, ("not", "e")), "m"), entails_by_table(kb, ("implies", ("not", "e"), "m")))
    p = jerrycan()
    print("3.", [h(p.start, p) for h in (h_max, h_plus, h_add)], astar(p).cost, [a.name for a in astar(p).steps])


if __name__ == "__main__":
    main()
