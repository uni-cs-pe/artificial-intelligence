"""Cláusulas de Horn: a lo más un literal positivo. Propagar alcanza, sin dividir nunca."""

from logic import Clause, negate, show

# Un almacén de la posta: qué se necesita para atender. Reglas inventadas.
RULES = [frozenset(c.split()) for c in
         ("generador", "combustible", "-generador -combustible luz", "-luz refrigeradora",
          "-refrigeradora -vacunas campaña", "-luz -agua cirugia", "-cirugia -campaña")]


def is_horn(clauses: list[Clause]) -> bool:
    return all(sum(not x.startswith("-") for x in c) <= 1 for c in clauses)


def forced(clauses: list[Clause]) -> tuple[list[str], bool]:
    """Los literales obligatorios, en orden, y si quedó una cláusula incumplida."""
    true: list[str] = []
    while True:
        for c in clauses:
            if any(x in true for x in c):
                continue
            free = [x for x in c if negate(x) not in true]
            if not free:
                return true, True
            if len(free) == 1:
                true.append(free[0])
                break
        else:
            return true, False


def main() -> None:
    print("¿Son de Horn?", is_horn(RULES))
    true, broken = forced(RULES)
    print("Obligatorios:", ", ".join(show([x]) for x in true), "| conflicto:", broken)
    true, broken = forced([*RULES, frozenset(["vacunas"]), frozenset(["agua"])])
    print("Con vacunas y agua:", ", ".join(show([x]) for x in true), "| conflicto:", broken)


if __name__ == "__main__":
    main()
