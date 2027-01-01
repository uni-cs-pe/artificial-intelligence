"""La fórmula de seis cláusulas que DPLL resuelve en el capítulo, paso a paso."""

from logic import show
from sat import Stats, dpll

CLAUSES = [frozenset(c.split()) for c in
           ("-a b", "-a c", "-b -c d", "-c -d", "a d e", "a -d -e")]


def main() -> None:
    print("; ".join(show(c) for c in CLAUSES))
    stats = Stats()
    found = dpll(CLAUSES, stats=stats)
    for rule, literal, rest in stats.trace:
        left = "; ".join(show(c) for c in rest)
        print(f"{rule:10} {show([literal]) if literal else '':5} {left}")
    print("Respuesta:", ", ".join(show([x]) for x in sorted(found, key=lambda x: x.lstrip("-"))))
    print("Llamadas:", stats.calls)


if __name__ == "__main__":
    main()
