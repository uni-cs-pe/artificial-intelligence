"""El puente cerrado: cinco reglas, una consulta y la misma respuesta por dos caminos."""

from logic import entails_by_table, models, show, symbols, to_cnf
from sat import Stats, dpll, entails

# r: hubo réplica fuerte    c: el puente está cerrado   n: la brigada va por el norte
# s: va por el sur          k: hace falta la camioneta
RULES = [
    ("implies", "r", "c"),
    ("or", "n", "s"),
    ("implies", "s", ("not", "c")),
    ("implies", "n", "k"),
]
KB = ("and", *RULES, "r")


def main() -> None:
    print("CNF:")
    for c in to_cnf(KB):
        print("  ", show(c))
    names = symbols(KB)
    found = models(KB)
    print(f"Modelos: {len(found)} de {2 ** len(names)}")
    for m in found:
        print("  ", "  ".join(f"{x}={'V' if m[x] else 'F'}" for x in names))
    print("Con r:  KB |= k ?", entails_by_table(KB, "k"), entails(to_cnf(KB), "k"))
    without = ("and", *RULES)
    print("Sin r:  KB |= k ?", entails_by_table(without, "k"), entails(to_cnf(without), "k"))
    print(f"Sin r hay {len(models(without))} modelos y k es falso en {sum(not m['k'] for m in models(without))}")
    print("Refutación de k, paso a paso:")
    stats = Stats()
    dpll(to_cnf(KB) + to_cnf(("not", "k")), stats=stats)
    for rule, literal, rest in stats.trace:
        left = "; ".join(show(c) for c in rest)
        print(f"   {rule:10} {show([literal]) if literal else '':6} queda: {left}")


if __name__ == "__main__":
    main()
