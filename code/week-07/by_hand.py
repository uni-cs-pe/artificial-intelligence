"""La radio y el mensajero: una tabla de ocho mundos, dos consultas y una refutación."""

from logic import entails_by_table, models, show, to_cnf
from sat import Stats, dpll

# e: hay energía    r: la radio transmite    m: salió un mensajero
KB = ("and", ("implies", "r", "e"), ("implies", ("not", "r"), "m"))
QUERIES = {
    "no e implica m": ("implies", ("not", "e"), "m"),
    "m implica no r": ("implies", "m", ("not", "r")),
}


def main() -> None:
    print("Modelos de la base:")
    for m in models(KB):
        print("  ", "  ".join(f"{x}={'V' if v else 'F'}" for x, v in m.items()))
    for name, query in QUERIES.items():
        against = [m for m in models(KB) if not models(query, ["e", "m", "r"]).count(m)]
        print(f"{name}: {'sí' if entails_by_table(KB, query) else 'no'}, {len(against)} contraejemplos")
    print("Refutación de 'no e implica m':")
    stats = Stats()
    dpll(to_cnf(KB) + to_cnf(("not", QUERIES["no e implica m"])), stats=stats)
    for rule, literal, rest in stats.trace:
        print(f"   {rule:10} {show([literal]) if literal else '':6} queda: {'; '.join(show(c) for c in rest)}")


if __name__ == "__main__":
    main()
