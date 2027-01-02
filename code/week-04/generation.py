"""Una generación del algoritmo genético en 6 reinas con una población de cuatro, mirada por dentro."""

from local import genetic, run
from queens import Queens

SIZE, SEED = 4, 37


class Watched(Queens):
    """6 reinas que anotan cada cruce y cada mutación. Sortean lo mismo que `Queens`."""

    def __init__(self):
        super().__init__(6)
        self.children = []

    def cross(self, a, b, rng):
        cut = int(rng.integers(1, self.n))
        child = a[:cut] + b[cut:]
        self.children.append({"a": a, "b": b, "cut": cut, "crossed": child, "child": child})
        return child

    def random_neighbor(self, rows, rng):
        self.children[-1]["child"] = super().random_neighbor(rows, rng)
        return self.children[-1]["child"]


def generation(seed: int = SEED) -> tuple[list, list[dict]]:
    """La población inicial, de una corrida de `genetic`, y las tres hijas que acompañan a la élite."""
    problem, seen = Watched(), []

    class Spy:
        def __getattr__(self, name):
            return getattr(problem, name)

        def cost(self, rows):
            seen.append(rows)
            return problem.cost(rows)

    run(genetic, Spy(), 2 * SIZE - 1, seed, size=SIZE)
    return seen[:SIZE], problem.children[:SIZE - 1]


if __name__ == "__main__":
    cost, text = Queens(6).cost, lambda rows: " ".join(map(str, rows))
    people, children = generation()
    for rows in people:
        print(f"población  {text(rows)}   costo {cost(rows)}")
    print(f"élite      {text(min(people, key=cost))}   costo {min(map(cost, people))}")
    for c in children:
        a, b, cut = c["a"], c["b"], c["cut"]
        print(f"hija       {text(a[:cut])} | {text(b[cut:])}  de madres de costo {cost(a)} y {cost(b)}: costo {cost(c['crossed'])}", end="")
        print(f"; muta a {text(c['child'])}, costo {cost(c['child'])}" if c["child"] != c["crossed"] else "; no muta")
