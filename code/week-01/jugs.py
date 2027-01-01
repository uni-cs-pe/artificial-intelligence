"""Las jarras de 3 y 5 litros: medir 4 litros. El estado no es un lugar."""

from search import bfs

SMALL, LARGE = 3, 5


def successors(state: tuple[int, int]) -> list[tuple[tuple[int, int], int]]:
    a, b = state
    to_large, to_small = min(a, LARGE - b), min(b, SMALL - a)
    options = [
        (SMALL, b), (a, LARGE),              # llenar
        (0, b), (a, 0),                      # vaciar
        (a - to_large, b + to_large),        # pasar de la chica a la grande
        (a + to_small, b - to_small),        # y al revés
    ]
    return [(s, 1) for s in dict.fromkeys(options) if s != state]


if __name__ == "__main__":
    r = bfs((0, 0), lambda s: 4 in s, successors)
    print("Pasos:", len(r.path) - 1)
    print(" -> ".join(str(s) for s in r.path))
    everything = bfs((0, 0), lambda s: False, successors)
    print("Estados alcanzables:", len(everything.expanded), "de", (SMALL + 1) * (LARGE + 1))
