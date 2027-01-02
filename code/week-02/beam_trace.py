"""Beam search contado capa por capa."""

from pancakes import gap, successors

STACK = (1, 2, 4, 3, 5)


def layers(start: tuple, width: int) -> list[tuple[list, list]]:
    """Por cada capa: lo que se conserva y lo que se descarta, ordenado por h. Como `beam_search`."""
    layer, seen, out = [start], {start}, [([start], [])]
    while not any(gap(s) == 0 for s in layer):
        children = []
        for state in layer:
            for child, _ in successors(state):
                if child not in seen:
                    seen.add(child)
                    children.append(child)
        children.sort(key=gap)
        layer = children[:width]
        out.append((layer, children[width:]))
        if not layer:
            break
    return out


def word(stack: tuple) -> str:
    return "".join(map(str, stack))


if __name__ == "__main__":
    for width in (1, 2):
        print(f"Ancho {width}")
        for i, (kept, dropped) in enumerate(layers(STACK, width)):
            line = lambda xs: " ".join(f"{word(s)}:{gap(s)}" for s in xs) or "-"
            print(f"  capa {i}: conserva {line(kept)}; descarta {line(dropped)}")
