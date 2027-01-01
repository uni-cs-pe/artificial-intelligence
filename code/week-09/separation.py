"""d-separation: leer independencias en el dibujo, sin mirar los números."""

from network import Network


def descendants(net: Network, x: str) -> set[str]:
    """x y todo lo que se alcanza siguiendo flechas desde x."""
    found, stack = {x}, [x]
    while stack:
        u = stack.pop()
        for v in net.names:
            if u in net.parents[v] and v not in found:
                found.add(v)
                stack.append(v)
    return found


def paths(net: Network, x: str, y: str) -> list[list[str]]:
    """Todos los caminos sin repetir nodos entre x e y, sin mirar el sentido de las flechas."""
    near = {u: [v for v in net.names if u in net.parents[v] or v in net.parents[u]] for u in net.names}
    done, stack = [], [[x]]
    while stack:
        path = stack.pop()
        if path[-1] == y:
            done.append(path)
            continue
        stack += [path + [v] for v in near[path[-1]] if v not in path]
    return sorted(done, key=lambda p: (len(p), p))


def is_open(net: Network, path: list[str], given: set[str]) -> bool:
    """Un camino está abierto si ninguno de sus nodos intermedios lo bloquea."""
    for a, b, c in zip(path, path[1:], path[2:]):
        if a in net.parents[b] and c in net.parents[b]:       # efecto común: a -> b <- c
            if not descendants(net, b) & given:
                return False
        elif b in given:                                      # cadena o causa común
            return False
    return True


def d_separated(net: Network, x: str, y: str, given: set[str] = frozenset()) -> bool:
    return not any(is_open(net, p, set(given)) for p in paths(net, x, y))


QUESTIONS = [
    ("alarma", "llamada", set()), ("alarma", "llamada", {"fuga"}),
    ("replica", "llamada", {"rotura"}), ("replica", "llamada", {"rotura", "alarma"}),
    ("rotura", "alarma", {"fuga"}), ("rotura", "alarma", {"fuga", "replica"}),
]


def main() -> None:
    from gas import GAS

    for x, y, given in QUESTIONS:
        known = ", ".join(sorted(given)) or "nada"
        print(f"{x} y {y}, dado {known}: {'separadas' if d_separated(GAS, x, y, given) else 'no separadas'}")
        for p in paths(GAS, x, y):
            arrows = [" -> " if a in GAS.parents[b] else " <- " for a, b in zip(p, p[1:])]
            text = p[0] + "".join(s + v for s, v in zip(arrows, p[1:]))
            print(f"     {'abierto' if is_open(GAS, p, given) else 'cerrado'}: {text}")


if __name__ == "__main__":
    main()
