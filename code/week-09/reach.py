"""d-separation sin enumerar caminos: marcar nodos y por dónde se llegó a ellos."""

from collections import deque

from network import Network
from separation import is_open, paths


def skeleton(parents: dict[str, tuple[str, ...]]) -> Network:
    """Una red con tablas de relleno: la d-separation solo mira las flechas."""
    return Network(parents, {x: {row: 0.5 for row in rows(len(ps))} for x, ps in parents.items()})


def rows(k: int) -> list[tuple[bool, ...]]:
    return [()] if k == 0 else [(v, *r) for v in (True, False) for r in rows(k - 1)]


SEVEN = skeleton({"G": (), "H": ("G",), "J": ("G",), "K": ("H",), "M": ("K", "J"), "S": ("M",), "N": ("J",)})
GIVEN = [set(), {"G"}, {"G", "S"}, {"G", "S", "J"}]


def reachable(net: Network, x: str, given: set[str]) -> tuple[set[str], int]:
    """Los nodos NO separados de x dado `given`, y cuántas veces se siguió una flecha."""
    children = {u: [v for v in net.names if u in net.parents[v]] for u in net.names}
    informed, stack = set(given), list(given)             # lo observado y sus antepasados
    steps = 0
    while stack:
        for u in net.parents[stack.pop()]:
            steps += 1
            if u not in informed:
                informed.add(u)
                stack.append(u)
    start = (x, "desde un hijo")                          # se sale de x en los dos sentidos
    seen, queue, found = {start}, deque([start]), set()
    while queue:
        u, came = queue.popleft()
        if u not in given:
            found.add(u)
        up = [(v, "desde un hijo") for v in net.parents[u]]
        down = [(v, "desde un padre") for v in children[u]]
        if came == "desde un hijo":
            ways = [] if u in given else up + down        # cadena o causa común
        else:
            ways = ([] if u in given else down) + (up if u in informed else [])   # cadena; efecto común
        for state in ways:
            steps += 1
            if state not in seen:
                seen.add(state)
                queue.append(state)
    return found - {x}, steps


def ladder(k: int) -> Network:
    """k rombos seguidos: de cada c_i se va a c_{i+1} por arriba o por abajo."""
    parents = {"c0": ()}
    for i in range(k):
        parents |= {f"a{i}": (f"c{i}",), f"b{i}": (f"c{i}",), f"c{i + 1}": (f"a{i}", f"b{i}")}
    return skeleton(parents)


def main() -> None:
    for given in GIVEN:
        print(f"H y N, dado {', '.join(sorted(given)) or 'nada'}:",
              "no separadas" if "N" in reachable(SEVEN, "H", given)[0] else "separadas")
        for p in paths(SEVEN, "H", "N"):
            arrows = [" -> " if a in SEVEN.parents[b] else " <- " for a, b in zip(p, p[1:])]
            print(f"     {'abierto' if is_open(SEVEN, p, given) else 'cerrado'}: "
                  + p[0] + "".join(s + v for s, v in zip(arrows, p[1:])))
    print("\nrombos  flechas  caminos  flechas seguidas")
    for k in (2, 4, 8, 12):
        net = ladder(k)
        print(f"{k:6} {sum(map(len, net.parents.values())):8} {len(paths(net, 'c0', f'c{k}')):8,}"
              f" {reachable(net, 'c0', set())[1]:17}")


if __name__ == "__main__":
    main()
