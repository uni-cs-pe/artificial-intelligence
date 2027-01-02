"""Estados y nodos: cuánto crece el árbol de búsqueda y cuántos estados hay debajo."""

from city_search import endpoints
from jugs import successors as jugs
from mundo import load_pisco
from search import bfs, dfs, iterative_deepening
from small_graph import GRAPH


def grid(state):
    """Una cuadrícula de calles sin borde: siempre se puede ir a cuatro esquinas."""
    x, y = state
    return [((x + 1, y), 1), ((x, y + 1), 1), ((x - 1, y), 1), ((x, y - 1), 1)]


def tree_layers(start, successors, depth):
    """Nodos del árbol en cada capa, sin recordar nada. No los enumera: suma cuántos
    caminos llegan a cada estado."""
    ways, layers = {start: 1}, [1]
    for _ in range(depth):
        following = {}
        for state, n in ways.items():
            for child, _ in successors(state):
                following[child] = following.get(child, 0) + n
        ways = following
        layers.append(sum(ways.values()))
    return layers


def path_layers(start, successors, depth):
    """Nodos en cada capa si ningún camino repite un estado propio."""
    layers, paths = [], [(start,)]
    for _ in range(depth + 1):
        layers.append(len(paths))
        paths = [p + (c,) for p in paths for c, _ in successors(p[-1]) if c not in p]
    return layers


def state_layers(start, successors, depth):
    """Estados nuevos en cada capa: lo que expande una búsqueda que recuerda todo."""
    seen, layer, layers = {start}, [start], [1]
    for _ in range(depth):
        following = []
        for state in layer:
            for child, _ in successors(state):
                if child not in seen:
                    seen.add(child)
                    following.append(child)
        layer = following
        layers.append(len(layer))
    return layers


def main() -> None:
    print("Grafo de siete esquinas: nodos del árbol", sum(tree_layers("S", GRAPH.get, 6)), "para", len(GRAPH), "estados")
    print("\nHasta la profundidad d, contando el inicio")
    print(f"{'':22} {'d':>3} {'sin recordar':>18} {'sin repetir el camino':>22} {'recordando todo':>16}")
    for d in (2, 4, 6, 8):
        print(f"{'cuadrícula sin borde':22} {d:3} {sum(tree_layers((0, 0), grid, d)):18,} "
              f"{sum(path_layers((0, 0), grid, d)):22,} {sum(state_layers((0, 0), grid, d)):16,}")
    for d in (3, 6, 9):
        print(f"{'jarras':22} {d:3} {sum(tree_layers((0, 0), jugs, d)):18,} "
              f"{sum(path_layers((0, 0), jugs, d)):22,} {sum(state_layers((0, 0), jugs, d)):16,}")
    city = load_pisco()
    start, _ = endpoints(city)
    print(f"{'Pisco':22} {18:3} {sum(tree_layers(start, city.neighbors, 18)):18,} {'':>22} "
          f"{sum(state_layers(start, city.neighbors, 18)):16,}")

    print("\nJarras, estados nuevos por capa:", *state_layers((0, 0), jugs, 9))
    r = dfs((0, 0), lambda s: 4 in s, jugs)
    print("DFS en las jarras:", len(r.path) - 1, "pasos")

    print("\nCuadrícula sin borde, meta a d pasos: expansiones")
    print(f"{'d':>3} {'BFS':>6} {'profundización':>15}")
    for d in (2, 4, 6, 8):
        goal = (-d // 2, -d // 2)
        a, b = (f((0, 0), lambda s: s == goal, grid) for f in (bfs, iterative_deepening))
        assert len(a.path) == len(b.path) == d + 1
        print(f"{d:3} {len(a.expanded):6,} {len(b.expanded):15,}")


if __name__ == "__main__":
    main()
