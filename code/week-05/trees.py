"""Árboles dados como listas anidadas: el que se sigue a mano y otros al azar."""

import math

import numpy as np

from games import MAX, MIN, Count, alphabeta, minimax

EXAMPLE = [[6, 8, 7], [4, 9, 5], [3, 2, 1]]


class Tree:
    """Un estado es (jugador, subárbol). Las hojas son números; las acciones, posiciones."""

    def __init__(self, root):
        self.root = root

    def start(self):
        return MAX, self.root

    def player(self, state):
        return state[0]

    def actions(self, state):
        return range(len(state[1]))

    def result(self, state, action):
        return (MIN if state[0] == MAX else MAX), state[1][action]

    def over(self, state):
        return not isinstance(state[1], list)

    def utility(self, state):
        return state[1]


def trace_root(tree, note) -> None:
    """Alfa-beta en un árbol de dos niveles, contando cada paso a `note`."""
    alpha = -math.inf
    for i, leaves in enumerate(tree):
        beta = math.inf
        for j, leaf in enumerate(leaves):
            beta = min(beta, leaf)
            cut = alpha >= beta
            note(i, j, leaf, alpha, beta, cut)
            if cut:
                break
        alpha = max(alpha, beta)


def random_tree(rng, branching: int, depth: int):
    if depth == 0:
        return int(rng.integers(1_000_000))
    return [random_tree(rng, branching, depth - 1) for _ in range(branching)]


def ordered(tree, best_first: bool, maximizing: bool = True):
    """El mismo árbol con los hijos ordenados por su valor exacto. Devuelve (valor, árbol)."""
    if not isinstance(tree, list):
        return tree, tree
    pairs = sorted((ordered(t, best_first, not maximizing) for t in tree), key=lambda p: p[0],
                   reverse=maximizing == best_first)
    value = pairs[0][0] if best_first else pairs[-1][0]
    return value, [t for _, t in pairs]


def leaves_seen(tree) -> int:
    """Hojas que mira alfa-beta."""
    game, seen = Tree(tree), []
    original = game.utility
    game.utility = lambda s: (seen.append(1), original(s))[1]
    alphabeta(game, game.start(), Count())
    return len(seen)


if __name__ == "__main__":
    for name, method in (("minimax", minimax), ("alfa-beta", alphabeta)):
        count = Count()
        value, action = method(Tree(EXAMPLE), Tree(EXAMPLE).start(), count)
        print(f"{name:10} valor {value}, rama {action}, nodos {count.nodes}")
    print("\nPaso a paso")
    trace_root(EXAMPLE, lambda i, j, leaf, a, b, cut: print(
        f"rama {i}, hoja {leaf}: alfa {a:4}, beta {b}{'   se corta' if cut else ''}"))

    print("\nHojas que mira alfa-beta en árboles al azar, promedio de 20 (b = 4)")
    print(f"{'d':>2} {'todas':>7} {'peor orden':>11} {'al azar':>8} {'mejor orden':>12} {'fórmula':>8}")
    for depth in (2, 4, 6):
        rows = []
        for seed in range(20):
            tree = random_tree(np.random.default_rng(seed), 4, depth)
            rows.append([leaves_seen(ordered(tree, False)[1]), leaves_seen(tree), leaves_seen(ordered(tree, True)[1])])
        worst, mixed, best = np.mean(rows, axis=0)
        print(f"{depth:2} {4**depth:7} {worst:11.0f} {mixed:8.0f} {best:12.0f} {2 * 4 ** (depth // 2) - 1:8}")
