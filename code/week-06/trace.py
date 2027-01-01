"""Palitos: se quitan 1 o 2, y gana quien se lleva el último. MCTS paso a paso."""

import random

from games import MAX, Count, minimax
from mcts import Node, backpropagate, best, expand, grow, score, select, simulate


class Sticks:
    """Un estado es (palitos que quedan, a quién le toca)."""

    def __init__(self, sticks: int = 4):
        self.sticks = sticks

    def start(self):
        return self.sticks, MAX

    def player(self, state):
        return state[1]

    def actions(self, state):
        return [n for n in (1, 2) if n <= state[0]]

    def result(self, state, action):
        return state[0] - action, 1 - state[1]

    def over(self, state):
        return state[0] == 0

    def utility(self, state):
        return 1 if state[1] != MAX else -1  # ganó quien jugó el último


def path(node: Node) -> list[int]:
    """Las jugadas desde la raíz hasta el nodo."""
    moves = []
    while node.parent is not None:
        moves.append(node.action)
        node = node.parent
    return moves[::-1]


def steps(simulations: int, seed: int, c: float = 2**0.5) -> list[dict]:
    """Cada iteración: a dónde bajó, qué agregó, qué resultó y cómo quedó el árbol."""
    game, rng = Sticks(), random.Random(seed)
    root, out = Node(game, game.start()), []
    for _ in range(simulations):
        chosen = select(root, c)
        leaf = expand(game, chosen, rng)
        utility = simulate(game, leaf.state, rng)
        backpropagate(leaf, utility)
        tree, pending = {}, [root]
        while pending:
            node = pending.pop()
            tree["".join(map(str, path(node)))] = [node.wins, node.visits]
            pending += node.children
        out.append({"select": path(chosen), "leaf": path(leaf), "utility": utility, "tree": tree})
    return out


SEED = 3

if __name__ == "__main__":
    game = Sticks()
    print("Palitos con 4: minimax dice", minimax(game, game.start(), Count()))
    print("\nSeis iteraciones. Cada nodo es la lista de jugadas desde la raíz, con victorias/visitas")
    for i, step in enumerate(steps(6, SEED), 1):
        tree = "  ".join(f"{name or 'raíz'} {w:g}/{n}" for name, (w, n) in sorted(step["tree"].items()))
        print(f"{i}. agrega {''.join(map(str, step['leaf'])):4} gana {'MAX' if step['utility'] > 0 else 'MIN'}:  {tree}")
    print("\nDespués de muchas")
    for simulations in (10, 100, 1000):
        root = grow(game, game.start(), simulations, random.Random(SEED))
        print(simulations, {f"quitar {ch.action}": f"{ch.wins:g}/{ch.visits}" for ch in sorted(root.children, key=lambda x: x.action)}, "juega", best(root))
