"""Monte Carlo Tree Search con UCB1, para cualquier juego de games.py."""

import math
import random

from games import MAX


class Node:
    """Un estado del árbol. `wins` cuenta a favor de quien jugó PARA LLEGAR aquí."""

    def __init__(self, game, state, parent=None, action=None):
        self.state = state
        self.parent = parent
        self.action = action
        self.mover = 1 - game.player(state)
        self.untried = [] if game.over(state) else list(game.actions(state))
        self.children: list[Node] = []
        self.visits = 0
        self.wins = 0.0


def score(child: Node, c: float) -> float:
    """UCB1: el promedio del hijo más una bonificación por haberlo probado poco."""
    return child.wins / child.visits + c * math.sqrt(math.log(child.parent.visits) / child.visits)


def select(node: Node, c: float) -> Node:
    """Baja por el hijo de mayor UCB1 hasta un nodo con jugadas sin probar o terminado."""
    while not node.untried and node.children:
        node = max(node.children, key=lambda child: score(child, c))
    return node


def expand(game, node: Node, rng) -> Node:
    """Agrega un hijo con una jugada sin probar. Si el juego terminó, devuelve el mismo nodo."""
    if not node.untried:
        return node
    action = node.untried.pop(rng.randrange(len(node.untried)))
    child = Node(game, game.result(node.state, action), node, action)
    node.children.append(child)
    return child


def simulate(game, state, rng) -> int:
    """Juega al azar hasta el final. Devuelve la utilidad, vista por MAX."""
    while not game.over(state):
        state = game.result(state, rng.choice(game.actions(state)))
    return game.utility(state)


def backpropagate(node: Node | None, utility: int) -> None:
    """Sube sumando una visita, y 1, 1/2 o 0 victorias para quien movió hacia cada nodo."""
    while node is not None:
        node.visits += 1
        node.wins += (1 + (utility if node.mover == MAX else -utility)) / 2
        node = node.parent


def grow(game, state, simulations: int, rng, c: float = math.sqrt(2), rollout=simulate) -> Node:
    """Hace `simulations` iteraciones desde `state` y devuelve la raíz."""
    root = Node(game, state)
    for _ in range(simulations):
        leaf = expand(game, select(root, c), rng)
        backpropagate(leaf, rollout(game, leaf.state, rng))
    return root


def best(root: Node) -> object:
    """La acción más visitada."""
    return max(root.children, key=lambda child: child.visits).action


def mcts(game, state, simulations: int, rng, **options) -> object:
    return best(grow(game, state, simulations, rng, **options))


def player(game, simulations: int, seed: int, **options):
    """Un jugador de MCTS con su propia semilla."""
    rng = random.Random(seed)
    return lambda state: mcts(game, state, simulations, rng, **options)
