"""Expectimax: árboles donde algunos nodos los decide el azar."""

import math
from fractions import Fraction

from games import MAX
from tictactoe import TicTacToe


def expectimax(node):
    """Un nodo es un número, ("max", {acción: nodo}), ("min", {...}) o ("azar", [(probabilidad, nodo), ...])."""
    if not isinstance(node, tuple):
        return node
    kind, children = node
    if kind == "azar":
        return sum(p * expectimax(child) for p, child in children)
    return (max if kind == "max" else min)(expectimax(child) for child in children.values())


def choose(node):
    """La acción de mayor valor en una raíz "max"."""
    return max(node[1], key=lambda action: expectimax(node[1][action]))


def dice(rolls: int):
    """Un dado que se puede tirar hasta `rolls` veces. Se cobra lo que muestra la última tirada."""
    faces = range(1, 7)
    if rolls == 1:
        return "azar", [(Fraction(1, 6), face) for face in faces]
    return "azar", [(Fraction(1, 6), ("max", {"quedarse": face, "tirar": dice(rolls - 1)})) for face in faces]


def bets(transform=lambda v: v):
    """Lo seguro contra un volado, con los valores de las hojas transformados."""
    half = Fraction(1, 2)
    return "max", {"seguro": transform(4), "volado": ("azar", [(half, transform(1)), (half, transform(6))])}


def against_random(game, state) -> tuple[Fraction, object]:
    """Lo mejor para MAX si MIN elige cada jugada con la misma probabilidad."""
    if game.over(state):
        return Fraction(game.utility(state)), None
    actions = game.actions(state)
    values = [against_random(game, game.result(state, a))[0] for a in actions]
    if game.player(state) == MAX:
        best = max(values)
        return best, actions[values.index(best)]
    return sum(values) / len(values), None


POSITION = "XOX.O.OX."  # la de la semana 5: las tres jugadas empatan contra un rival perfecto

if __name__ == "__main__":
    for rolls in (1, 2, 3):
        value = expectimax(dice(rolls))
        print(f"hasta {rolls} tiradas: se espera {value} = {float(value):.3f}")
    print("\nLa misma elección, con dos escalas que conservan el orden")
    for name, f in (("v", lambda v: v), ("v al cuadrado", lambda v: v * v)):
        tree = bets(f)
        values = {action: float(expectimax(child)) for action, child in tree[1].items()}
        print(f"{name:14} {values}   elige {choose(tree)}")
    game = TicTacToe()
    print("\nTres en raya contra un rival que juega al azar")
    for action in game.actions(POSITION):
        print(f"X juega {action}: se espera {against_random(game, game.result(POSITION, action))[0]}")
