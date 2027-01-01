import math
import random
from fractions import Fraction

import numpy as np
import pytest

from bandits import CHANCES, in_turns, play as pull, regret, ucb1
from blunders import losing, traps
from chance import POSITION, against_random, bets, choose, dice, expectimax
from connect4 import CENTER_FIRST, ConnectFour, play
from games import Count, minimax
from mcts import Node, backpropagate, best, expand, grow, mcts, player, select, simulate
from tictactoe import TicTacToe
from tournament import alphabeta_player, margin, match
from trace import SEED, Sticks, steps

C4 = ConnectFour(CENTER_FIRST)


def test_dice_values():
    assert [expectimax(dice(n)) for n in (1, 2, 3)] == [Fraction(7, 2), Fraction(17, 4), Fraction(14, 3)]


def test_dice_against_simulation():
    rng = np.random.default_rng(0)
    throws = rng.integers(1, 7, size=(200_000, 2))
    kept = np.where(throws[:, 0] >= 4, throws[:, 0], throws[:, 1])
    assert abs(kept.mean() - 4.25) < 0.02


def test_scale_changes_the_choice():
    assert choose(bets()) == "seguro" and choose(bets(lambda v: v * v)) == "volado"
    # Una transformación lineal creciente no la cambia.
    assert choose(bets(lambda v: 3 * v + 10)) == "seguro"


def test_against_random_finds_the_traps():
    g = TicTacToe()
    values = {a: against_random(g, g.result(POSITION, a))[0] for a in g.actions(POSITION)}
    assert values == {3: 0, 5: Fraction(1, 2), 8: Fraction(1, 2)}
    assert all(minimax(g, g.result(POSITION, a), Count())[0] == 0 for a in values)


def test_bandits():
    assert ucb1([0, 0, 0], [1, 1, 0]) == 2
    assert ucb1([5, 5], [10, 20], 0) == 0
    assert regret([0, 0, 50]) == 0 and math.isclose(regret([100, 0, 0]), 15)
    losses = {rule: np.mean([regret(pull(rule, np.random.default_rng(s))) for s in range(30)]) for rule in (ucb1, in_turns)}
    assert losses[ucb1] < losses[in_turns]
    assert sum(pull(ucb1, np.random.default_rng(0))) == 1000 and len(CHANCES) == 3


def walk(node):
    yield node
    for child in node.children:
        yield from walk(child)


@pytest.mark.parametrize("game", [TicTacToe(), C4, Sticks(7)])
def test_tree_accounts(game):
    root = grow(game, game.start(), 300, random.Random(0))
    assert root.visits == 300
    for node in walk(root):
        assert 0 <= node.wins <= node.visits
        if node.children:
            below = sum(c.visits for c in node.children)
            assert node.visits - below == (0 if node is root else 1)
            # Lo que gana quien llega a un nodo lo pierden quienes llegan a sus hijos.
            if node is root:
                assert math.isclose(node.wins, sum(c.visits - c.wins for c in node.children))


def test_backpropagate_credits_the_mover():
    g = TicTacToe()
    root = Node(g, g.start())
    child = expand(g, root, random.Random(0))
    grandchild = expand(g, child, random.Random(0))
    backpropagate(grandchild, 1)  # ganó X, que jugó hacia `child`
    assert (root.wins, child.wins, grandchild.wins) == (0, 1, 0)
    backpropagate(grandchild, 0)
    assert (root.wins, child.wins, grandchild.wins) == (0.5, 1.5, 0.5)


def test_trace_by_hand():
    run = steps(6, SEED)
    assert [s["leaf"] for s in run] == [[1], [2], [1, 2], [2, 1], [1, 1], [2, 2]]
    assert run[-1]["tree"][""] == [1, 6] and run[-1]["tree"]["1"] == [3, 3] and run[-1]["tree"]["2"] == [2, 3]


@pytest.mark.parametrize("sticks", [2, 4, 5, 7, 8, 10])
def test_sticks_converges_to_minimax(sticks):
    g = Sticks(sticks)
    assert minimax(g, g.start(), Count())[1] == sticks % 3 == mcts(g, g.start(), 3000, random.Random(1))


@pytest.mark.parametrize("seed", range(5))
def test_wins_and_blocks_for_both(seed):
    for moves, column in (([0, 1, 0, 1, 0, 1], 0), ([0, 1, 0, 1, 0], 0), ([6, 0, 1, 0, 1, 0, 2], 0), ([6, 0, 5, 0, 1, 0], 0)):
        assert mcts(C4, play(moves), 600, random.Random(seed)) == column


def test_traps_are_traps():
    for state, bad in traps(5):
        assert bad == losing(state) and not C4.over(state)
        for column in bad:
            assert C4.result(state, column)


def test_same_seed_same_game():
    a = match(player(C4, 40, 3), alphabeta_player(2), 2)
    assert a == match(player(C4, 40, 3), alphabeta_player(2), 2) and len(a) == 4


def test_margin_of_56_in_100():
    assert round(margin([1] * 56 + [0] * 44), 3) == 0.098


def test_simulate_and_select_reach_the_end():
    g = Sticks(1)
    root = grow(g, g.start(), 20, random.Random(0))
    leaf = select(root, 1.4)
    assert g.over(leaf.state) and expand(g, leaf, random.Random(0)) is leaf
    assert simulate(g, leaf.state, random.Random(0)) == 1 and best(root) == 1
