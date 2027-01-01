"""Pruebas del laboratorio. Revisan solution/ si existe y, si no, lab/."""

import math
import random
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / ("solution" if (HERE / "solution").exists() else "lab")))

from blunders import traps
from connect4 import play
from mcts import Node, grow, simulate
from players import GAME, TreePlayer, careful, find, focus, paired_interval, winning_columns


def test_winning_columns():
    state = play([0, 1, 0, 1, 0, 1])
    assert winning_columns(state, 0) == [0] and winning_columns(state, 1) == [1]
    assert winning_columns(GAME.start(), 0) == []
    open_three = play([1, 1, 2, 2, 3, 3])  # X en 1, 2 y 3 de la fila de abajo
    assert sorted(winning_columns(open_three, 0)) == [0, 4]
    full = play([0, 0, 0, 0, 0, 0])
    assert 0 not in winning_columns(full, 0) + winning_columns(full, 1)


def test_careful_wins_and_blocks():
    for seed in range(20):
        # X gana en la columna 0 y O también tiene tres: gana quien mueve.
        assert careful(GAME, play([0, 1, 0, 1, 0, 1]), random.Random(seed)) == 1
        assert careful(GAME, play([6, 0, 1, 0, 1, 0, 2]), random.Random(seed)) == -1
        # X tiene tres en fila con los dos lados libres y le toca a O: tapar uno no alcanza.
        assert careful(GAME, play([1, 1, 2, 2, 3]), random.Random(seed)) == 1
    assert careful(GAME, play([0, 1, 0, 1, 0, 1, 0]), random.Random(0)) == 1  # ya terminó


def test_careful_always_blocks():
    class Spy:
        """Anota las columnas que se juegan."""

        def __init__(self):
            self.played = []

        def __getattr__(self, name):
            return getattr(GAME, name)

        def result(self, state, column):
            self.played.append(column)
            return GAME.result(state, column)

    for seed in range(20):
        spy = Spy()
        careful(spy, play([0, 1, 0, 2, 0]), random.Random(seed))  # le toca a O, que debe tapar la 0
        assert spy.played[0] == 0


def test_focus():
    win = Node(GAME, play([0, 1, 0, 1, 0, 1]))
    focus(win)
    assert win.untried == [0]
    block = Node(GAME, play([0, 1, 0, 2, 0]))
    focus(block)
    assert block.untried == [0]
    calm, over = Node(GAME, GAME.start()), Node(GAME, play([0, 1, 0, 1, 0, 1, 0]))
    focus(calm)
    focus(over)
    assert len(calm.untried) == 7 and over.untried == []


def test_focus_avoids_traps():
    falls = [0, 0]
    for i, (state, bad) in enumerate(traps(40)):
        for j, agent in enumerate((TreePlayer(50, i, simulate, False), TreePlayer(50, i))):
            falls[j] += agent(state) in bad
    assert falls[1] < falls[0] / 2


def test_find():
    root = grow(GAME, GAME.start(), 200, random.Random(0))
    child = root.children[0]
    grandchild = child.children[0]
    assert find(root, root.state) is root
    assert find(root, child.state) is child and find(root, grandchild.state) is grandchild
    assert find(root, play([0, 1, 2, 3])) is None


def test_tree_player_keeps_the_tree():
    agent = TreePlayer(300, 0, simulate, False)
    state = GAME.start()
    column = agent(state)
    assert column in GAME.actions(state) and agent.root.visits == 300
    state = GAME.result(state, column)
    reply = max((c for n in agent.root.children if n.action == column for c in n.children), key=lambda c: c.visits)
    kept = reply.visits
    agent(reply.state)
    assert agent.root is reply and agent.root.parent is None
    assert agent.root.visits == kept + 300


def test_tree_player_starts_over_when_lost():
    agent = TreePlayer(50, 0, simulate, False)
    agent(GAME.start())
    agent(play([0, 1, 2, 3]))
    assert agent.root.state == play([0, 1, 2, 3]) and agent.root.visits == 50


@pytest.mark.parametrize("seed", range(3))
def test_tree_player_wins_and_blocks(seed):
    assert TreePlayer(200, seed)(play([0, 1, 0, 1, 0, 1])) == 0
    assert TreePlayer(200, seed)(play([0, 1, 0, 1, 0])) == 0


def test_paired_interval():
    assert paired_interval([1, 0, 1, 0, 1, 0]) == (0.5, 0)  # gana siempre quien empieza: no hay duda del 0.5
    mean, margin = paired_interval([1, 1, 0, 0, 1, 0])
    assert mean == 0.5 and math.isclose(margin, 1.96 * 0.5 / math.sqrt(3))
