"""Lo que afirman las secciones que amplían el capítulo."""

import math

import numpy as np
import pytest

from clock import costs, each, finished
from coins import ROW, Coins, value
from connect4 import CENTER_FIRST, ConnectFour, center, play
from decisions import LEFT, critical, good, nothing, played, table
from delay import GAME, LOST, by_column, finish, flat, last_line, one_from_winning
from depth import fixed, opening
from games import MAX, MIN, WIN, Count, alphabeta, minimax, search
from growth import positions
from horizon import MOVES as HORIZON
from piles import Piles, copy_plan, strategy
from rematch import by_opening, from_the_edge
from tictactoe import TicTacToe
from transpositions import layers
from trees import Tree, ordered, random_tree
from windows import FOUR, THREE, certificate, kind, leaves, trace


def quiet(*_):
    return None


def test_small_piles():
    game, count = Piles(2, 1), Count()
    assert minimax(game, game.start(), count) == (1, (0, 1)) and count.nodes == 12
    plan = strategy(game, game.start())
    assert plan == {(MAX, (2, 1)): (0, 1), (MAX, (0, 1)): (1, 1), (MAX, (1, 0)): (0, 1)}


@pytest.mark.parametrize("a", range(5))
@pytest.mark.parametrize("b", range(5))
def test_equal_piles_lose(a, b):
    if a + b:
        game = Piles(a, b)
        assert minimax(game, game.start(), Count())[0] == (-1 if a == b else 1)
        if a == b:
            assert copy_plan(game, game.start())


def test_every_first_move_draws_in_tictactoe():
    game = TicTacToe()
    assert {alphabeta(game, game.result(game.start(), a), Count())[0] for a in range(9)} == {0}


def test_three_windows():
    assert trace([3, 6, 9], quiet) == 9
    assert trace([3, 6, 9], quiet, beta=5) == 6 and kind(6, -math.inf, 5) == "al menos"
    assert trace([3, 6, 9], quiet, 10, 20) == 9 and kind(9, 10, 20) == "a lo más"


def test_returned_kinds_are_true():
    # La afirmación del capítulo, con ventanas al azar.
    for seed in range(300):
        rng = np.random.default_rng(seed)
        tree = random_tree(rng, 3, 3)
        maximizing = bool(rng.integers(2))
        exact = ordered(tree, True, maximizing)[0]
        a, b = sorted(int(x) for x in rng.integers(1_000_000, size=2))
        got = trace(tree, quiet, a, b, maximizing)
        if a < exact < b:
            assert got == exact
        elif exact <= a:
            assert exact <= got <= a
        else:
            assert b <= got <= exact


def test_trace_is_alphabeta():
    for seed in range(40):
        tree = random_tree(np.random.default_rng(seed), 3, 4)
        count = Count()
        assert trace(tree, quiet) == alphabeta(Tree(tree), (MAX, tree), count)[0]


def test_three_levels():
    steps = []
    assert trace(THREE, lambda *s: steps.append(s)) == 8 == minimax(Tree(THREE), (MAX, THREE), Count())[0]
    assert leaves(THREE) == [4, 6, 9, 3, 5, 10, 7, 5, 8]
    assert [s[1] for s in steps if s[0] == "corta"] == ["12", "2"]


def test_deep_cut():
    assert leaves(FOUR) == [6, 9, 7, 5, 4, 5]
    assert leaves(FOUR, inherit=False) == [6, 9, 7, 5, 4, 8, 5, 3]
    assert trace(FOUR, quiet) == trace(FOUR, quiet, inherit=False) == 6


@pytest.mark.parametrize("branching,depth", [(2, 4), (3, 3), (3, 4), (2, 5)])
def test_perfect_order_looks_at_the_two_strategies_and_nothing_else(branching, depth):
    tree = ordered(random_tree(np.random.default_rng(3), branching, depth), True)[1]
    mine, other = certificate(tree, MAX), certificate(tree, MIN)
    assert len(mine) == branching ** (depth // 2) and len(other) == branching ** ((depth + 1) // 2)
    assert len(set(mine) & set(other)) == 1
    seen = []
    trace(tree, lambda what, name, *_: seen.append(name) if what == "hoja" else None)
    assert sorted(seen) == sorted(set(mine) | set(other))


def test_all_orders_give_the_same_value():
    a, b = ConnectFour(), ConnectFour(CENTER_FIRST)
    for state in positions(10, 6):
        for depth in range(1, 7):
            value = search(a, state, depth, center, Count())[0]
            assert value == search(b, state, depth, center, Count())[0]
            if depth <= 5:
                assert value == search(a, state, depth, center, Count(), prune=False)[0]


def test_horizon_is_seen_only_at_six():
    state = play(HORIZON)
    assert [by_column(state, d)[3] <= -WIN for d in (3, 4, 5, 6)] == [False, False, False, True]


def test_delaying_is_not_avoiding():
    state = play(LOST)
    lost = lambda d: [c for c, v in by_column(state, d).items() if v <= -WIN]
    assert lost(2) == lost(3) == [3] and lost(4) == lost(5) == [1, 2, 3, 4, 5, 6] and len(lost(6)) == 7
    assert last_line(state) == [0, 0, 2, 3, 3, 3]
    # Después de la columna 0, O tiene que tapar: con cualquier otra, X gana enseguida.
    after = GAME.result(state, 0)
    for column in GAME.actions(after):
        wins = search(GAME, GAME.result(after, column), 1, center, Count())[0] >= WIN
        assert wins == (column != 0)


def test_a_flat_win_waits():
    state = one_from_winning(100)
    fast = [finish(s, lambda t: search(GAME, t, 5, center, Count())[1]) for s in state]
    slow = [finish(s, lambda t: flat(t, 5)[1]) for s in state]
    assert all(end == (1, 1) for end in fast) and any(moves > 1 for moves, _ in slow)


def test_looking_two_ahead_is_what_matters():
    openings = [opening(seed) for seed in range(20)]
    for evaluate in (center, nothing):
        won, _, lost = by_opening(fixed(2, evaluate), fixed(1, evaluate), openings)
        assert won >= 15 and lost <= 2
    # Tampoco viene de preferir el centro cuando todo vale 0.
    won, _, lost = by_opening(from_the_edge(2), from_the_edge(1), openings)
    assert won >= 12 and lost <= 2


def test_decisions():
    total, chance, hits = table()["de partidas"]
    assert chance < hits[0] < hits[1] <= total and hits[3] - hits[1] <= 2


def test_errors_that_stay_are_beyond_the_cut():
    states = played(LEFT)
    assert len(set(states)) == len(states)
    cases = critical(states)
    wrong = {depth: [case for case in cases if not good([case], depth)] for depth in (2, 6)}
    assert len(wrong[2]) == 5 and len(wrong[6]) == 4 and all(case in wrong[2] for case in wrong[6])
    # Los cuatro empatan una partida ganada, y eso se ve recién con 11 o 13 jugadas.
    assert all(max(result.values()) == 1 for _, result in wrong[6])
    first = [next(d for d in range(1, LEFT + 1) if good([case], d)) for case in wrong[6]]
    assert sorted(first) == [11, 13, 13, 13]


def test_a_fixed_depth_is_a_bet():
    eight, nine = each(8), each(9)
    assert 0 < sum(n <= 20_000 for n in eight) < len(eight) and min(nine) > 20_000


def test_cost_of_repeating():
    row = costs()
    grows = [b / a for a, b in zip(row, row[1:])]
    assert all(g > 4 for g in grows[1::2]) and all(g < 3 for g in grows[::2])  # a impar sube mucho; a par, poco
    assert 0.6 < sum(row[:7]) / row[7] < 0.8
    assert finished([8, 21, 90], 100) == (2, 29)


def test_repeated_boards():
    assert play([3, 0, 4]) == play([4, 0, 3])
    assert [boards for _, boards in layers(5)] == [1, 7, 49, 238, 1120, 4263]


def test_a_bound_is_not_a_value():
    # El nodo MIN con hojas 6 y 2: con alfa 7 devuelve 6, y vale 2.
    assert trace([6, 2], quiet, 7, math.inf, False) == 6 and kind(6, 7, math.inf) == "a lo más"
    assert trace([6, 2], quiet, 5, math.inf, False) == 2


def test_coins():
    assert minimax(Coins(), Coins().start(), Count()) == (7, "derecha")
    assert 3 + value(ROW[1:], MIN) == -5 and 2 + value(ROW[:-1], MIN) == 7
