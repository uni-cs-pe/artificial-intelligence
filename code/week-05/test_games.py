import itertools

import numpy as np
import pytest

from connect4 import COLUMNS, ROWS, CENTER_FIRST, ConnectFour, center, four, play
from depth import fixed, game, match, opening
from games import MAX, WIN, Count, alphabeta, minimax, search
from growth import positions
from horizon import MOVES, forced_loss
from tictactoe import LINES, TicTacToe
from trees import EXAMPLE, Tree, leaves_seen, ordered, random_tree, trace_root


def both(g, state):
    a, b = Count(), Count()
    exact, pruned = minimax(g, state, a), alphabeta(g, state, b)
    assert b.nodes <= a.nodes
    return exact, pruned


@pytest.mark.parametrize("seed", range(40))
def test_alphabeta_equals_minimax_on_trees(seed):
    rng = np.random.default_rng(seed)
    tree = random_tree(rng, int(rng.integers(2, 5)), int(rng.integers(1, 6)))
    exact, pruned = both(Tree(tree), Tree(tree).start())
    assert exact == pruned


@pytest.mark.parametrize("seed", range(40))
def test_ties_keep_value_and_root_move(seed):
    # Hojas de 0 a 2: muchos empates. Una rama cortada solo da una cota y no debe robar la jugada.
    rng = np.random.default_rng(seed)
    build = lambda d: int(rng.integers(3)) if d == 0 else [build(d - 1) for _ in range(3)]
    tree = build(4)
    exact, pruned = both(Tree(tree), Tree(tree).start())
    assert exact == pruned


def test_example_and_trace():
    assert minimax(Tree(EXAMPLE), (MAX, EXAMPLE), Count())[0] == 6
    steps = []
    trace_root(EXAMPLE, lambda *step: steps.append(step))
    assert [s[2] for s in steps] == [6, 8, 7, 4, 3]
    assert leaves_seen(EXAMPLE) == 5


@pytest.mark.parametrize("branching,depth", [(2, 4), (3, 4), (4, 4), (3, 3), (4, 5)])
def test_perfect_order_reaches_the_formula(branching, depth):
    tree = ordered(random_tree(np.random.default_rng(1), branching, depth), True)[1]
    assert leaves_seen(tree) == branching ** ((depth + 1) // 2) + branching ** (depth // 2) - 1


def test_tictactoe_is_a_draw_and_methods_agree():
    g = TicTacToe()
    assert both(g, g.start()) == ((0, 0), (0, 0))


def test_tictactoe_random_positions():
    g = TicTacToe()
    for seed in range(60):
        rng, state = np.random.default_rng(seed), g.start()
        for _ in range(int(rng.integers(2, 6))):
            if g.over(state):
                break
            state = g.result(state, int(rng.choice(g.actions(state))))
        exact, pruned = both(g, state)
        assert exact == pruned


def test_four_against_the_slow_way():
    lines = [[(c + i * dc, r + i * dr) for i in range(4)]
             for c, r, (dc, dr) in itertools.product(range(COLUMNS), range(ROWS), ((0, 1), (1, 0), (1, 1), (1, -1)))]
    lines = [l for l in lines if all(c < COLUMNS and 0 <= r < ROWS for c, r in l)]
    assert len(lines) == 69
    for seed in range(400):
        rng = np.random.default_rng(seed)
        cells = {(c, r) for c in range(COLUMNS) for r in range(ROWS) if rng.random() < 0.45}
        stones = sum(1 << (7 * c + r) for c, r in cells)
        assert four(stones) == any(all(cell in cells for cell in line) for line in lines)


def test_connect_four_rules():
    g = ConnectFour()
    state = play([3] * 6)
    assert 3 not in g.actions(state) and len(g.actions(state)) == 6
    assert g.utility(play([0, 1, 0, 1, 0, 1, 0])) == 1
    assert g.utility(play([6, 0, 1, 0, 1, 0, 1, 0])) == -1
    with pytest.raises(ValueError):
        play([3] * 7)


@pytest.mark.parametrize("depth", range(1, 5))
def test_search_prunes_without_changing_anything(depth):
    g = ConnectFour()
    for state in positions(10, 8):
        full, cut = Count(), Count()
        assert search(g, state, depth, center, full, prune=False) == search(g, state, depth, center, cut)
        assert cut.nodes <= full.nodes


def test_search_wins_and_blocks_for_both():
    g = ConnectFour(CENTER_FIRST)
    assert search(g, play([0, 1, 0, 1, 0, 1]), 3, center, Count())[1] == 0  # X gana ya
    assert search(g, play([0, 1, 0, 1, 0]), 3, center, Count())[1] == 0  # O bloquea
    assert search(g, play([6, 0, 1, 0, 1, 0, 2]), 3, center, Count())[1] == 0  # O gana ya
    assert search(g, play([6, 0, 5, 0, 1, 0]), 3, center, Count())[1] == 0  # X bloquea


def test_prefers_the_faster_win():
    g = ConnectFour(CENTER_FIRST)
    assert search(g, play([0, 1, 0, 1, 0, 1]), 5, center, Count())[0] == WIN + 4


def test_horizon():
    g, state = ConnectFour(CENTER_FIRST), play(MOVES)
    shallow, deep = (search(g, state, d, center, Count())[1] for d in (3, 6))
    assert forced_loss(state, shallow) and not forced_loss(state, deep)


def test_matches_are_fair():
    openings = [opening(s) for s in range(4)]
    won, drawn, lost = match(fixed(2), fixed(2), openings)
    assert won == lost and won + drawn + lost == 8
    assert game(fixed(2), fixed(1), openings[0]) in (-1, 0, 1)
