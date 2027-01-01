"""Pruebas del laboratorio. Revisan solution/ si existe y, si no, lab/."""

import sys
from pathlib import Path

import pytest

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / ("solution" if (HERE / "solution").exists() else "lab")))

from connect4 import CENTER_FIRST, ConnectFour, center, play
from engine import EXACT, LOWER, UPPER, WINDOWS, Engine, evaluate, ordered
from games import WIN, Count, search
from growth import positions

GAME = ConnectFour(CENTER_FIRST)


def test_evaluate_by_hand():
    assert evaluate((0, 0)) == 0
    assert evaluate(play([0, 6, 1, 6])) == 1 - 1  # dos abajo para X, dos en vertical para O
    assert evaluate(play([0, 6, 1, 6, 2])) == 5 + 1 - 1  # X X X . y . X X . .: una de tres y una de dos


def test_evaluate_is_symmetric():
    for mine, other in positions(20, 12):
        assert evaluate((mine, other)) == -evaluate((other, mine))


def test_ordered():
    assert ordered((0, 0)) == CENTER_FIRST
    assert ordered((0, 0), 6) == [6, 3, 2, 4, 1, 5, 0]
    full = play([3] * 6)
    assert ordered(full, 3) == [2, 4, 1, 5, 0, 6]


def test_store_kinds():
    engine = Engine()
    for value, kind in ((-5, UPPER), (-2, UPPER), (0, EXACT), (2, LOWER), (7, LOWER)):
        engine.store((0, 0), 3, value, 1, -2, 2)
        assert engine.table[(0, 0), 3] == (value, kind, 1)


@pytest.mark.parametrize("use_table", [False, True])
@pytest.mark.parametrize("depth", range(1, 7))
def test_same_value_as_plain_search(depth, use_table):
    for state in positions(10, 8):
        value, column = Engine(center, use_table).search(state, depth)
        assert value == search(GAME, state, depth, center, Count())[0]
        # La columna tiene que alcanzar ese valor.
        assert search(GAME, GAME.result(state, column), depth - 1, center, Count())[0] == value


def test_repeated_searches_stay_exact():
    # Con la tabla y las pistas de las vueltas anteriores, el valor no cambia.
    for state in positions(10, 10):
        engine = Engine(center)
        for depth in range(1, 7):
            assert engine.search(state, depth)[0] == search(GAME, state, depth, center, Count())[0]


def test_table_saves_nodes():
    with_table = without = 0
    for state in positions(5, 6):
        a, b = Engine(center), Engine(center, False)
        a.search(state, 7)
        b.search(state, 7)
        with_table, without = with_table + a.nodes, without + b.nodes
    assert with_table < 0.8 * without


def test_choose_respects_the_budget():
    engine = Engine()
    for state in positions(5, 6):
        column, depth = engine.choose(state, 500)
        assert column in GAME.actions(state) and depth >= 1
        assert engine.nodes <= 501
        # La columna es la de la última vuelta completa, no la de una a medias.
        again = Engine()
        for d in range(1, depth + 1):
            expected = again.search(state, d)[1]
        assert column == expected


def test_choose_wins_and_blocks():
    assert Engine().choose(play([0, 1, 0, 1, 0, 1]), 2000)[0] == 0
    assert Engine().choose(play([0, 1, 0, 1, 0]), 2000)[0] == 0
    assert Engine().choose(play([6, 0, 1, 0, 1, 0, 2]), 2000)[0] == 0


def test_there_are_69_windows():
    assert len(set(WINDOWS)) == 69 and all(w.bit_count() == 4 for w in WINDOWS)
