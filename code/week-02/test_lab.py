"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
from pathlib import Path

import pytest

from astar import astar

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "eight.py").exists() else "lab"
GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_eight", HERE / folder / "eight.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)


@pytest.fixture(scope="module")
def exact():
    """Costo real de cada tablero, por capas desde la meta. Los movimientos se pueden deshacer."""
    distance, layer = {GOAL: 0}, [GOAL]
    while layer:
        following = []
        for board in layer:
            for child, _ in lab.successors(board):
                if child not in distance:
                    distance[child] = distance[board] + 1
                    following.append(child)
        layer = following
    return distance


def test_successors():
    assert [b for b, _ in lab.successors((1, 2, 3, 4, 0, 5, 6, 7, 8))] == [
        (1, 0, 3, 4, 2, 5, 6, 7, 8), (1, 2, 3, 0, 4, 5, 6, 7, 8),
        (1, 2, 3, 4, 5, 0, 6, 7, 8), (1, 2, 3, 4, 7, 5, 6, 0, 8)]
    assert len(lab.successors((1, 2, 3, 0, 4, 5, 6, 7, 8))) == 3
    assert len(lab.successors((1, 2, 0, 3, 4, 5, 6, 7, 8))) == 2
    assert all(cost == 1 for _, cost in lab.successors(GOAL))


def test_half_of_the_boards_are_reachable(exact):
    assert len(exact) == 181_440 and max(exact.values()) == 31


def test_heuristics_by_hand():
    board = (2, 1, 3, 4, 5, 6, 0, 8, 7)
    assert (lab.misplaced(board), lab.manhattan(board), lab.linear_conflict(board)) == (3, 4, 8)
    assert [f(GOAL) for f in (lab.misplaced, lab.manhattan, lab.linear_conflict)] == [0, 0, 0]
    assert lab.manhattan((3, 2, 1, 4, 5, 6, 7, 8, 0)) == 4
    assert lab.linear_conflict((3, 2, 1, 4, 5, 6, 7, 8, 0)) == 8, "con 3 2 1 tienen que salir dos piezas"
    assert lab.linear_conflict((4, 2, 3, 1, 5, 6, 7, 8, 0)) == 4, "también hay conflictos en las columnas"


@pytest.mark.parametrize("name", ["misplaced", "manhattan", "linear_conflict"])
def test_admissible_and_consistent(exact, name):
    h = getattr(lab, name)
    for board in list(exact)[::23]:
        value = h(board)
        assert value <= exact[board], f"{name} sobreestima en {board}"
        for child, step in lab.successors(board):
            assert value <= step + h(child), f"{name} no es consistente en {board}"


def test_each_heuristic_dominates_the_previous(exact):
    better = 0
    for board in list(exact)[::23]:
        a, b, c = lab.misplaced(board), lab.manhattan(board), lab.linear_conflict(board)
        assert a <= b <= c
        better += c > b
    assert better > 1000


def test_astar_finds_the_shortest(exact):
    far = [b for b, d in exact.items() if d == 22][:5]
    for board in far:
        r = astar(board, lambda s: s == GOAL, lab.successors, lab.linear_conflict)
        assert r.cost == 22


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
def test_starter_is_unfinished():
    starter = load("lab")
    for f in (starter.successors, starter.misplaced, starter.manhattan, starter.linear_conflict):
        with pytest.raises(NotImplementedError):
            f(GOAL)
