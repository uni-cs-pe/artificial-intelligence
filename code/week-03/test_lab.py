"""Pruebas del laboratorio. Revisa solution/ si existe; si no, lab/."""

import importlib.util
from pathlib import Path

import pytest

HERE = Path(__file__).parent
FOLDER = "solution" if (HERE / "solution" / "sudoku.py").exists() else "lab"


def load(folder):
    spec = importlib.util.spec_from_file_location(f"{folder}_sudoku", HERE / folder / "sudoku.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


lab = load(FOLDER)
PUZZLES = [line.split()[1] for line in (HERE / "lab" / "puzzles.txt").read_text(encoding="utf-8").split("\n")
           if line and not line.startswith("#")]


def valid(solution, puzzle):
    grid = [int(ch) for ch in solution]
    return (all(p in (".", s) for p, s in zip(puzzle, solution))
            and all(sorted(grid[c] for c in unit) == list(range(1, 10)) for unit in lab.UNITS))


def test_peers():
    assert all(len(lab.peers(c)) == 20 and c not in lab.peers(c) for c in range(81))
    assert list(lab.peers(0)) == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 19, 20, 27, 36, 45, 54, 63, 72]


def test_propagate_chains():
    # Con 1 a 7 en la fila, un 8 más abajo en la columna 7 obliga a poner 9 arriba y 8 a su lado.
    domains, saved = lab.start_domains("1234567.." + "." * 72), []
    assert lab.propagate(domains, range(81), saved)
    assert domains[7] == domains[8] == [8, 9] and domains[9] == [4, 5, 6, 7, 8, 9]
    domains[43] = [8]
    assert lab.propagate(domains, [43], saved)
    assert domains[7] == [9] and domains[8] == [8]


def test_propagate_reports_failure():
    domains = lab.start_domains("12345678." + "." * 8 + "9" + "." * 63)
    assert lab.propagate(domains, range(81), []) is False


def test_undo_restores_everything():
    for text in PUZZLES[::3]:
        domains, saved = lab.start_domains(text), []
        before = [list(d) for d in domains]
        lab.propagate(domains, range(81), saved)
        lab.only_place(domains, saved)
        lab.undo(domains, saved)
        assert domains == before


def test_only_place():
    # El 5 falta en el primer bloque y las filas 1 y 2 ya lo tienen: solo cabe en una casilla.
    text = list("." * 81)
    for cell, digit in ((9 + 4, "5"), (18 + 7, "5"), (1, "1"), (2, "2")):
        text[cell] = digit
    domains, saved = lab.start_domains("".join(text)), []
    assert lab.propagate(domains, range(81), saved) and len(domains[0]) > 1
    assert lab.only_place(domains, saved) and domains[0] == [5]


@pytest.mark.parametrize("hidden", [False, True])
def test_solutions(hidden):
    for text in PUZZLES:
        found, assignments = lab.solutions(text, limit=2, hidden=hidden)
        assert len(found) == 1 and valid(found[0], text)


def test_search_is_needed_and_helped():
    plain = sum(lab.solutions(t, hidden=False)[1] for t in PUZZLES)
    full = sum(lab.solutions(t)[1] for t in PUZZLES)
    assert full < plain


def test_many_solutions_and_none():
    found, _ = lab.solutions("." * 81, limit=3)
    assert len(set(found)) == 3 and all(valid(s, "." * 81) for s in found)
    assert lab.solutions("11" + "." * 79)[0] == []
    assert lab.solutions("12345678." + "." * 8 + "9" + "." * 63)[0] == []


@pytest.mark.skipif(FOLDER == "lab", reason="solo con la solución")
def test_starter_is_unfinished():
    starter = load("lab")
    with pytest.raises(NotImplementedError):
        starter.solutions(PUZZLES[0])
