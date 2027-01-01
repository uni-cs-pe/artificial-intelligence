"""Mide el motor del laboratorio: nodos por profundidad y un torneo con presupuesto fijo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from connect4 import CENTER_FIRST, ConnectFour, center
from depth import match, opening
from engine import Engine, evaluate
from games import Count, search
from growth import MOVES, POSITIONS, positions

BUDGET = 1000


def nodes_table(deepest: int = 8) -> None:
    states = positions(POSITIONS, MOVES)
    game = ConnectFour(CENTER_FIRST)
    print(f"Nodos en promedio, {POSITIONS} posiciones, misma evaluación")
    print("profundidad   sin tabla   con tabla   iterativa (suma de todas)")
    for depth in range(4, deepest + 1):
        plain, table, iterative = Count(), 0, 0
        for state in states:
            search(game, state, depth, center, plain)
            engine = Engine(center)
            engine.search(state, depth)
            table += engine.nodes
            engine = Engine(center)
            for d in range(1, depth + 1):
                engine.search(state, d)
            iterative += engine.nodes
        print(f"{depth:11} {plain.nodes / POSITIONS:11,.0f} {table / POSITIONS:11,.0f} {iterative / POSITIONS:11,.0f}")


def player(evaluation, use_table=True):
    return lambda state: Engine(evaluation, use_table).choose(state, BUDGET)[0]


if __name__ == "__main__":
    nodes_table()
    openings = [opening(seed) for seed in range(20)]
    print(f"\nTorneo: {BUDGET} nodos por jugada, {2 * len(openings)} partidas")
    for name, a, b in (
        ("líneas contra centro", player(evaluate), player(center)),
        ("con tabla contra sin tabla", player(evaluate), player(evaluate, False)),
    ):
        won, drawn, lost = match(a, b, openings)
        print(f"{name:28} gana {won:2}, empata {drawn:2}, pierde {lost:2}")
