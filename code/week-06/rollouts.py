"""Lo que dicen las partidas al azar, y lo que no: ruido y sesgo en tres en raya."""

import random
from fractions import Fraction
from functools import cache

from games import Count, minimax
from mcts import mcts, simulate
from tictactoe import TicTacToe

GAME = TicTacToe()
CORNER = "X.O......"  # X abrió en una esquina y O respondió en la otra de la misma fila. Le toca a X


@cache
def random_score(state) -> Fraction:
    """Puntaje medio exacto de X si los dos juegan al azar: 1 por ganar, 1/2 por empatar."""
    if GAME.over(state):
        return Fraction(1 + GAME.utility(state), 2)
    actions = GAME.actions(state)
    return sum(random_score(GAME.result(state, a)) for a in actions) / len(actions)


def true_value(state) -> int:
    return minimax(GAME, state, Count())[0]


def flat(state, per_action: int, rng) -> int:
    """Prueba cada jugada las mismas veces y elige la de mejor promedio."""
    def total(action):
        after = GAME.result(state, action)
        return sum(simulate(GAME, after, rng) for _ in range(per_action))
    totals = {a: total(a) for a in GAME.actions(state)}
    return max(totals, key=totals.get)


def winners(state) -> set[int]:
    return {a for a in GAME.actions(state) if true_value(GAME.result(state, a)) == 1}


BUDGETS = (70, 140, 280, 560, 1120, 2240)


def compare(seeds: int = 100, budgets=BUDGETS) -> dict[str, list[int]]:
    """En cuántas semillas elige una jugada que gana, con las mismas simulaciones en total."""
    good, share = winners(CORNER), len(GAME.actions(CORNER))
    return {
        "a partes iguales": [sum(flat(CORNER, n // share, random.Random(s)) in good for s in range(seeds)) for n in budgets],
        "MCTS": [sum(mcts(GAME, CORNER, n, random.Random(s)) in good for s in range(seeds)) for n in budgets],
    }


def spread(per_action: int, seeds: int = 200) -> tuple[float, float]:
    """Mínimo y máximo del puntaje estimado para el centro, entre semillas."""
    after = GAME.result(CORNER, 4)
    scores = []
    for seed in range(seeds):
        rng = random.Random(seed)
        scores.append(sum((1 + simulate(GAME, after, rng)) / 2 for _ in range(per_action)) / per_action)
    return min(scores), max(scores)


if __name__ == "__main__":
    print("X juega   puntaje si los dos siguen al azar   con juego perfecto")
    for action in GAME.actions(CORNER):
        after = GAME.result(CORNER, action)
        print(f"{action:7} {float(random_score(after)):20.3f}                  {({1: 'gana', 0: 'empata', -1: 'pierde'})[true_value(after)]}")
    print("\nEl centro, estimado con 200 semillas")
    for n in (10, 100, 1000):
        low, high = spread(n)
        print(f"{n:5} partidas: entre {low:.2f} y {high:.2f}")
    print("\nDe 100 semillas, en cuántas elige una jugada que gana")
    print(f"{'simulaciones en total':24}" + "".join(f"{n:6}" for n in BUDGETS))
    for name, hits in compare().items():
        print(f"{name:24}" + "".join(f"{h:6}" for h in hits))
