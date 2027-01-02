"""¿En cuántas posiciones mirar más lejos cambia una mala jugada por una buena?

Con pocas casillas libres se puede saber el resultado exacto de cada columna. Con eso
se cuenta cuántas veces la búsqueda corta elige una columna que no pierde nada.

`python decisions.py 16 7` repite la cuenta con 16 casillas libres y hasta profundidad 7.
"""

import sys

from connect4 import COLUMNS, ROWS, center
from depth import GAME, fixed, opening
from games import MAX, Count, search
from growth import positions

AMOUNT, LEFT, DEEPEST = 80, 14, 6


def nothing(state) -> int:
    """La evaluación que no sabe nada."""
    return 0


def played(left: int, amount: int = AMOUNT) -> list:
    """Posiciones distintas de partidas: cuatro jugadas al azar y después los dos miran 2 jugadas.

    Aperturas diferentes pueden desembocar en el mismo tablero: se cuenta una sola vez.
    """
    out, seed, mover = [], 0, fixed(2)
    while len(out) < amount:
        state = opening(seed)
        while not GAME.over(state) and (state[0] | state[1]).bit_count() < COLUMNS * ROWS - left:
            state = GAME.result(state, mover(state))
        if not GAME.over(state) and state not in out:
            out.append(state)
        seed += 1
    return out


def outcomes(state) -> dict[int, int]:
    """Con juego perfecto después de cada columna: 1 si gana quien mueve, 0 empate, -1 si pierde."""
    sign = 1 if GAME.player(state) == MAX else -1
    exact = lambda column: search(GAME, GAME.result(state, column), COLUMNS * ROWS, nothing, Count(), -1, 1)[0]
    return {c: sign * max(-1, min(1, exact(c))) for c in GAME.actions(state)}


def critical(states) -> list:
    """Las posiciones donde alguna columna es peor que otra, con el resultado de cada una."""
    pairs = [(state, outcomes(state)) for state in states]
    return [(state, result) for state, result in pairs if len(set(result.values())) > 1]


def good(cases, depth: int, evaluate=center) -> int:
    """Cuántas veces la columna elegida consigue el mejor resultado posible."""
    mover = fixed(depth, evaluate)
    return sum(result[mover(state)] == max(result.values()) for state, result in cases)


def by_chance(cases) -> float:
    """Cuántas acertaría, en promedio, quien elige una columna al azar."""
    return sum(sum(v == max(result.values()) for v in result.values()) / len(result) for _, result in cases)


def table(left: int = LEFT, deepest: int = DEEPEST) -> dict:
    """Por origen: (posiciones donde importa, aciertos al azar, aciertos por profundidad)."""
    groups = {"jugadas al azar": positions(AMOUNT, COLUMNS * ROWS - left), "de partidas": played(left)}
    out = {}
    for name, states in groups.items():
        cases = critical(states)
        out[name] = len(cases), by_chance(cases), [good(cases, d) for d in range(1, deepest + 1)]
    return out


if __name__ == "__main__":
    left, deepest = map(int, sys.argv[1:3] or (LEFT, DEEPEST))
    print(f"Conecta 4 con {left} casillas libres, {AMOUNT} posiciones de cada tipo")
    print("posiciones       importa en   al azar   con profundidad 1, 2, 3...")
    for name, (total, chance, hits) in table(left, deepest).items():
        print(f"{name:16} {total:10} {chance:9.1f}   " + "".join(f"{n:4}" for n in hits))
