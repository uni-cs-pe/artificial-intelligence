"""Dos montones de piedras: un juego tan chico que cabe entero en un dibujo.

Por turnos, cada uno saca las piedras que quiera de UN montón, al menos una.
Gana quien saca la última.
"""

from games import MAX, MIN, Count, minimax


class Piles:
    """Un estado es (a quién le toca, montones). Una acción es (montón, cuántas piedras)."""

    def __init__(self, *piles: int):
        self.piles = piles

    def start(self):
        return MAX, self.piles

    def player(self, state):
        return state[0]

    def actions(self, state):
        return [(i, n) for i, pile in enumerate(state[1]) for n in range(1, pile + 1)]

    def result(self, state, action):
        (mover, piles), (i, n) = state, action
        return (MIN if mover == MAX else MAX), piles[:i] + (piles[i] - n,) + piles[i + 1:]

    def over(self, state):
        return not any(state[1])

    def utility(self, state):
        return -1 if state[0] == MAX else 1  # ganó quien acaba de jugar


def strategy(game, state) -> dict:
    """Qué juega MAX en cada estado al que puede llegar, si sigue minimax."""
    if game.over(state):
        return {}
    if game.player(state) == MAX:
        action = minimax(game, state, Count())[1]
        return {state: action, **strategy(game, game.result(state, action))}
    plan = {}
    for action in game.actions(state):
        plan |= strategy(game, game.result(state, action))
    return plan


def copy_plan(game, state) -> bool:
    """¿Gana siempre quien juega segundo si deja iguales los dos montones? Prueba todas las respuestas."""
    for i, n in game.actions(state):
        answered = game.result(game.result(state, (i, n)), (1 - i, n))
        if not game.over(answered) and not copy_plan(game, answered):
            return False
    return True


if __name__ == "__main__":
    game, count = Piles(2, 1), Count()
    value, action = minimax(game, game.start(), count)
    print(f"Montones de 2 y 1: valor {value}, MAX saca {action[1]} del montón {'AB'[action[0]]}. Nodos: {count.nodes}")
    for (_, piles), (i, n) in strategy(game, game.start()).items():
        print(f"  con {piles} saca {n} de {'AB'[i]}")
    print("\nValor para quien empieza, según los dos montones")
    print("     " + "".join(f"{b:4}" for b in range(6)))
    for a in range(6):
        row = [minimax(Piles(a, b), Piles(a, b).start(), Count())[0] if a + b else None for b in range(6)]
        print(f"{a:4} " + "".join(f"{'' if v is None else v:4}" for v in row))
