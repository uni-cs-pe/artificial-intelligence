"""Una fila de monedas: por turnos, cada uno se lleva la de una punta. Ejercicio resuelto 1."""

from games import MAX, MIN, Count, minimax

ROW = (3, 9, 1, 2)


class Coins:
    """Un estado es (a quién le toca, monedas que quedan, ventaja de MAX hasta aquí)."""

    def __init__(self, row=ROW):
        self.row = tuple(row)

    def start(self):
        return MAX, self.row, 0

    def player(self, state):
        return state[0]

    def actions(self, state):
        return ("izquierda", "derecha") if len(state[1]) > 1 else ("izquierda",)

    def result(self, state, action):
        mover, row, lead = state
        coin, rest = (row[0], row[1:]) if action == "izquierda" else (row[-1], row[:-1])
        return (MIN, rest, lead + coin) if mover == MAX else (MAX, rest, lead - coin)

    def over(self, state):
        return not state[1]

    def utility(self, state):
        return state[2]


def value(row, mover=MAX) -> int:
    """Ventaja final de MAX si quedan estas monedas y le toca a `mover`."""
    return minimax(Coins(), (mover, tuple(row), 0), Count())[0]


if __name__ == "__main__":
    best, action = minimax(Coins(), Coins().start(), Count())
    print(f"Fila {ROW}: conviene la {action}, ventaja {best}")
    print(f"Si empieza por la de 3: {3 + value(ROW[1:], MIN)}. Si empieza por la de 2: {2 + value(ROW[:-1], MIN)}")
    for length in range(1, 5):
        for i in range(5 - length):
            row = ROW[i:i + length]
            print(f"  quedan {str(row):14} ventaja de quien mueve: {value(row)}")
