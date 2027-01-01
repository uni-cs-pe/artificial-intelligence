"""El efecto horizonte: una posición donde mirar 3 jugadas lleva a una derrota forzada.

Se buscó a propósito entre posiciones al azar; no es lo que pasa siempre.
"""

from connect4 import CENTER_FIRST, ConnectFour, center, play, show
from games import WIN, Count, search

MOVES = [6, 2, 6, 5, 4, 4, 2, 4, 5, 5]
GAME = ConnectFour(CENTER_FIRST)


def forced_loss(state, column: int, depth: int = 5) -> bool:
    """¿Después de esa jugada de MAX, MIN gana dentro de `depth` jugadas, haga lo que haga MAX?"""
    return search(GAME, GAME.result(state, column), depth, center, Count())[0] <= -WIN


def losing_line(state) -> list[int]:
    """Lo que se juega si X mira 3 jugadas al principio y después los dos juegan lo mejor que ven a 6."""
    line, depth = [], 3
    while not GAME.over(state):
        column = search(GAME, state, depth, center, Count())[1]
        line.append(column)
        state, depth = GAME.result(state, column), 6
    return line


if __name__ == "__main__":
    state = play(MOVES)
    print(show(state))
    print("\nLe toca a X. profundidad, columna elegida, valor y nodos")
    for depth in range(1, 9):
        count = Count()
        value, column = search(GAME, state, depth, center, count)
        print(f"{depth:3} {column:4} {value:6} {count.nodes:7}")
    losing = [c for c in sorted(GAME.actions(state)) if forced_loss(state, c)]
    print(f"\nColumnas con las que O gana a la fuerza en 5 jugadas o menos: {losing}")
    print(f"Partida si X juega lo que ve a profundidad 3: {losing_line(state)}")
