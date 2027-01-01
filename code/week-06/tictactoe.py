"""Copia de la semana 5.

Tres en raya: minimax llega hasta el final de todas las partidas."""

from games import MAX, Count, alphabeta, minimax

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


class TicTacToe:
    """Un estado es un texto de 9 letras: X juega primero y es MAX, O es MIN y "." está libre."""

    def start(self):
        return "." * 9

    def player(self, state):
        return state.count("X") - state.count("O")  # 0 si hay igual número: le toca a X

    def actions(self, state):
        return [i for i, mark in enumerate(state) if mark == "."]

    def result(self, state, action):
        mark = "X" if self.player(state) == MAX else "O"
        return state[:action] + mark + state[action + 1:]

    def winner(self, state):
        for a, b, c in LINES:
            if state[a] != "." and state[a] == state[b] == state[c]:
                return state[a]
        return None

    def over(self, state):
        return "." not in state or self.winner(state) is not None

    def utility(self, state):
        return {"X": 1, "O": -1, None: 0}[self.winner(state)]


def show(state: str) -> str:
    return "\n".join(" ".join(state[r:r + 3]) for r in (0, 3, 6))


if __name__ == "__main__":
    game = TicTacToe()
    for name, method in (("minimax", minimax), ("alfa-beta", alphabeta)):
        count = Count()
        value, action = method(game, game.start(), count)
        print(f"{name:10} valor {value}, primera jugada {action}, nodos {count.nodes:7}")
