"""El mismo tablero por varios caminos: cuántos se repiten en Conecta 4."""

from connect4 import ConnectFour, play


def layers(deepest: int) -> list[tuple[int, int]]:
    """Por profundidad desde el tablero vacío: (caminos, tableros distintos)."""
    game = ConnectFour()
    layer, out = {game.start(): 1}, []
    for _ in range(deepest + 1):
        out.append((sum(layer.values()), len(layer)))
        following = {}
        for state, paths in layer.items():
            if not game.over(state):
                for column in game.actions(state):
                    child = game.result(state, column)
                    following[child] = following.get(child, 0) + paths
        layer = following
    return out


if __name__ == "__main__":
    print("3, 0, 4 y 4, 0, 3 dan el mismo tablero:", play([3, 0, 4]) == play([4, 0, 3]))
    print("Conecta 4 desde el tablero vacío")
    print("jugadas     caminos   tableros   caminos por tablero")
    for depth, (paths, boards) in enumerate(layers(8)):
        print(f"{depth:7} {paths:11,} {boards:10,} {paths / boards:21.1f}")
