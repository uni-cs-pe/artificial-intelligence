"""Medir las heurísticas. Corre cuando eight.py está completo."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))  # para importar astar.py

import numpy as np

from astar import astar, zero
from eight import GOAL, linear_conflict, manhattan, misplaced, successors

BOARDS = 10


def by_depth():
    """Todos los tableros que se pueden resolver, agrupados por su distancia a la meta."""
    layers, seen = [[GOAL]], {GOAL}
    while layers[-1]:
        layer = []
        for board in layers[-1]:
            for child, _ in successors(board):
                if child not in seen:
                    seen.add(child)
                    layer.append(child)
        layers.append(layer)
    return layers[:-1]


layers = by_depth()
print(f"Tableros con solución: {sum(map(len, layers))}. El más lejano está a {len(layers) - 1} movimientos")
rng = np.random.default_rng(2)
print(f"Expandidos en promedio, {BOARDS} tableros por profundidad")
print(f"{'d':>3} {'h = 0':>9} {'fuera de lugar':>15} {'Manhattan':>10} {'conflicto':>10}")
for depth in (4, 8, 12, 16, 20, 24):
    boards = [layers[depth][int(i)] for i in rng.integers(len(layers[depth]), size=BOARDS)]
    row = [np.mean([len(astar(b, lambda s: s == GOAL, successors, h).expanded) for b in boards])
           for h in (zero, misplaced, manhattan, linear_conflict)]
    print(f"{depth:3} {row[0]:9.0f} {row[1]:15.0f} {row[2]:10.0f} {row[3]:10.0f}")

# Para pensar: ¿por cuánto se multiplica cada columna al subir 4 en profundidad?
# ¿Por qué solo la mitad de los 9! = 362880 tableros tiene solución?
