"""El piso de un edificio y una persona que camina por él. Todo es simulado. No hay que cambiar este archivo.

La persona lleva un aparato que en cada paso dice cuál de las seis balizas suena más fuerte. A veces se
equivoca y a veces no llega nada (None).
"""

import numpy as np

from hmm import HMM, simulate

PLAN = """
##############
#....#....#..#
#....#.......#
#.........#..#
###.####.##.##
#....#....#..#
#............#
##############
""".strip().splitlines()
CELLS = [(r, c) for r, row in enumerate(PLAN) for c, ch in enumerate(row) if ch == "."]
BEACONS = [(1, 1), (1, 7), (1, 12), (6, 1), (6, 7), (6, 12)]


def building(stay: float = 0.2, right: float = 0.7) -> HMM:
    """stay: probabilidad de no moverse. right: probabilidad de oír la baliza más cercana."""
    index = {cell: i for i, cell in enumerate(CELLS)}
    n, k = len(CELLS), len(BEACONS)
    move, sense = np.zeros((n, n)), np.full((n, k), (1 - right) / (k - 1))
    for i, (r, c) in enumerate(CELLS):
        near = [index[q] for q in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)) if q in index]
        move[i, i] = stay
        move[i, near] = (1 - stay) / len(near)
        sense[i, min(range(k), key=lambda b: abs(BEACONS[b][0] - r) + abs(BEACONS[b][1] - c))] = right
    return HMM(tuple(map(str, CELLS)), tuple(f"baliza {b}" for b in range(k)), np.full(n, 1 / n), move, sense)


def walk(hmm: HMM, steps: int, seed: int, lost: float = 0.3) -> tuple[list[int], list[int | None]]:
    """(celdas verdaderas, señales); cada señal se pierde con probabilidad `lost`."""
    rng = np.random.default_rng(seed)
    states, seen = simulate(hmm, steps, rng)
    return states, [None if rng.random() < lost else e for e in seen]


def draw(belief: np.ndarray, state: int) -> str:
    """El piso con la creencia de 0 a 9 en cada celda y la persona en @."""
    rows = [list(row) for row in PLAN]
    for (r, c), p in zip(CELLS, belief):
        rows[r][c] = str(min(9, int(10 * p / belief.max()))) if p > 0 else "."
    r, c = CELLS[state]
    rows[r][c] = "@"
    return "\n".join("".join(row) for row in rows)
