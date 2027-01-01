"""Una cuadrícula después de un sismo simulado: cada paso puede desviarse.

'I' es el inicio, 'H' el hospital, 'X' un derrumbe y '#' una manzana cerrada.
"""

from dataclasses import dataclass

import numpy as np

from mdp import MDP, policy_iteration, q_values, value_iteration

MAP = ("...H",
       ".#.X",
       "....",
       "I.#.")
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # norte, este, sur, oeste
ARROWS = "↑→↓←"
GAMMA = 0.95


@dataclass(frozen=True)
class Grid:
    rows: tuple[str, ...]
    cells: tuple[tuple[int, int], ...]
    mdp: MDP

    def index(self, letter: str) -> int:
        return next(i for i, (r, c) in enumerate(self.cells) if self.rows[r][c] == letter)

    def is_end(self, s: int) -> bool:
        r, c = self.cells[s]
        return self.rows[r][c] in "HX"

    def draw(self, policy: np.ndarray) -> str:
        lines = [list(row) for row in self.rows]
        for s, (r, c) in enumerate(self.cells):
            if not self.is_end(s):
                lines[r][c] = ARROWS[policy[s]]
        return "\n".join("  " + " ".join(line) for line in lines)


def make_grid(rows=MAP, step: float = -1.0, prize: float = 20.0, penalty: float = 20.0,
              slip: float = 0.2, bonus: dict[str, float] | None = None) -> Grid:
    """`slip` se reparte entre los dos lados. Chocar con un borde es quedarse.

    `bonus` da una recompensa extra por ENTRAR a una celda con esa letra.
    """
    cells = tuple((r, c) for r, row in enumerate(rows) for c, x in enumerate(row) if x != "#")
    where = {cell: i for i, cell in enumerate(cells)}
    extra = {"H": prize, "X": -penalty} | (bonus or {})
    P, R = np.zeros((4, len(cells), len(cells))), np.zeros((4, len(cells), len(cells)))
    for s, (r, c) in enumerate(cells):
        if rows[r][c] in "HX":
            P[:, s, s] = 1
            continue
        for a in range(4):
            for turn, p in ((0, 1 - slip), (1, slip / 2), (3, slip / 2)):
                dr, dc = MOVES[(a + turn) % 4]
                t = where.get((r + dr, c + dc), s)
                P[a, s, t] += p
                x, y = cells[t]
                R[a, s, t] = step + (extra.get(rows[x][y], 0) if t != s else 0)
    return Grid(tuple(rows), cells, MDP(P, R))


def table(grid: Grid, V: np.ndarray) -> str:
    lines = [["   ####"] * len(grid.rows[0]) for _ in grid.rows]
    for s, (r, c) in enumerate(grid.cells):
        lines[r][c] = f"{V[s]:7.2f}"
    return "\n".join("".join(line) for line in lines)


def main() -> None:
    grid = make_grid()
    V, history = value_iteration(grid.mdp, GAMMA)
    for k in (1, 2, 3):
        print(f"Barrido {k}\n{table(grid, history[k])}")
    print(f"Barrido {len(history) - 1}, el último\n{table(grid, V)}")
    print(grid.draw(q_values(grid.mdp, V, GAMMA).argmax(axis=0)))
    policy, W, steps = policy_iteration(grid.mdp, GAMMA)
    print(f"Iteración de políticas: {len(steps)} políticas evaluadas; diferencia máxima {np.abs(V - W).max():.0e}")
    final = history[-1]
    settled = next(k for k in range(len(history)) if all(
        (q_values(grid.mdp, h, GAMMA).argmax(axis=0) == policy)[[s for s in range(len(V)) if not grid.is_end(s)]].all()
        for h in history[k:]))
    print(f"La política ya no cambia desde el barrido {settled}; ahí el error de los valores es {np.abs(history[settled] - final).max():.2f}")


if __name__ == "__main__":
    main()
