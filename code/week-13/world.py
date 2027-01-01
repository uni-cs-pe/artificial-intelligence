"""Un mundo de celdas en el que solo se puede probar: actuar y ver qué pasa.

Es la cuadrícula de la semana 12, vista desde adentro. Quien aprende usa
`restart` y `act`; no puede mirar las probabilidades. Los arreglos P y R se
construyen aparte, en `model`, solo para comparar lo aprendido con lo exacto.
"""

import numpy as np

MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))  # norte, este, sur, oeste
ARROWS = "↑→↓←"
NEIGHBORHOOD = ("...H",
                ".#.X",
                "....",
                "I.#.")


class World:
    def __init__(self, rows=NEIGHBORHOOD, prizes=None, step: float = -1.0, slip: float = 0.2):
        """`prizes` dice cuánto se suma al ENTRAR a cada letra; todas terminan el episodio."""
        self.rows = tuple(rows)
        self.prizes = prizes or {"H": 20.0, "X": -20.0}
        self.step, self.slip = step, slip
        self.cells = [(r, c) for r, row in enumerate(rows) for c, x in enumerate(row) if x != "#"]
        self.where = {cell: i for i, cell in enumerate(self.cells)}
        self.start = next(i for i, (r, c) in enumerate(self.cells) if rows[r][c] == "I")
        self.ends = [rows[r][c] in self.prizes for r, c in self.cells]
        self.state = self.start

    def __len__(self) -> int:
        return len(self.cells)

    def restart(self, state: int | None = None) -> int:
        self.state = self.start if state is None else state
        return self.state

    def outcome(self, s: int, direction: int) -> tuple[int, float]:
        r, c = self.cells[s]
        dr, dc = MOVES[direction]
        t = self.where.get((r + dr, c + dc), s)
        x, y = self.cells[t]
        return t, self.step + self.prizes.get(self.rows[x][y], 0.0)

    def act(self, action: int, rng: np.random.Generator) -> tuple[float, bool]:
        """Ejecuta la acción: cambia `state` y devuelve (recompensa, ¿terminó?)."""
        u = rng.random()
        turn = 0 if u >= self.slip else 1 if u < self.slip / 2 else 3
        self.state, reward = self.outcome(self.state, (action + turn) % 4)
        return reward, self.ends[self.state]

    def model(self) -> tuple[np.ndarray, np.ndarray]:
        """P[a, s, t] y la recompensa esperada r[a, s]. No es para quien aprende."""
        P, r = np.zeros((4, len(self), len(self))), np.zeros((4, len(self)))
        for s in range(len(self)):
            for a in range(4):
                if self.ends[s]:
                    P[a, s, s] = 1
                    continue
                for turn, p in ((0, 1 - self.slip), (1, self.slip / 2), (3, self.slip / 2)):
                    t, reward = self.outcome(s, (a + turn) % 4)
                    P[a, s, t] += p
                    r[a, s] += p * reward
        return P, r

    def draw(self, policy) -> str:
        lines = [list(row) for row in self.rows]
        for s, (r, c) in enumerate(self.cells):
            if not self.ends[s]:
                lines[r][c] = ARROWS[policy[s]]
        return "\n".join("  " + " ".join(line) for line in lines)


def exact_q(world: World, gamma: float, sweeps: int = 2000) -> np.ndarray:
    """Q*[s, a] con iteración de valores, conociendo el modelo."""
    P, r = world.model()
    V = np.zeros(len(world))
    for _ in range(sweeps):
        V = (r + gamma * P @ V).max(axis=0)
    return (r + gamma * P @ V).T


def policy_value(world: World, policy, gamma: float) -> float:
    """El valor exacto de una política desde el inicio: sirve para calificarla sin ruido."""
    P, r = world.model()
    states = np.arange(len(world))
    return float(np.linalg.solve(np.eye(len(world)) - gamma * P[policy, states], r[policy, states])[world.start])
