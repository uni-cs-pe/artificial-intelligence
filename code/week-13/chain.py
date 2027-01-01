"""Un pasillo de cuatro celdas, A-B-C-H: las actualizaciones de Q-learning a mano."""

import numpy as np

STATES = "ABCH"
ETA, GAMMA = 0.5, 0.9


def walk(episodes: int) -> list[tuple[int, str, float, float, np.ndarray]]:
    """Siempre avanza. Cada fila: episodio, celda, objetivo, valor nuevo y tabla Q(·, avanzar)."""
    Q, rows = np.zeros(4), []
    for episode in range(1, episodes + 1):
        for s in range(3):
            finished = s + 1 == 3
            reward = 10.0 if finished else -1.0
            target = reward + (0 if finished else GAMMA * max(Q[s + 1], 0.0))  # retroceder vale 0
            Q[s] += ETA * (target - Q[s])
            rows.append((episode, STATES[s], target, float(Q[s]), Q.copy()))
    return rows


if __name__ == "__main__":
    print("episodio  celda  objetivo   Q(A)    Q(B)    Q(C)")
    rows = walk(30)
    for episode, cell, target, _, Q in rows[:9] + rows[-1:]:
        print(f"{episode:8} {cell:>6} {target:9.3f} " + " ".join(f"{x:7.3f}" for x in Q[:3]))
