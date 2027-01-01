"""La cadena de la bomba sin sensor: a dónde tiende."""

import numpy as np

from pump import PUMP


def stationary(move: np.ndarray) -> np.ndarray:
    """La distribución que no cambia al dar un paso: p = p @ move, con suma 1."""
    n = len(move)
    equations = np.vstack([move.T - np.eye(n), np.ones(n)])
    return np.linalg.lstsq(equations, np.append(np.zeros(n), 1), rcond=None)[0]


def main() -> None:
    print(f"{'paso':>5} {'si empieza bien':>16} {'si empieza en falla':>20}")
    a, b = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    for t in range(1, 21):
        if t in (1, 2, 3, 5, 10, 20):
            print(f"{t:5} {a[1]:16.4f} {b[1]:20.4f}")
        a, b = a @ PUMP.move, b @ PUMP.move
    print(f"Estacionaria: P(falla) = {stationary(PUMP.move)[1]:.4f}")


if __name__ == "__main__":
    main()
