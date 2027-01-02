"""Un filtro de 3 x 3 que se desliza por una imagen pequeña."""

import numpy as np

EDGE = np.array([[-1, 0, 1]] * 3)               # claro a la derecha, oscuro a la izquierda
WALL = np.array([[0, 0, 1, 1, 1, 1]] * 5)       # una pared que empieza en la tercera columna
MOVED = np.array([[0, 0, 0, 1, 1, 1]] * 5)      # la misma, un píxel a la derecha


def slide(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """La suma ponderada en cada posición donde el filtro cabe entero."""
    r, c = kernel.shape
    return np.array([[int((image[i:i + r, j:j + c] * kernel).sum()) for j in range(image.shape[1] - c + 1)]
                     for i in range(image.shape[0] - r + 1)])


if __name__ == "__main__":
    print("Borde vertical en la pared:\n", slide(WALL, EDGE))
    print("La pared corrida un píxel:\n", slide(MOVED, EDGE))
    print("El mismo filtro, acostado:\n", slide(WALL, EDGE.T))
