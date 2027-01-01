"""Una neurona: regresión logística con descenso de gradiente, primero a mano."""

import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Promedio de -log(probabilidad que se le dio a la respuesta correcta)."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def fit(X: np.ndarray, y: np.ndarray, eta: float, steps: int) -> tuple[np.ndarray, float, list[float]]:
    """Descenso de gradiente. Devuelve pesos, sesgo y la pérdida antes de cada paso."""
    w, b, history = np.zeros(X.shape[1]), 0.0, []
    for _ in range(steps):
        p = sigmoid(X @ w + b)
        history.append(log_loss(p, y))
        error = p - y
        w -= eta * X.T @ error / len(y)
        b -= eta * error.mean()
    return w, b, history


# Cuatro reportes: horas sin luz y llamadas del barrio; ¿hacía falta una brigada?
X = np.array([[1.0, 0.0], [2.0, 1.0], [0.0, 2.0], [3.0, 3.0]])
Y = np.array([0, 0, 1, 1])


def main() -> None:
    p = sigmoid(X @ np.zeros(2))
    print("Probabilidades al empezar:", p)
    print("Gradiente de w:", X.T @ (p - Y) / 4, "  de b:", (p - Y).mean())
    for eta in (0.5, 8.0):
        print(f"Con eta = {eta}")
        for steps in (1, 2, 3, 10, 100, 1000):
            w, b, _ = fit(X, Y, eta, steps)
            print(f"  {steps:4} pasos  w = [{w[0]:7.3f} {w[1]:7.3f}]  b = {b:7.3f}  pérdida {log_loss(sigmoid(X @ w + b), Y):.4f}")


if __name__ == "__main__":
    main()
