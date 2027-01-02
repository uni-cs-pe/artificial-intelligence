"""Aprender una recompensa de comparaciones, y qué pasa si quien compara no puede comprobar.

Cada respuesta simulada tiene dos features: si es correcta y si suena segura.
"""

import numpy as np

CORRECT_BUT_UNSURE = np.array([1.0, 0.0])
WRONG_BUT_SURE = np.array([0.0, 1.0])


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def compare(n: int, can_check: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """n pares (a, b) y quién ganó. Si la persona puede comprobar, prefiere la correcta; si no, la que suena segura."""
    a, b = rng.integers(2, size=(2, n, 2)).astype(float)
    feature = np.where(rng.random(n) < can_check, 0, 1)
    difference = (a - b)[np.arange(n), feature]
    won = np.where(difference == 0, rng.random(n) < 0.5, difference > 0)
    return a - b, won.astype(float)


def fit(difference: np.ndarray, won: np.ndarray, steps: int = 2000, eta: float = 1.0) -> np.ndarray:
    """La recompensa w · features que mejor explica las comparaciones: una neurona sin sesgo."""
    w = np.zeros(2)
    for _ in range(steps):
        w -= eta * difference.T @ (sigmoid(difference @ w) - won) / len(won)
    return w


def main() -> None:
    print("                          recompensa por        P(gana la correcta")
    print("pueden comprobar   ser correcta  sonar segura   a la que suena segura)")
    for can_check in (0.9, 0.5, 0.3):
        w = fit(*compare(4000, can_check, np.random.default_rng(15)))
        p = sigmoid(w @ (CORRECT_BUT_UNSURE - WRONG_BUT_SURE))
        print(f"{100 * can_check:15.0f}%{w[0]:14.2f}{w[1]:14.2f}{p:24.2f}")


if __name__ == "__main__":
    main()
