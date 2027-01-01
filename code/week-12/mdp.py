"""Iteración de valores y de políticas para un MDP guardado en arreglos.

P[a, s, t] es la probabilidad de pasar de s a t con la acción a, y R[a, s, t] la
recompensa de ese paso. Toda acción existe en todo estado. Un estado terminal
se queda en sí mismo con recompensa 0.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MDP:
    P: np.ndarray
    R: np.ndarray

    def __post_init__(self):
        assert self.P.shape == self.R.shape and self.P.shape[1] == self.P.shape[2]
        assert np.allclose(self.P.sum(axis=2), 1), "cada fila de P debe sumar 1"


def q_values(mdp: MDP, V: np.ndarray, gamma: float) -> np.ndarray:
    """Q[a, s]: el promedio, sobre los estados siguientes, de recompensa más futuro."""
    return (mdp.P * (mdp.R + gamma * V)).sum(axis=2)


def value_iteration(mdp: MDP, gamma: float, eps: float = 1e-6) -> tuple[np.ndarray, list[np.ndarray]]:
    """Barridos síncronos. Al parar, ningún valor se aleja más de eps del óptimo."""
    assert 0 <= gamma < 1
    history = [np.zeros(mdp.P.shape[1])]
    while True:
        history.append(q_values(mdp, history[-1], gamma).max(axis=0))
        change = np.abs(history[-1] - history[-2]).max()
        if gamma * change <= eps * (1 - gamma):
            return history[-1], history


def in_place_sweep(mdp: MDP, V: np.ndarray, gamma: float) -> np.ndarray:
    """Un barrido que ya usa los valores nuevos de los estados anteriores."""
    V = V.copy()
    for s in range(len(V)):
        V[s] = (mdp.P[:, s] * (mdp.R[:, s] + gamma * V)).sum(axis=1).max()
    return V


def evaluate(mdp: MDP, policy: np.ndarray, gamma: float) -> np.ndarray:
    """El valor exacto de una política: (I - gamma P) V = r, un sistema lineal."""
    states = np.arange(len(policy))
    P, R = mdp.P[policy, states], mdp.R[policy, states]
    return np.linalg.solve(np.eye(len(policy)) - gamma * P, (P * R).sum(axis=1))


def policy_iteration(mdp: MDP, gamma: float, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Evaluar y mejorar hasta que ninguna acción mejore a la actual."""
    states = np.arange(mdp.P.shape[1])
    policy = np.zeros(len(states), dtype=int)
    history = [policy]
    while True:
        V = evaluate(mdp, policy, gamma)
        Q = q_values(mdp, V, gamma)
        # Solo se cambia si la mejora es real: un empate no debe hacer dar vueltas.
        better = Q.max(axis=0) > Q[policy, states] + tol
        if not better.any():
            return policy, V, history
        policy = np.where(better, Q.argmax(axis=0), policy)
        history.append(policy)
