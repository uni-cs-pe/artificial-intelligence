"""Laboratorio 12: decidir cuando el tiempo se acaba, y un método intermedio.

En los apuntes el futuro es infinito y se descuenta. Aquí quedan k pasos y nada
más: la mejor acción depende del estado Y de cuántos pasos quedan.

Se usan MDP y q_values de mdp.py. P[a, s, t] y R[a, s, t] como en los apuntes.
"""

import numpy as np

from mdp import MDP, q_values


def finite_horizon(mdp: MDP, horizon: int, final: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """La mejor política con `horizon` pasos, sin descuento.

    Devuelve (V, policy). V[k, s] es la mejor suma esperada cuando quedan k
    pasos; V[0] = final, lo que vale terminar en cada estado. policy[k, s] es la
    acción cuando quedan k pasos, para k = 1..horizon; policy[0] no se usa y
    queda en -1. Entre acciones iguales, la de número menor.
    """
    # TODO 1
    raise NotImplementedError


def arrival_problem(mdp: MDP, goals: list[int]) -> tuple[MDP, np.ndarray]:
    """Convierte "llegar a alguna meta antes de que se acabe el tiempo" en un MDP.

    Devuelve (nuevo MDP, final) tales que V[k, s] de finite_horizon sea la mayor
    probabilidad de haber pasado por una meta en a lo más k pasos desde s.
    No modifica el MDP recibido.
    """
    # TODO 2: ¿qué recompensas hacen falta? ¿Qué debe pasar después de llegar?
    raise NotImplementedError


def simulate(mdp: MDP, policy: np.ndarray, start: int, rng: np.random.Generator) -> list[int]:
    """Un recorrido de len(policy) - 1 pasos: la lista de estados, con el inicio."""
    # TODO 3: en el primer paso, ¿cuántos quedan?
    raise NotImplementedError


def modified_policy_iteration(mdp: MDP, gamma: float, sweeps: int, eps: float = 1e-6) -> tuple[np.ndarray, np.ndarray, int]:
    """Entre la iteración de valores y la de políticas. Devuelve (policy, V, vueltas).

    Cada vuelta mejora la política con un barrido completo y después aplica
    `sweeps` - 1 barridos más con ESA política fija, sin resolver el sistema.
    Se detiene como value_iteration: con V a lo más a eps del óptimo.
    """
    # Se empieza por debajo de cualquier valor posible. ¿Para qué puede servir?
    V = np.full(mdp.P.shape[1], min(0.0, mdp.R.min()) / (1 - gamma))
    # TODO 4
    raise NotImplementedError
