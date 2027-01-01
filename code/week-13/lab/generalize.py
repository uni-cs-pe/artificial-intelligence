"""Laboratorio 13: Expected SARSA y Q-learning con features.

SARSA usa como objetivo la acción que salió sorteada. Expected SARSA usa el
promedio sobre todas las que podían salir. Después se cambia la tabla por una
función lineal: lo que se aprende en una celda sirve también en las demás.
"""

import numpy as np

from learn import GAMMA, MAX_STEPS, epsilon_greedy
from world import World, policy_value


def action_probabilities(row: np.ndarray, epsilon: float) -> np.ndarray:
    """Con qué probabilidad toma cada acción epsilon_greedy. Los empates se reparten."""
    # TODO 1: la mejor acción también puede salir al explorar.
    raise NotImplementedError


def expected_sarsa(world: World, episodes: int, rng: np.random.Generator, eta: float = 0.2,
                   epsilon: float = 0.1, gamma: float = GAMMA) -> np.ndarray:
    """Devuelve la tabla Q[s, a]. Un episodio se corta a los MAX_STEPS pasos."""
    Q = np.zeros((len(world), 4))
    # TODO 2: como q_learning, con otro objetivo. ¿Qué se suma si el episodio
    # terminó? ¿Y si solo se cortó?
    raise NotImplementedError


def experiment(world: World, etas: list[float], epsilons: list[float], seeds: list[int], episodes: int) -> np.ndarray:
    """valor[i, j, k]: política aprendida con etas[i], epsilons[j] y seeds[k].

    Cada corrida usa expected_sarsa con su propio default_rng(semilla), y se
    califica SIN explorar, con policy_value.
    """
    # TODO 3
    raise NotImplementedError


def features(world: World, s: int) -> np.ndarray:
    """Un 1 en la posición de su fila y otro en la de su columna; lo demás, 0.

    Con n filas y m columnas son n + m números, en vez de una fila de la tabla
    para cada una de las n * m celdas.
    """
    r, c = world.cells[s]
    x = np.zeros(len(world.rows) + len(world.rows[0]))
    x[r] = x[len(world.rows) + c] = 1
    return x


def linear_update(W: np.ndarray, x: np.ndarray, a: int, reward: float, y: np.ndarray, finished: bool,
                  eta: float, gamma: float = GAMMA) -> None:
    """Un paso de Q-learning con Q(s, a) = W[a] · x(s). Cambia W, no devuelve nada.

    x son las features de donde se estaba; y, las de donde se llegó.
    """
    # TODO 4: el mismo error de siempre, repartido entre los pesos de la acción
    # `a` según cuánto aportó cada feature.
    raise NotImplementedError


def linear_q_learning(world: World, episodes: int, rng: np.random.Generator, eta: float = 0.1,
                      epsilon: float = 0.1, describe=features) -> np.ndarray:
    """Devuelve la tabla Q[s, a] que sale de los pesos aprendidos."""
    X = np.array([describe(world, s) for s in range(len(world))])
    W = np.zeros((4, X.shape[1]))
    for _ in range(episodes):
        s = world.restart()
        for _ in range(MAX_STEPS):
            a = epsilon_greedy(W @ X[s], epsilon, rng)
            reward, finished = world.act(a, rng)
            linear_update(W, X[s], a, reward, X[world.state], finished, eta)
            s = world.state
            if finished:
                break
    return X @ W.T
