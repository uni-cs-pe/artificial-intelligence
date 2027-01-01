"""P4: qué hacer cuando una réplica puede cambiar el camino."""

from collections.abc import Mapping

import numpy as np

from mundo import Patrol


def q_value(mdp: Patrol, values: np.ndarray, state: int, action: int) -> float:
    """El valor de hacer `action` en `state` y seguir según `values`."""
    raise NotImplementedError


def value_iteration(mdp: Patrol, tolerance: float = 1e-8) -> np.ndarray:
    """El valor óptimo de cada estado. Vale 0 en la meta y donde no hay acciones."""
    raise NotImplementedError


def greedy_policy(mdp: Patrol, values: np.ndarray) -> dict[int, int]:
    """La mejor acción de cada estado según `values`. Sin entrada donde no hay acciones.

    Entre acciones iguales, la de menor número.
    """
    raise NotImplementedError


def policy_value(mdp: Patrol, policy: Mapping[int, int]) -> np.ndarray:
    """El valor exacto de seguir siempre `policy`, resolviendo un sistema de ecuaciones lineales."""
    raise NotImplementedError


def q_learning(mdp: Patrol, episodes: int, seed: int, max_steps: int = 200) -> dict[tuple[int, int], float]:
    """Aprende el valor de cada (estado, acción) actuando, sin conocer las probabilidades.

    Solo puede usar `mdp.states`, `mdp.actions`, `mdp.is_terminal`, `mdp.gamma` y `mdp.step`.
    """
    raise NotImplementedError
