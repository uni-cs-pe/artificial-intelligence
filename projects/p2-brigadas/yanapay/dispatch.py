"""P2: qué brigada atiende cada emergencia, y en qué orden."""

import math
from collections.abc import Collection, Mapping, Sequence

import numpy as np

from mundo import Scenario

Plan = dict[int, tuple[int, ...]]
"""Para cada brigada, los id de las emergencias que atiende, en orden."""

HORIZON = 7200.0
"""Segundos con los que se mide el valor de llegar antes."""


def points(scenario: Scenario) -> list[int]:
    """Las esquinas que importan: primero las bases, después las emergencias.

    La fila y la columna de la brigada b son b; las de la emergencia i, len(brigades) + i.
    """
    return [b.base for b in scenario.brigades] + [i.node for i in scenario.incidents]


def arrivals(scenario: Scenario, times: np.ndarray, brigade: int, order: Sequence[int]) -> list[float]:
    """A qué segundo llega la brigada a cada emergencia de `order`, saliendo de su base en 0."""
    raise NotImplementedError


def is_valid(scenario: Scenario, times: np.ndarray, plan: Mapping[int, Sequence[int]]) -> bool:
    """¿Cada emergencia va a lo más una vez, con una brigada que sabe atenderla y a tiempo?"""
    raise NotImplementedError


def value(scenario: Scenario, times: np.ndarray, plan: Mapping[int, Sequence[int]]) -> float:
    """Lo que vale un plan válido: cada persona atendida suma 1 - llegada / HORIZON."""
    raise NotImplementedError


def attend_all(scenario: Scenario, times: np.ndarray, required: Collection[int]) -> Plan | None:
    """Un plan válido que atiende todas las emergencias de `required`, o None si no existe.

    Es un problema de satisfacción de restricciones: si hay un plan, tiene que encontrarlo.
    """
    raise NotImplementedError


def improve(scenario: Scenario, times: np.ndarray, plan: Mapping[int, Sequence[int]], seed: int,
            steps: int = 4000) -> Plan:
    """Mejora un plan válido con búsqueda local. Nunca devuelve uno peor que el recibido.

    Con la misma semilla da siempre el mismo plan. `steps` es el máximo de vecinos que evalúa.
    """
    raise NotImplementedError
