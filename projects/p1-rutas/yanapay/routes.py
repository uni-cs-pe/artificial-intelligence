"""P1: la ruta más rápida en la ciudad dañada."""

import heapq
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from mundo import City
from mundo.city import MAX_SPEED


@dataclass(frozen=True)
class Route:
    """Una ruta: sus esquinas, su tiempo en segundos y cuántas esquinas costó encontrarla."""

    nodes: tuple[int, ...]
    time: float
    expanded: int


def straight_line(city: City, goal: int) -> Callable[[int], float]:
    """La heurística de la ciudad: una función que da los segundos en línea recta hasta `goal`."""
    raise NotImplementedError


def uniform_cost(city: City, start: int, goal: int) -> Route | None:
    """La ruta más rápida, sin heurística. None si no hay ruta."""
    raise NotImplementedError


def astar(city: City, start: int, goal: int, h: Callable[[int], float] | None = None) -> Route | None:
    """La ruta más rápida con A*. Sin `h`, usa `straight_line`. None si no hay ruta.

    Tiene que ser óptima con cualquier `h` admisible, aunque no sea consistente.
    """
    raise NotImplementedError


def nearest(city: City, start: int, goals: Iterable[int]) -> Route | None:
    """La ruta más rápida a la meta que quede más cerca en tiempo. None si no se llega a ninguna."""
    raise NotImplementedError


def time_matrix(city: City, sources: Sequence[int], targets: Sequence[int]) -> np.ndarray:
    """Segundos de cada origen (filas) a cada destino (columnas); `inf` si no hay ruta."""
    raise NotImplementedError
