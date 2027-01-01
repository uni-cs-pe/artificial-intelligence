"""P3: dónde está una persona, según las señales ruidosas de su celular."""

from collections.abc import Sequence

import numpy as np

from mundo import City, SignalModel


def filter_track(city: City, model: SignalModel, signals: Sequence[int]) -> np.ndarray:
    """P(esquina en el paso t | señales 0..t), una fila por paso. La primera esquina es uniforme."""
    raise NotImplementedError


def smooth(city: City, model: SignalModel, signals: Sequence[int]) -> np.ndarray:
    """P(esquina en el paso t | todas las señales), una fila por paso."""
    raise NotImplementedError


def viterbi(city: City, model: SignalModel, signals: Sequence[int]) -> list[int]:
    """El recorrido más probable dadas todas las señales. Puede haber empates: cualquiera vale."""
    raise NotImplementedError


def search_area(belief: np.ndarray, mass: float = 0.9) -> list[int]:
    """Las esquinas donde conviene buscar: la lista más corta que junta al menos `mass`.

    De la más probable a la menos probable; entre iguales, primero la de menor número.
    """
    raise NotImplementedError
