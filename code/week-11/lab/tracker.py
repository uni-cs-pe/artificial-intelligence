"""Laboratorio de la semana 11: seguir a alguien con señales que fallan o no llegan."""

from collections.abc import Sequence

import numpy as np

from hmm import HMM


def filter_with_gaps(hmm: HMM, seen: Sequence[int | None]) -> np.ndarray:
    """P(Xt | señales hasta t) en la fila t. None quiere decir que en ese paso no llegó nada.

    Que una señal se pierda no depende de dónde está la persona: no llegar nada no informa.
    """
    raise NotImplementedError("TODO: filter_with_gaps")


def log_likelihood(hmm: HMM, seen: Sequence[int | None]) -> float:
    """El logaritmo natural de P(señales que llegaron) según el modelo; -inf si son imposibles.

    Tiene que funcionar con miles de señales.
    """
    raise NotImplementedError("TODO: log_likelihood")


def best_model(models: Sequence[HMM], seen: Sequence[int | None]) -> int:
    """La posición del modelo que da mayor probabilidad a las señales; en un empate, el primero."""
    raise NotImplementedError("TODO: best_model")


def particle_filter(hmm: HMM, seen: Sequence[int | None], n: int, rng: np.random.Generator) -> np.ndarray:
    """La creencia en cada paso estimada con n partículas: un arreglo (pasos, estados).

    Cada partícula es un estado. La primera ronda las sortea de hmm.start. En cada paso:
      1. pesar cada partícula con la señal (si es None, todas pesan igual);
      2. estimar: la creencia en un estado es la parte del peso total que tienen sus partículas;
      3. remuestrear: sortear n partículas con reemplazo, según los pesos;
      4. mover cada una al azar según la transición, para el paso siguiente.
    Si en un paso todas pesan 0, se vuelven a sortear todas de hmm.start y ese paso pesan igual.
    """
    raise NotImplementedError("TODO: particle_filter")
