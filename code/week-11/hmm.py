"""Modelos ocultos de Markov con pocos estados: filtrar, predecir, suavizar y Viterbi.

Los estados y las señales se numeran desde 0. El modelo da la distribución del
PRIMER estado, así que la primera señal se usa antes de cualquier movimiento.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HMM:
    """start[i] = P(X1 = i); move[i, j] = P(siguiente = j | actual = i); sense[i, k] = P(señal k | estado i)."""

    states: tuple[str, ...]
    signals: tuple[str, ...]
    start: np.ndarray
    move: np.ndarray
    sense: np.ndarray

    def __post_init__(self) -> None:
        for table in (self.start[None], self.move, self.sense):
            if (table < 0).any() or not np.allclose(table.sum(axis=1), 1):
                raise ValueError("cada fila debe ser una distribución")


def filter_beliefs(hmm: HMM, seen: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """(P(Xt | e1..et) en la fila t, los números por los que se normalizó)."""
    beliefs, scales = [], []
    guess = hmm.start
    for e in seen:
        joint = guess * hmm.sense[:, e]                    # corregir con la señal
        z = joint.sum()
        if z == 0:
            raise ValueError("el modelo no puede producir estas señales")
        beliefs.append(joint / z)
        scales.append(z)
        guess = beliefs[-1] @ hmm.move                     # predecir el paso siguiente
    return np.array(beliefs), np.array(scales)


def predict(hmm: HMM, belief: np.ndarray, steps: int) -> np.ndarray:
    """La distribución dentro de `steps` pasos, sin señales nuevas."""
    for _ in range(steps):
        belief = belief @ hmm.move
    return belief


def smooth(hmm: HMM, seen: Sequence[int]) -> np.ndarray:
    """P(Xt | todas las señales) en la fila t."""
    beliefs, _ = filter_beliefs(hmm, seen)
    later = np.ones(len(hmm.start))                        # P(señales futuras | estado), salvo un factor
    for t in range(len(seen) - 1, -1, -1):
        beliefs[t] *= later
        beliefs[t] /= beliefs[t].sum()
        later = hmm.move @ (hmm.sense[:, seen[t]] * later)
        later /= later.sum()
    return beliefs


def viterbi(hmm: HMM, seen: Sequence[int]) -> tuple[list[int], float]:
    """(la secuencia de estados más probable, el logaritmo de P(secuencia, señales))."""
    with np.errstate(divide="ignore"):                     # log 0 = -inf: camino imposible
        start, move, sense = np.log(hmm.start), np.log(hmm.move), np.log(hmm.sense)
    score = start + sense[:, seen[0]]
    came_from = []
    for e in seen[1:]:
        options = score[:, None] + move                    # options[i, j]: llegar a j desde i
        came_from.append(options.argmax(axis=0))
        score = options.max(axis=0) + sense[:, e]
    if np.isneginf(score.max()):
        raise ValueError("el modelo no puede producir estas señales")
    path = [int(score.argmax())]
    for back in reversed(came_from):
        path.append(int(back[path[-1]]))
    return path[::-1], float(score.max())


def simulate(hmm: HMM, steps: int, rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """(estados verdaderos, señales)."""
    states, seen = [], []
    row = hmm.start
    for _ in range(steps):
        states.append(int(rng.choice(len(row), p=row)))
        seen.append(int(rng.choice(hmm.sense.shape[1], p=hmm.sense[states[-1]])))
        row = hmm.move[states[-1]]
    return states, seen
